#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/autodl-tmp/ai-infra
ADA_SOURCE="$TASK_ROOT/repos/AdaServe-Artifact-Evaluation/adaserve"
ADA_THIRD_PARTY="$TASK_ROOT/repos/adaserve-third-party"
export PATH="$TASK_ROOT/envs/adaserve/bin:$TASK_ROOT/envs/adaserve-cargo/bin:/usr/local/cuda/bin:/root/miniconda3/bin:$PATH"
export CARGO_HOME="$TASK_ROOT/envs/adaserve-cargo"
export RUSTUP_HOME="$TASK_ROOT/envs/adaserve-rustup"
export CUDA_HOME=/usr/local/cuda
export CUDACXX=/usr/local/cuda/bin/nvcc
export CMAKE_BUILD_PARALLEL_LEVEL=4
export CARGO_BUILD_JOBS=4
export RUSTUP_DIST_SERVER=https://rsproxy.cn
export RUSTUP_UPDATE_ROOT=https://rsproxy.cn/rustup
export LD_LIBRARY_PATH="$TASK_ROOT/envs/adaserve-native-deps/nvidia/nccl/lib:/root/miniconda3/lib/python3.12/site-packages/nvidia/cudnn/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
cd "$ADA_SOURCE"
test "$(git rev-parse HEAD)" = '7f07ba2bf98c505c86dd4c1bacb6384454fa37a5'
rustc --version
cmake --version
nvcc --version
git submodule status > "$TASK_ROOT/results/adaserve/submodules.txt"

# Resolve the authors' header dependencies from pinned local copies because
# GitHub git transfers from this cloud host are unreliable.
mkdir -p deps/raft/cpp/build
cp "$ADA_THIRD_PARTY/rapids-cmake/RAPIDS.cmake" deps/raft/cpp/build/RAFT_RAPIDS-24.10.cmake
mkdir -p deps/raft/cpp/build/_deps/rmm-build
cp "$ADA_THIRD_PARTY/rapids-cmake/RAPIDS.cmake" deps/raft/cpp/build/_deps/rmm-build/RMM_RAPIDS-24.10.cmake
DEPENDENCY_ARGS=(
  "-DFETCHCONTENT_SOURCE_DIR_RAPIDS-CMAKE=$ADA_THIRD_PARTY/rapids-cmake"
  "-DCPM_DOWNLOAD_LOCATION=$ADA_THIRD_PARTY/CPM_0.40.0.cmake"
  "-DCPM_CCCL_SOURCE=$ADA_THIRD_PARTY/CCCL"
  "-DCPM_cuco_SOURCE=$ADA_THIRD_PARTY/cuco"
  "-DCPM_rmm_SOURCE=$ADA_THIRD_PARTY/rmm"
  "-DCPM_NvidiaCutlass_SOURCE=$ADA_THIRD_PARTY/cutlass"
  "-DCPM_fmt_SOURCE=$ADA_THIRD_PARTY/fmt"
  "-DCPM_spdlog_SOURCE=$ADA_THIRD_PARTY/spdlog"
  "-DCPM_nvtx3_SOURCE=$ADA_THIRD_PARTY/nvtx3"
)

# Same header-only RAFT installation as `config.linux` -> build.sh libraft,
# with an explicit Ampere arch and four workers rather than native/autodetect.
cmake -S deps/raft/cpp -B deps/raft/cpp/build -G Ninja \
  -DCMAKE_INSTALL_PREFIX="$ADA_SOURCE/deps/raft/cpp/build/install" \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release \
  -DRAFT_COMPILE_LIBRARY=OFF -DRAFT_NVTX=ON -DBUILD_TESTS=OFF \
  -DBUILD_PRIMS_BENCH=OFF -DBUILD_ANN_BENCH=OFF -DBUILD_CAGRA_HNSWLIB=OFF \
  "${DEPENDENCY_ARGS[@]}"
cmake --build deps/raft/cpp/build --parallel 4 --target install

# The initial runtime build can run while header dependencies are prepared.
while [ ! -f "$TASK_ROOT/logs/adaserve/build_legion.exitcode" ]; do sleep 5; done
test "$(cat "$TASK_ROOT/logs/adaserve/build_legion.exitcode")" = 0

cmake -S . -B build -G 'Unix Makefiles' -DBUILD_LEGION_ONLY=OFF \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DFF_CUDA_ARCH=80 -DCUDA_PATH=/usr/local/cuda \
  -DCUDNN_INCLUDE_DIR=/root/miniconda3/lib/python3.12/site-packages/nvidia/cudnn/include \
  -DCUDNN_LIBRARY=/root/miniconda3/lib/python3.12/site-packages/nvidia/cudnn/lib/libcudnn.so.8 \
  -DFF_USE_PYTHON=OFF -DFF_USE_NCCL=ON -DFF_USE_PREBUILT_NCCL=OFF \
  -DNCCL_INCLUDE_DIR="$TASK_ROOT/envs/adaserve-native-deps/nvidia/nccl/include" \
  -DNCCL_LIBRARY="$TASK_ROOT/envs/adaserve-native-deps/nvidia/nccl/lib/libnccl.so.2" \
  -DFF_USE_PREBUILT_LEGION=OFF -DFF_BUILD_ALL_EXAMPLES=OFF \
  -DFF_BUILD_ALL_INFERENCE_EXAMPLES=ON -DFF_BUILD_UNIT_TESTS=OFF \
  -DFF_MAX_DIM=5 -DLEGION_MAX_RETURN_SIZE=262144 \
  -DCUDA_USE_STATIC_CUDA_RUNTIME=OFF -DLegion_HIJACK_CUDART=OFF \
  -DCMAKE_INSTALL_PREFIX="$TASK_ROOT/envs/adaserve-native" "${DEPENDENCY_ARGS[@]}"
cmake --build build --parallel 4 --target spec_infer
git rev-parse HEAD > "$TASK_ROOT/results/adaserve/source_commit.txt"
git diff --ignore-submodules=dirty > "$TASK_ROOT/results/adaserve/compatibility-observability.patch"
ldd build/inference/spec_infer/spec_infer > "$TASK_ROOT/results/adaserve/ldd.txt"
test -x build/inference/spec_infer/spec_infer
