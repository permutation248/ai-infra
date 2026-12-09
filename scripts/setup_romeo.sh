#!/usr/bin/env bash
set -euo pipefail
BASE=/root/autodl-tmp/ai-infra
export PATH="$BASE/envs/romeo/bin:/usr/local/cuda/bin:$PATH"
export CUDA_HOME=/usr/local/cuda MAX_JOBS=4 NVCC_THREADS=4
export FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE
export PIP_CACHE_DIR="$BASE/cache/romeo/pip"
export TMPDIR="$BASE/cache/romeo/tmp"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"
cd "$BASE/repos/RoMeo"
python -m pip install 'numpy<2' 'pandas==2.2.3' 'pyarrow==19.0.1' 'triton==2.3.0' 'transformers==4.51.3' 'datasets==3.6.0' 'huggingface_hub<1' ninja einops wheel
test "$(git -C third_party/cutlass rev-parse HEAD)" = bd96096d58e4886e204cd1d71a385ca73e7719b8
test "$(git -C third_party/fast-hadamard-transform rev-parse HEAD)" = f134af63deb2df17e1171a9ec1ea4a7d8604d5ca
python "$BASE/scripts/patch_romeo.py"
cd third_party/cutlass
if git apply --check ../patches/cutlass.patch; then git apply ../patches/cutlass.patch; else git apply --reverse --check ../patches/cutlass.patch; fi
cd ../fast-hadamard-transform
python -m pip install --no-build-isolation --no-deps .
cd "$BASE/repos/RoMeo"
git rev-parse HEAD > "$BASE/results/romeo/source_commit.txt"
git submodule status > "$BASE/results/romeo/submodules.txt"
git diff > "$BASE/results/romeo/compatibility.patch"
git -C third_party/cutlass diff > "$BASE/results/romeo/cutlass.patch"
git -C third_party/fast-hadamard-transform diff > "$BASE/results/romeo/fast-hadamard-build.patch"
python -m pip freeze > "$BASE/results/romeo/environment.freeze.txt"
echo SETUP_SUCCESS
