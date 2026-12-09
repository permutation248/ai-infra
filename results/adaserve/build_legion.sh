#!/bin/bash
set -euo pipefail
TASK_ROOT=/root/autodl-tmp/ai-infra
export PATH="$TASK_ROOT/envs/adaserve/bin:/usr/local/cuda/bin:/root/miniconda3/bin:$PATH"
export CUDACXX=/usr/local/cuda/bin/nvcc
export CMAKE_BUILD_PARALLEL_LEVEL=4
cd "$TASK_ROOT/repos/AdaServe-Artifact-Evaluation/adaserve"
cmake -S . -B build -G 'Unix Makefiles' -DBUILD_LEGION_ONLY=ON \
 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80 -DFF_CUDA_ARCH=80 \
 -DCUDA_PATH=/usr/local/cuda -DFF_USE_PYTHON=OFF -DFF_USE_NCCL=OFF \
 -DFF_USE_PREBUILT_LEGION=OFF -DFF_MAX_DIM=5 -DLEGION_MAX_RETURN_SIZE=262144 \
 -DCUDNN_INCLUDE_DIR=/root/miniconda3/lib/python3.12/site-packages/nvidia/cudnn/include \
 -DCUDNN_LIBRARY=/root/miniconda3/lib/python3.12/site-packages/nvidia/cudnn/lib/libcudnn.so.8 \
 -DCUDA_USE_STATIC_CUDA_RUNTIME=OFF -DLegion_HIJACK_CUDART=OFF
cmake --build build --parallel 4 --target LegionRuntime
