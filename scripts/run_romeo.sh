#!/usr/bin/env bash
set -euo pipefail
BASE=/root/autodl-tmp/ai-infra
export PATH="$BASE/envs/romeo/bin:/usr/local/cuda/bin:$PATH"
export CUDA_HOME=/usr/local/cuda
export CUDA_VISIBLE_DEVICES=0
export MAX_JOBS=4 NVCC_THREADS=4 OMP_NUM_THREADS=4
export NO_USE_FASTER_HADAMARD_TRANSFORM=1
export QFACTORY_ARCH=80 QFACTORY_COMPILE_WORKERS=4
export QFACTORY_CACHE_DIR="$BASE/cache/romeo/qfactory"
export TRITON_CACHE_DIR="$BASE/cache/romeo/triton"
export HF_HOME="$BASE/cache/romeo/huggingface"
cd "$BASE/repos/RoMeo"
flock "$BASE/gpu.lock" "$BASE/envs/romeo/bin/python" -u "$BASE/scripts/smoke_romeo.py"
