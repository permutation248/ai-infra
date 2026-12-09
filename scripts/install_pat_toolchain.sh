#!/usr/bin/env bash
set -Eeuo pipefail
B=/root/autodl-tmp/ai-infra
if test -x "$B/toolchains/pat-cuda/bin/nvcc"; then
  "$B/toolchains/pat-cuda/bin/nvcc" --version
  exit 0
fi
CONDA_PKGS_DIRS="$B/cache/conda-pat" /root/miniconda3/bin/conda create -y \
  -p "$B/toolchains/pat-cuda" --override-channels -c nvidia/label/cuda-12.4.0 \
  cuda-nvcc=12.4.99 cuda-cudart-dev=12.4.99 cuda-cccl=12.4.99 cuda-driver-dev=12.4.99
