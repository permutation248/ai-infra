#!/usr/bin/env bash
set -Eeuo pipefail
B=/root/autodl-tmp/ai-infra
export CUDA_HOME="$B/toolchains/pat-cuda"
export PATH="$B/envs/pat/bin:$CUDA_HOME/bin:$PATH"
export VLLM_USE_V1=0
export VLLM_ATTENTION_BACKEND=PREFIX_ATTN
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0
export CUDA_CACHE_PATH="$B/cache/cuda-pat"
export TORCH_EXTENSIONS_DIR="$B/cache/torch-pat"
export TRITON_CACHE_DIR="$B/cache/triton-pat"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TMPDIR="$B/tmp/pat"
mkdir -p "$TMPDIR"
mkdir -p "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"
flock "$B/gpu.lock" "$B/envs/pat/bin/python" "$B/results/pat/pat_smoke_three.py" \
  --model "$B/models/Qwen3-0.6B" --output "$B/results/pat"
