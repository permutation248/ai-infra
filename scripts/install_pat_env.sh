#!/usr/bin/env bash
set -Eeuo pipefail
B=/root/autodl-tmp/ai-infra
P="$B/envs/pat/bin/python"
trap 'rc=$?; echo "$rc" > "$B/logs/pat/environment-install.exit"' EXIT
export UV_CACHE_DIR="$B/cache/uv-pat"
export UV_HTTP_TIMEOUT=120
VLLM_WHEEL="$B/wheels/vllm-0.9.0+cu126-cp38-abi3-manylinux1_x86_64.whl"
if ! test -f "$VLLM_WHEEL"; then
  VLLM_WHEEL='https://github.com/vllm-project/vllm/releases/download/v0.9.0/vllm-0.9.0%2Bcu126-cp38-abi3-manylinux1_x86_64.whl'
fi
"$P" -m pip install uv -i https://mirrors.aliyun.com/pypi/simple --no-cache-dir --timeout 30
"$B/envs/pat/bin/uv" pip install --python "$P" --index-url https://mirrors.aliyun.com/pypi/simple --native-tls \
  "$VLLM_WHEEL" \
  'numpy==1.26.4' 'transformers==4.53.0' 'flashinfer-python==0.2.5' nvtx pandas ninja pytest
"$P" -m pip check
"$P" -m pip freeze > "$B/results/pat/requirements.freeze.txt"
