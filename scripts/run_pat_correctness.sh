#!/usr/bin/env bash
set -Eeuo pipefail
B=/root/autodl-tmp/ai-infra
export CUDA_HOME="$B/toolchains/pat-cuda"
export PATH="$B/envs/pat/bin:$CUDA_HOME/bin:$PATH"
export VLLM_USE_V1=0
export CUDA_VISIBLE_DEVICES=0
cd "$B/repos/PAT/test"
flock "$B/gpu.lock" "$B/envs/pat/bin/python" - <<'PY'
import torch
import test
assert test.vllm_flash_attn_with_kvcache is not None, 'Reference FlashAttention unavailable; cannot count a skipped comparison as a pass.'
test.test_tree_attn_kvcache(nheads_q=16,nheads_kv=8,head_dim=128,
                          block_size=32,tree='1,3_256,32',n_repeats=1,
                          dtype=torch.float16,device='cuda:0',seed=42,baselines=['all'])
torch.cuda.synchronize()
print('PAT_CORRECTNESS_COMPARISON_PASSED')
PY
