#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/autodl-tmp/ai-infra
ADA_SOURCE="$TASK_ROOT/repos/AdaServe-Artifact-Evaluation/adaserve"
RUN_LABEL=${1:-final}
LATENCY_CONFIG=${2:-"$TASK_ROOT/results/adaserve/calibrated_latency.json"}
export PATH="$TASK_ROOT/envs/adaserve/bin:/usr/local/cuda/bin:/root/miniconda3/bin:$PATH"
export LD_LIBRARY_PATH="$TASK_ROOT/envs/adaserve-native-deps/nvidia/nccl/lib:/root/miniconda3/lib/python3.12/site-packages/nvidia/cudnn/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
mkdir -p "$TASK_ROOT/results/adaserve/$RUN_LABEL"
python "$TASK_ROOT/results/adaserve/prepare_inputs.py"
cp "$TASK_ROOT/results/adaserve/three_requests.json" "$TASK_ROOT/results/adaserve/$RUN_LABEL/three_requests.json"
if [ -f "$LATENCY_CONFIG" ]; then
  read -r BASELINE_MS DRAFT_MS VERIFY_MS < <(python -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c["baseline_ms"],c["draft_ms"],c["latency_ms"]["128"])' "$LATENCY_CONFIG")
  read -r -a LATENCY_MAP < <(python -c 'import json,sys; c=json.load(open(sys.argv[1])); m=c["latency_ms"]; print(len(m),*sum(([k,v] for k,v in sorted(m.items(),key=lambda x:int(x[0]))),[]))' "$LATENCY_CONFIG")
else
  # Bootstrap estimates only; the final run uses observed calibration timings.
  BASELINE_MS=50
  DRAFT_MS=20
  VERIFY_MS=50
  LATENCY_MAP=(3 0 0 128 50 256 80)
fi
CMD=(
  "$ADA_SOURCE/build/inference/spec_infer/spec_infer"
  -ll:gpu 1 -ll:cpu 4 -ll:util 4 -ll:fsize 20000 -ll:zsize 8000 -ll:csize 8000
  -data-parallelism-degree 1 -tensor-parallelism-degree 1 -pipeline-parallelism-degree 1
  -llm-model Qwen/Qwen2.5-1.5B-Instruct -ssm-model Qwen/Qwen2.5-0.5B-Instruct -ssm-tp-degree 1
  -cache-folder "$TASK_ROOT/models/adaserve-fp16"
  -trace "$TASK_ROOT/results/adaserve/three_requests.json"
  -output-file "$TASK_ROOT/results/adaserve/$RUN_LABEL/requests"
  --emission-file-path "$TASK_ROOT/results/adaserve/$RUN_LABEL/emission.json"
  --no-special-tokens --verbose --eval-overhead-breakdown
  --max-requests-per-batch 3 --max-sequence-length 512 --max-output-length 256
  --max-tokens-per-batch 256 --max-tokens-per-ssm-batch 256 --max-tokens-per-prefilling-batch 256
  --max-tree-depth 3 --min-tree-depth 2 --max-tree-width 3
  --chunked-prefill --chunk-size 256 --spec-batch-size 128 --chunked-prefill-buffer-size 128
  --max-tokens-per-ssm-spec-batch 128
  --baseline-latency-ms "$BASELINE_MS" --ssm-spec-latency-ms "$DRAFT_MS" --llm-verify-latency-ms "$VERIFY_MS"
  --batch-size-2-latency-ms "${LATENCY_MAP[@]}"
)
printf '%q ' "${CMD[@]}" > "$TASK_ROOT/results/adaserve/$RUN_LABEL/command.txt"
printf '\n' >> "$TASK_ROOT/results/adaserve/$RUN_LABEL/command.txt"
cd "$ADA_SOURCE"
# Use the shared lock for the entire native process, including initialization.
flock "$TASK_ROOT/gpu.lock" python "$TASK_ROOT/results/adaserve/time_native.py" "$TASK_ROOT/results/adaserve/$RUN_LABEL/process_timing.json" "${CMD[@]}"
