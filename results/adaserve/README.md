# AdaServe native three-request smoke run

This directory contains a minimal execution of the original AdaServe scheduling and speculative inference path. It uses FlexFlow/Legion/Realm, not vLLM. The target is Qwen2.5-1.5B-Instruct and the draft is Qwen2.5-0.5B-Instruct, both FP16 on one A800 80GB (TP=1, DP=1, PP=1).

The final run passed all 13 acceptance checks: native process exit 0, three real completed requests, 221 draft-step events, 111 tree-selection and target-verification events, 199 SLO-selection events, and verified draft-token acceptance. The native process including loading took **17.90 seconds**. Generated lengths were **81 / 166 / 256 tokens**; the first two stopped on EOS, while the third reached the token limit. The third response is readable and related to its prompt but contains technical inaccuracies; see the manual review. This is not a response-quality benchmark.

Read `summary.json` for the final status. A successful process alone is not the acceptance condition: the summary requires three unique completed requests, the exact prompts and SLO ratios in `three_requests.json`, native draft and target steps for each request, tree/SLO selection events, verified token commits, evidence of at least one draft token being accepted, and manual review of all generated outputs.

## Replay in the prepared AutoDL workspace

```bash
cd /root/autodl-tmp/ai-infra
bash results/adaserve/run_smoke.sh replay results/adaserve/calibrated_latency.json > logs/adaserve/replay.log 2>&1
echo $? > logs/adaserve/replay.exitcode
```

The script acquires the shared `gpu.lock` for the entire native process. The exact native arguments and Python monotonic process timing and child resource usage are saved under the run directory. The raw machine-readable native outputs are `<run>/requests.json`; these contain generated output tokens after the original request manager removes the prompt. The summary adds decoded `generated_text` for convenient review. Each run performs a real cold native process startup and loads both models.

The prepared run uses a 20,000 MiB Legion framebuffer pool, an 8,000 MiB zero-copy pool, and an 8,000 MiB CPU memory pool. These flags describe memory pool reservations, not measured peak GPU usage or a claim that the model requires an 80GB GPU.

## Calibration and scope

The calibration pass and final pass use the same three distinct prompts, with SLO ratios 0.5, 1.0, and 2.0. The recorded calibration used a 64-token output cap (14.86 seconds including loading); the final run used 256 tokens to avoid truncating the code sample. Each run has its own saved trace and command. Calibration fits the small latency lookup from observed native verification and draft-stage timings; missing batch bins are explicitly marked as extrapolated. The SLO reference is verification latency, not a separately measured autoregressive serving baseline. These are smoke runs, not throughput, goodput, SLO-attainment, or paper-result benchmarks. The original tree generation, tree pruning, SLO allocation, and target verification logic is retained.

To recalibrate:

```bash
cd /root/autodl-tmp/ai-infra
bash results/adaserve/run_smoke.sh calibration /nonexistent/bootstrap.json > logs/adaserve/calibration.log 2>&1
echo $? > logs/adaserve/calibration.exitcode
envs/adaserve/bin/python results/adaserve/calibrate_latency.py logs/adaserve/calibration.log results/adaserve/calibrated_latency.json
```

## Source, dependencies, and model provenance

- Artifact repository commit: `dbae1c30319f70c73b0f512ba2e5710003382786`.
- AdaServe/FlexFlow commit: `7f07ba2bf98c505c86dd4c1bacb6384454fa37a5`.
- `submodules.txt`, `third-party-manifest.json`, `environment.json`, `Cargo.lock`, and `nccl-manifest.json` record the fixed dependencies and actual environment.
- `model_provenance/` contains official Qwen ModelScope mirror URLs, per-file revisions, verified source sizes/SHA256 hashes, model configs, licenses, and the complete exported raw FP16 tensor layout. Target and draft tokenizer JSON files have the same verified SHA256. `convert_qwen.py` follows the fixed C++ FileDataLoader's names and layout; it explicitly materializes the tied output head.
- Model source files are under `models/qwen2.5-1.5b-instruct` and `models/qwen2.5-0.5b-instruct`; native converted weights are under `models/adaserve-fp16`.
- The task-local Python environment reuses the supplied base PyTorch/CUDA/cuDNN installation. Rust 1.82.0 and NCCL 2.26.2 are isolated in task-owned directories. NCCL is an independent copy of the official NVIDIA wheel already available in the sibling PAT environment; it does not depend on that environment remaining installed.

The complete source changes are saved in `compatibility-observability.patch`: preserve Qwen Instruct's primary EOS and include its declared endoftext stop token; save the native generation results and add JSON observability events; order RAFT's CCCL headers before CUDA 12.1's older bundled headers. The original build uses `-UNDEBUG`, so assertions and their existing side effects remain active. `unicode-segmentation` is locked to 1.12.0 for the fixed tokenizer's Rust toolchain compatibility. No scheduling or tree-selection heuristic is replaced.

`build_legion.sh`, `build_adaserve.sh`, the instrumentation scripts, source/dependency manifests, and Cargo lock preserve the build recipe. The build uses at most four workers and SM80. The main build reuses one existing Legion build rather than building a second FlexFlow runtime. Archived build logs document the dependency compatibility issues encountered and the final compiler log records the working result.
