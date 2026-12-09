"""Three real generations with PAT, plus evidence of shared-block decoding."""
import argparse
import datetime
import json
import os
import platform
import time
from pathlib import Path

process_started = time.time()
gpu_lock_acquired_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
print("PAT_GPU_LOCK_ACQUIRED " + gpu_lock_acquired_at, flush=True)

os.environ["VLLM_USE_V1"] = "0"
os.environ["VLLM_ATTENTION_BACKEND"] = "PREFIX_ATTN"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
out_dir = Path(args.output)
out_dir.mkdir(parents=True, exist_ok=True)

import torch
import vllm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import vllm.attention.backends.prefix_attn as pat_backend

evidence = {"kernel_calls": 0, "max_kernel_batch": 0,
            "max_shared_prefix_blocks": 0, "shared_decode_example": None}
original_kernel = pat_backend.prefix_attn_with_kvcache

def measured_kernel(*pos, **kw):
    result = original_kernel(*pos, **kw)
    query = kw.get("q", pos[0] if pos else None)
    evidence["kernel_calls"] += 1
    evidence["max_kernel_batch"] = max(evidence["max_kernel_batch"], query.shape[0])
    return result

pat_backend.prefix_attn_with_kvcache = measured_kernel
original_forward = pat_backend.PrefixAttentionImpl.forward

def measured_forward(self, layer, query, key, value, kv_cache, attn_metadata, output=None):
    metadata = attn_metadata
    if metadata.num_prefills == 0 and metadata.num_decode_tokens >= 2:
        table = metadata.block_tables_cpu
        if table is not None and table.shape[0] >= 2:
            rows = table.tolist()
            lengths = metadata.seq_lens
            valid = [row[:(int(length) + 31) // 32] for row, length in zip(rows, lengths)]
            shared = 0
            for block_ids in zip(*valid):
                if len(set(block_ids)) != 1:
                    break
                shared += 1
            if shared > evidence["max_shared_prefix_blocks"]:
                evidence["max_shared_prefix_blocks"] = shared
                evidence["shared_decode_example"] = {
                    "batch_size": metadata.num_decode_tokens,
                    "seq_lens": list(map(int, lengths)),
                    "shared_prefix_block_ids": valid[0][:shared],
                    "block_size": 32,
                }
    return original_forward(self, layer, query, key, value, kv_cache, metadata, output)

pat_backend.PrefixAttentionImpl.forward = measured_forward

tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
context = (
    "You are a concise assistant. Answer the final question in one short sentence. "
    "The laboratory uses a GPU to run neural network inference. "
    "Inference consists of a prompt processing phase and an autoregressive decoding phase. "
    "A key-value cache stores earlier attention keys and values. "
    "Requests with an identical initial context can reuse prefix cache blocks. "
    "Prefix-aware attention can process these shared blocks for multiple requests. "
) * 4
questions = ["What does a KV cache store?", "Why can a shared prefix save work?", "What happens during autoregressive decoding?"]
prompts = [tokenizer.apply_chat_template(
    [{"role": "user", "content": context + "\nFinal question: " + question}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
) for question in questions]
tokenized = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]
common = 0
for ids in zip(*tokenized):
    if len(set(ids)) != 1:
        break
    common += 1
assert common >= 256, common
assert max(map(len, tokenized)) + 48 <= 1024, list(map(len, tokenized))

load_started = time.time()
llm = LLM(model=args.model, tokenizer=args.model, dtype="half", max_model_len=1024,
          max_num_seqs=3, max_num_batched_tokens=1024, block_size=32,
          tensor_parallel_size=1, gpu_memory_utilization=0.25,
          num_scheduler_steps=1, enable_chunked_prefill=False,
          enable_prefix_caching=True, enforce_eager=True,
          disable_async_output_proc=True, distributed_executor_backend="uni", seed=42)
load_seconds = time.time() - load_started
evidence.update(kernel_calls=0, max_kernel_batch=0,
                max_shared_prefix_blocks=0, shared_decode_example=None)
sampling = SamplingParams(temperature=0, min_tokens=8, max_tokens=48)
started = time.time()
# First real sample establishes reusable prefix blocks; next two run as a batch.
outputs = llm.generate(prompts[:1], sampling, use_tqdm=False)
outputs += llm.generate(prompts[1:], sampling, use_tqdm=False)
torch.cuda.synchronize()
records = []
for index, (question, request) in enumerate(zip(questions, outputs), start=1):
    completion = request.outputs[0]
    records.append({"sample_id": index, "question": question,
                    "prompt_tokens": len(request.prompt_token_ids),
                    "completion_tokens": len(completion.token_ids),
                    "output": completion.text, "finish_reason": completion.finish_reason})
with (out_dir / "results.jsonl").open("w") as handle:
    for record in records:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
report = {"model": args.model, "backend": "PREFIX_ATTN", "engine": "V0",
          "gpu_lock_acquired_at": gpu_lock_acquired_at,
          "total_process_seconds": time.time() - process_started,
          "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
          "vllm": vllm.__version__, "python": platform.python_version(),
          "gpu": torch.cuda.get_device_name(), "dtype": "float16",
          "common_prefix_tokens": common, "samples": len(records),
          "load_and_initialize_seconds": load_seconds,
          "elapsed_seconds": time.time() - started, "evidence": evidence,
          "max_memory_allocated_bytes": torch.cuda.max_memory_allocated()}
report["passed"] = (len(records) == 3 and all(record["completion_tokens"] > 0 for record in records)
                    and evidence["kernel_calls"] > 0 and evidence["max_kernel_batch"] >= 2
                    and evidence["max_shared_prefix_blocks"] >= 1)
(out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print("PAT_SMOKE_EVIDENCE " + json.dumps(report, ensure_ascii=False), flush=True)
assert report["passed"], report
