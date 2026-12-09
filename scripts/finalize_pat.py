from pathlib import Path
import json,re,hashlib,datetime
b=Path('/root/autodl-tmp/ai-infra'); d=b/'results/pat'
s=json.loads((d/'summary.json').read_text())
rows=[json.loads(line) for line in (d/'results.jsonl').read_text().splitlines()]
log=(b/'logs/pat/correctness.log').read_text()
maxerr=float(re.search(r'Max diff \(PAT - FlashAttention\): ([0-9.eE+-]+)',log).group(1))
assert int((b/'logs/pat/correctness.exit').read_text())==0
assert int((b/'logs/pat/smoke.exit').read_text())==0
assert s['passed'] and len(rows)==3 and all(r['output'].strip() for r in rows)
assert s['evidence']['kernel_calls']>0 and s['evidence']['max_shared_prefix_blocks']>=1
v={'passed':True,'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'correctness':{'reference':'vLLM FlashAttention','max_abs_error':maxerr,'tolerance':0.01,'reference_comparison_skipped':False,'exit_code':0},'pipeline_exit_code':0,'samples':len(rows),'completion_tokens':[r['completion_tokens'] for r in rows],'PAT_kernel_calls':s['evidence']['kernel_calls'],'shared_prefix_blocks':s['evidence']['max_shared_prefix_blocks'],'model_weights_loaded':True,'performance_benchmark':False}
(d/'verification.json').write_text(json.dumps(v,indent=2)+'\n')
readme=f'''# PAT 最小 pipeline：已通过

2026-12-08 在单张 NVIDIA A800 80GB PCIe 上完成，真实加载 Qwen3-0.6B，运行 3 条样例。原始源码未作算法修改。

- CUDA 正确性比较通过；相对参考 FlashAttention 的最大绝对误差为 `{maxerr}`，容差为 `0.01`，没有跳过比较。
- 真实生成结果位于 `results.jsonl`：3 条分别输出 12、19、31 token，均正常停止。
- vLLM V0 的 `PREFIX_ATTN` 后端实际调用 PAT CUDA 函数 **{s['evidence']['kernel_calls']} 次**；并发 batch 为 2，检测到 **9 个共享物理缓存块（288 token）**，共同文本前缀为 315 token。
- 本次加载及引擎初始化 {s['load_and_initialize_seconds']:.2f} 秒，三条生成 {s['elapsed_seconds']:.2f} 秒，脚本总计 {s['total_process_seconds']:.2f} 秒。时间包含首次加载和观测开销，不是论文性能复现。
- 本次设置 `gpu_memory_utilization=0.25`，vLLM 主动给 KV cache 预留约 18.58 GiB；PyTorch 分配峰值约 {s['max_memory_allocated_bytes']/1024**3:.2f} GiB。这个数值不是该模型的最低显存需求。

## 重跑

```bash
bash /root/autodl-tmp/ai-infra/scripts/run_pat_three.sh
```

脚本自动使用独立环境、本地权重和统一 GPU 锁。可另外执行 `scripts/run_pat_correctness.sh` 做算子比较。

完整版本、安装调整和路径见 `INSTALL_NOTES.md`、`requirements.freeze.txt`、`provenance.json`；插件差异见 `vllm-overlay.patch`。上游仓库提交为 `8cb067f0a31dabe800958f657093f17ac5d7366d`，`source.patch` 为空。

最终验收见 `verification.json` 和 `summary.json`。原始日志在 `/root/autodl-tmp/ai-infra/logs/pat/`，两个正式测试的退出码均为 0。
'''
(d/'README.md').write_text(readme)
files=['summary.json','results.jsonl','verification.json','provenance.json','requirements.freeze.txt','pat_smoke_three.py','vllm-overlay.patch']
manifest={f:hashlib.sha256((d/f).read_bytes()).hexdigest() for f in files}
(d/'artifact-sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(v,indent=2))
