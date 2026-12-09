from pathlib import Path
import json, hashlib, datetime
base=Path('/root/autodl-tmp/ai-infra');out=base/'results/romeo'
s=json.loads((out/'summary.json').read_text())
assert s['status']=='success'
assert len(s['samples'])==3 and s['quantized_linears']==196
assert all(x['finite_logits'] and x['input_tokens']==2048 and x['qfactory_cuda_launches']==784 for x in s['samples'])
assert s['qfactory_return_codes']=={'0':2352}
assert len(s['compiled_shared_objects'])==20
(out/'sample_outputs.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in s['samples']))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
manifest={'scripts':{p.name:sha(p) for p in (base/'scripts').glob('*romeo*') if p.is_file()},'kernels':[{'path':x,'bytes':Path(x).stat().st_size,'sha256':sha(Path(x))} for x in s['compiled_shared_objects']]}
(out/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2))
rows=['| 段 | token | PPL | 完整 forward 秒 | CUDA GEMM 次数 |','|---|---:|---:|---:|---:|']
for x in s['samples']:
    rows.append(f'| {x["index"]+1} | {x["input_tokens"]} | {x["perplexity"]:.6f} | {x["forward_seconds_including_first_use_jit"]:.6f} | {x["qfactory_cuda_launches"]} |')
text=f'''# RoMeo 实测结果

**通过：3/3。** 单张 NVIDIA A800 80GB PCIe，Qwen3-0.6B，28 层、196 个真实混合精度线性投影。每条都是完整模型前向及交叉熵/PPL，所有 logits 为有限值。

{chr(10).join(rows)}

第一条包含冷启动 CUDA JIT 编译；后两条复用缓存。以上不是论文性能结果，三段 PPL 也不能代表全量数据集精度。

- 3 段合并 PPL：{s['aggregate_perplexity']:.6f}。
- 模型加载和旋转/转换：{s['load_and_convert_seconds']:.6f} 秒。
- PyTorch 峰值 allocated：{s['peak_allocated_bytes']/2**30:.3f} GiB；reserved：{s['peak_reserved_bytes']/2**30:.3f} GiB。它们不等于 nvidia-smi 所示进程总显存。
- 真实 QFactory CUDA GEMM 共 2352 次，返回码全部为 0；编译了 20 个 sm80 共享库。
- `a4w4-sm80.sass.txt` 含实际 `IMMA.16864.S4.S4.SAT` 指令；`artifact_manifest.json` 保存 CUDA 二进制和执行脚本 SHA256。
- RoMeo 源码提交：`{s['source_commit']}`。

配置与限制、重跑命令见 README.md；逐条输入摘要、logits 检查和最后位置 top-5 见 sample_outputs.jsonl；完整结果见 summary.json。
'''
(out/'RESULTS.md').write_text(text)
print(text)
