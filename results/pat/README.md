# PAT 最小 pipeline：已通过

2026-12-08 在单张 NVIDIA A800 80GB PCIe 上完成，真实加载 Qwen3-0.6B，运行 3 条样例。原始源码未作算法修改。

- CUDA 正确性比较通过；相对参考 FlashAttention 的最大绝对误差为 `1.52587890625e-05`，容差为 `0.01`，没有跳过比较。
- 真实生成结果位于 `results.jsonl`：3 条分别输出 12、19、31 token，均正常停止。
- vLLM V0 的 `PREFIX_ATTN` 后端实际调用 PAT CUDA 函数 **1148 次**；并发 batch 为 2，检测到 **9 个共享物理缓存块（288 token）**，共同文本前缀为 315 token。
- 本次加载及引擎初始化 16.28 秒，三条生成 29.86 秒，脚本总计 52.06 秒。时间包含首次加载和观测开销，不是论文性能复现。
- 本次设置 `gpu_memory_utilization=0.25`，vLLM 主动给 KV cache 预留约 18.58 GiB；PyTorch 分配峰值约 19.73 GiB。这个数值不是该模型的最低显存需求。

## 重跑

```bash
bash /root/autodl-tmp/ai-infra/scripts/run_pat_three.sh
```

脚本自动使用独立环境、本地权重和统一 GPU 锁。可另外执行 `scripts/run_pat_correctness.sh` 做算子比较。

完整版本、安装调整和路径见 `INSTALL_NOTES.md`、`requirements.freeze.txt`、`provenance.json`；插件差异见 `vllm-overlay.patch`。上游仓库提交为 `8cb067f0a31dabe800958f657093f17ac5d7366d`，`source.patch` 为空。

最终验收见 `verification.json` 和 `summary.json`。原始日志在 `/root/autodl-tmp/ai-infra/logs/pat/`，两个正式测试的退出码均为 0。

## 运行记录

`summary.json` 是 2026-12-09 的最近一次运行；`initial/summary.json`、`verification.json` 和 `logs/pat/smoke.log` 对应 2026-12-08 首次验收。两次三条输出一致。`artifact-sha256.json` 中的 summary 哈希对应首次运行记录。
