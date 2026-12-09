# RoMeo 实测结果

**通过：3/3。** 单张 NVIDIA A800 80GB PCIe，Qwen3-0.6B，28 层、196 个真实混合精度线性投影。每条都是完整模型前向及交叉熵/PPL，所有 logits 为有限值。

| 段 | token | PPL | 完整 forward 秒 | CUDA GEMM 次数 |
|---|---:|---:|---:|---:|
| 1 | 2048 | 23.269475 | 655.540344 | 784 |
| 2 | 2048 | 46.627067 | 0.187979 | 784 |
| 3 | 2048 | 42.332926 | 0.185828 | 784 |

第一条包含冷启动 CUDA JIT 编译；后两条复用缓存。以上不是论文性能结果，三段 PPL 也不能代表全量数据集精度。

- 3 段合并 PPL：35.812474。
- 模型加载和旋转/转换：1.453264 秒。
- PyTorch 峰值 allocated：3.585 GiB；reserved：5.699 GiB。它们不等于 nvidia-smi 所示进程总显存。
- 真实 QFactory CUDA GEMM 共 2352 次，返回码全部为 0；编译了 20 个 sm80 共享库。
- `a4w4-sm80.sass.txt` 含实际 `IMMA.16864.S4.S4.SAT` 指令；`artifact_manifest.json` 保存 CUDA 二进制和执行脚本 SHA256。
- RoMeo 源码提交：`5841be919a87fbe125a7dbc03cdffebc1e8b8964`。

配置与限制、重跑命令见 README.md；逐条输入摘要、logits 检查和最后位置 top-5 见 sample_outputs.jsonl；完整结果见 summary.json。
