# PAT 单卡最小 pipeline 的安装记录

目标是 Qwen3-0.6B 的三条真实生成及共享前缀解码验证；没有运行论文的吞吐实验、全量数据集或完整性能复现。

- 仓库：`/root/autodl-tmp/ai-infra/repos/PAT`，分支 `ae`，提交 `8cb067f0a31dabe800958f657093f17ac5d7366d`。
- 独立环境：`/root/autodl-tmp/ai-infra/envs/pat`。Python 3.12.3，PyTorch 2.7.0+cu126，vLLM 0.9.0+cu126，Transformers 4.53.0。
- 局部 CUDA 编译器：`/root/autodl-tmp/ai-infra/toolchains/pat-cuda`，nvcc 12.4.99。没有替换系统 CUDA 12.1 或驱动。
- CUTLASS：v3.9.2，提交 `ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e`，只保留编译需要的头文件及 LICENSE，位于 `toolchains/pat-cutlass`。
- NumPy 使用 1.26.4，原因是作者列出的 1.24.0 不支持此环境的 Python 3.12；其他实际版本见 `requirements.freeze.txt`。
- vLLM 使用官方 cu126 二进制 wheel，将 PAT 仓库自带的 7 个 Python 插件文件覆盖进去；没有从头编译 vLLM。原始文件在编译时从官方 wheel 提取到 `original-vllm-files/`。覆盖清单与补丁见 `overlay-files.json` 和 `vllm-overlay.patch`。
- PAT 本体按原源码完整编译，`MAX_JOBS=4`，SM80。`source.patch` 为空意味着原算法代码没有改动；观测代码独立放在 `pat_smoke_three.py`。
- 首次编译后的 import 检查曾因工作目录仍在源码根目录而遮蔽已安装扩展失败；离开该目录后 import 成功。原始日志保留为 `logs/pat/build-attempt1.log`，修正后的脚本与成功检查在 `logs/pat/build.log`。

已保留官方 vLLM wheel、编译出的 PAT wheel、CUDA 编译对象和依赖缓存，位于 `wheels/`、`repos/PAT/build/`、`cache/uv-pat/`。`provenance.json` 记录源码及 wheel 哈希。

## 重跑

```bash
bash /root/autodl-tmp/ai-infra/scripts/run_pat_correctness.sh
bash /root/autodl-tmp/ai-infra/scripts/run_pat_three.sh
```

脚本使用统一的 `gpu.lock`，所以在其他项目使用 GPU 时会等待。正确性检查明确要求参考 FlashAttention 可用，避免把跳过比较误算成通过。

三条生成的执行方式是先运行第一条真实样例建立前缀缓存，再将另外两条作为一个 batch 生成。脚本加载真实 Qwen3-0.6B 权重，使用 vLLM V0 的 `PREFIX_ATTN` 后端、FP16、TP=1、上下文上限 1024、并发上限 3、block size 32、prefix caching 和 eager 模式。每条最多生成 48 token，至少生成 8 token。

观测代码统计实际 `prefix_attn_with_kvcache` 调用数，并检查并发解码请求是否持有相同的前缀物理 block。它只做计数和读取 metadata，不替换 CUDA 算法；观测本身有额外开销，所以这些耗时只能用于运行记录，不能当作性能基准结论。

最终结果文件为 `results.jsonl`（3 条输出）和 `summary.json`（路径证据及时间）；只有 `summary.json` 中 `passed: true` 且 correctness 的退出码为 0，才算本次最小 pipeline 验收通过。
