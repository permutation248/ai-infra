# A800 三项目最小端到端验证

2026-12-08：PAT、RoMeo、AdaServe 均完成 3 条真实样例，退出码为 0，根端独立核查通过。源码、模型、环境和编译缓存保存在远端数据盘；本地保留输入、结果、日志、补丁和重跑脚本。

原始实验目录在 AutoDL 的 `/root/autodl-tmp/ai-infra`。运行命令以这台机器上已经准备好的环境为基础。

## 实测结果与时间

| 项目 | 实际运行的模型与流程 | 时间 |
|---|---|---|
| PAT | Qwen3-0.6B；vLLM V0 + PAT；3 条共享前缀生成 | 脚本 52.06 秒，其中加载/初始化 16.28 秒、生成 29.86 秒 |
| RoMeo | Qwen3-0.6B；196 个投影 Hadamard + INT4/INT8；3×2048 token 完整前向/PPL | 加载转换 1.45 秒；首条含冷 JIT 655.54 秒，后两条 0.188/0.186 秒 |
| AdaServe | Qwen2.5-1.5B target + 0.5B draft；3 条 SLO 请求的草稿→树选择→目标验证→终止 | 校准约 14.86 秒；正式进程含加载 17.90 秒 |

以上不是可互相比速度的性能基准：PAT/AdaServe 为生成，RoMeo 为完整前向/PPL，且带有观测开销。

首次准备主要消耗在下载和编译：PAT 本体编译约 4 分钟；RoMeo Hadamard 编译约 2 分 45 秒，20 个 GEMM 内核首次 JIT 约 11 分钟；AdaServe 原生引擎构建及兼容处理约半小时。下载、依赖准备与三项目编译部分并行，不能简单相加。最初 4–8 小时属于过宽的故障预留，并非计算三条数据的必要时间。

## 核心证据

- PAT：与 FlashAttention 参考比较最大误差 1.53e-5；实际 CUDA 调用 1148 次，解码 batch=2 时共享 9 个物理 KV 块（288 token）。3 条输出为 12/19/31 token，正常停止。
- RoMeo：28 层196个量化投影，2352 次真实 CUDA GEMM 全部返回 0；20 个 SM80 共享库，SASS 中有 INT4 Tensor Core 指令。三段 PPL 为23.2695、46.6271、42.3329，合并35.8125；未声称论文精度或加速结果。
- AdaServe：221 次草稿、111 次树选择/目标验证、199 次 SLO 实际选择和验证提交、3 次终止。逐请求有真实 draft token 接受；GUID、输入、SLO 与完成事件匹配。

AdaServe 前两条以 EOS 结束，第三条在 256-token 上限结束且小模型回答有技术不准确处。程序完整走到了请求终止，这次只验收功能路径，不验收回答质量或论文性能。模型生成的技术解释不应当作文档使用。

## 重跑

在已配置好的 A800 环境中串行执行下面的命令。

```bash
bash /root/autodl-tmp/ai-infra/scripts/run_pat_three.sh
bash /root/autodl-tmp/ai-infra/scripts/run_romeo.sh
bash /root/autodl-tmp/ai-infra/results/adaserve/run_smoke.sh
```

脚本内有统一 GPU 锁。使用相同模型、形状和保留的环境/缓存，不需要重复下载和编译。更换模型或矩阵形状可能触发新的 JIT。

查看进度：

```bash
/root/miniconda3/bin/python -u /root/autodl-tmp/ai-infra/scripts/status.py
```

每个项目的详细环境、补丁和结果分别见 `results/pat/README.md`、`results/romeo/RESULTS.md`、`results/adaserve/README.md`；总体机器可读验收为 `results/validation-summary.json`。

## 保存与硬件

- 远端源码：`repos/PAT`、`repos/RoMeo`、`repos/AdaServe-Artifact-Evaluation`，各自独立。
- NVIDIA A800 80GB PCIe，driver550.54.14，SM80。基础镜像 CUDA12.1；PAT 使用局部 CUDA12.4 编译器和独立 PyTorch2.7环境，没有替换驱动。
- 最终数据盘约使用28GB/190GB，可用约163GB；系统盘约用1.3GB/30GB。
- PAT 的19.73GiB PyTorch分配峰值主要来自主动预留KV缓存，不是0.6B模型最低需求；RoMeo峰值allocated3.585GiB/reserved5.699GiB。AdaServe的运行配置预留20000MiB framebuffer，非显存下限测试。

## GitHub 目录

`repos/` 中是固定到实验提交的三个作者仓库。下载源码时使用 `git clone --recurse-submodules https://github.com/permutation248/ai-infra.git`，或者在已有克隆中执行 `git submodule update --init --recursive`。训练和推理环境、模型权重、编译产物需要按各项目的说明准备。

- PAT 的插件覆盖及安装细节见 [PAT 安装记录](results/pat/INSTALL_NOTES.md)。
- RoMeo 的环境适配补丁位于 [RoMeo 结果目录](results/romeo/)，评测输入的获取命令见 [data/README.md](data/README.md)。
- AdaServe 的构建依赖和兼容补丁位于 [AdaServe 结果目录](results/adaserve/)。

PAT 于 2026-12-09 再次通过三条样例，脚本用时 19.98 秒。表格中的时间来自首次验收，最近一次见 [PAT 运行摘要](results/pat/summary.json)。
