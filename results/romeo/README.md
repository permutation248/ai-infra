# RoMeo 三段真实 CUDA 前向核验

目标是跑通公开项目的核心流程，不复现论文的完整精度或性能结果。

## 执行内容

- 真实 Qwen3-0.6B 权重：Qwen 官方 ModelScope 仓库；逐文件 revision、大小和 SHA256 位于模型目录 `download_manifest.json`。
- 原项目 `eval.get_model`：BF16 加载、Hadamard 旋转、28 层共 196 个线性投影转为 `OptMixedQLinear`。
- 原项目 QFactory：打包 INT4 主体与 INT8 离群部分，运行真实 sm80 CUDA GEMM，并使用 Triton 激活量化及 CUDA Hadamard。
- PyTorch examples 保存的 Wikitext-2 test 文本，取前 6144 个 token，切成 3 个不重叠的 2048-token 段，batch=1。保存输入 token、逐条 logits 形状/有限性、交叉熵、PPL、最后位置 top-5 token 和 CUDA 调用证据。

这条路径是完整模型前向/PPL评测，不是自回归生成或 HTTP 服务。`summary.json` 中的最后位置 top-5 是 logits 的检查结果，不表示生成了五个后续 token。

## 环境与必要调整

- 独立 venv 复用基础 PyTorch 2.3.0+cu121；使用本机 nvcc 12.1，避免升级至驱动不适配的 cu128。
- `lm_eval` 改为零样本评测时才导入；此核验未运行零样本任务。
- 移除 PyTorch 2.3 不支持的类级 `@torch._dynamo.disable` 装饰；本脚本本来就不使用 `torch.compile`，保持 eager 模型执行与原有 CUDA JIT 内核。
- `NO_USE_FASTER_HADAMARD_TRANSFORM=1` 时不导入未使用的 faster-hadamard 扩展；使用作者依赖的真实 fast-hadamard CUDA 扩展。
- fast-hadamard 仅构建 sm80；QFactory 编译并发上限设为 4。
- 采用作者仓库提供的 CUTLASS 补丁。
- 核验脚本将原有调优空间固定为合法的 NStage=2、Tile=128×128×128、Warp=64×64×128，跳过全量自动调优。CUDA 算法未替换为模拟实现。
- 量化设置：W4A4、bitweaver、Hadamard、activation/weight threshold=0.05，真实 `--qfactory-kernel`。离群数量按原实现向上取整到 256，故小模型上的实际离群比例高于 5%。未启用额外 SmoothQuant 校准、权重裁剪、融合旋转或多流优化。

源码提交、子模块、环境与补丁分别保存于 `source_commit.txt`、`submodules.txt`、`environment.freeze.txt`、`compatibility.patch`、`cutlass.patch`、`fast-hadamard-build.patch`。

## 重跑

```bash
BASE=/root/autodl-tmp/ai-infra
bash "$BASE/scripts/run_romeo.sh" 2>&1 | tee "$BASE/logs/romeo/rerun.log"
```

脚本内已使用全项目共享 GPU flock。最终验收以 `summary.json` 的 `status=success`、恰好 3 条 samples、196 个量化投影、非零真实 CUDA 调用数且全部返回 0 为准。首次前向耗时包括 JIT 编译，不能用作吞吐量比较。完整运行日志保存在 `logs/romeo/run.log`。
