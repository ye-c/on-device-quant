# Handoff: On-Device Quantization Code Implementation

工作目录：`/Users/yec/code/on-device-quant`
生成节点：项目结构已初始化，`AGENTS.md` 规则已定，选型已锁定 1.5B 级别（Qwen2.5-1.5B）。

## 1. 当前状态与下一步
**状态**：目录和空脚本已就绪，空 Git 仓库。
**下一步**：按顺序填充代码，跑通完整的「下载 -> 压测 -> 量化 -> 再压测」闭环。

## 2. 核心要求 (必读)
接手的 Agent 必须先阅读根目录的 `AGENTS.md`。那是物理红线，不可逾越。
重点提示：
1. **只准加载 1.5B 模型**，当前物理内存极度受限（剩余不到 2GB，主要靠文件缓存支撑）。
2. 使用 `mlx` (Apple 官方) 或 `llama-cpp-python`，强制走 Metal 后端。
3. **极简代码**：不要写过度设计的类和工厂。脚本能跑通 `download.py` -> `benchmark.py` 即可。

## 3. 具体任务执行清单 (Task List)

接手的 Agent 请按照以下顺序，分步与用户确认后执行（不要一次性全写完）：

### Task A: 下载基座与校准数据
- 目标模型：`Qwen/Qwen2.5-1.5B` (或其他 1.5B 模型，待用户最终确认)。
- 完善 `scripts/download.py`：使用 `huggingface_hub` 下载权重到 `models/`；下载一段小型的 wiki/新闻数据用于后续评测，存入 `data/`。

### Task B: 实现基线 Benchmark (FP16)
- 完善 `src/quant/mlx_runner.py`：实现模型的加载与文本生成。
- 完善 `src/metrics/`：实现基于 `psutil` 的 RSS 追踪，和生成耗时记录。
- 完善 `scripts/benchmark.py`：测出 FP16 状态下的 TTFT（首字延迟）、Decode 速度（RTF）和带 KV Cache 的峰值内存。

### Task C: 实施量化
- 完善 `scripts/quantize.py`：使用 `mlx-lm` 或其他工具，将基座量化为 INT8 和 INT4。
- 生成的量化权重存放在 `models/`，绝对不能进 Git。

### Task D: 压测与生成报告
- 用量化后的模型重新跑 `benchmark.py`。
- 完善 `scripts/evaluate.py` 计算不同位宽下的困惑度 (PPL)。
- **核心产出**：在 `README.md` 中输出量化的「帕累托前沿」，并指出精度崩溃的「崩点」。

## 4. 给下一位 Agent 的忠告
写代码时，遇到 OOM (Out Of Memory) 或 `Killed`，说明你挤爆了 macOS 的压缩内存池。**立即停止测试**，减小 batch size 或缩小 KV cache 上下文长度。不要试图加载大模型。
