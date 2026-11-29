# AGENTS.md

## 常用命令
- **基准测试 (Benchmark)**: `python scripts/benchmark.py`
- **量化转换 (Quantize)**: `python scripts/quantize.py`
- **精度评估 (Evaluate)**: `python scripts/evaluate.py`

## 硬性约束 (越界即报错)
- **目标机器**: Mac M3 (16GB 统一内存)。
- **模型大小上限**: 锁定 1.5B (如 Qwen2.5-1.5B)。绝对禁止加载 7B/8B 模型。
- **计算后端**: 仅限 Metal 硬件加速 (Apple MLX 或 llama.cpp Metal 后端)。
- **核心目标**: 约束优化。`minimize(体积, RTF, 峰值内存) s.t. 困惑度退化 <= 阈值`。
- **量化范围**: 仅限 PTQ (训练后量化)。无训练，无反向传播。
- **内存口径**: 评估峰值内存(RSS)时，必须包含长上下文下的 KV Cache 占用。

## 本机内存雷区 (加载模型前必读)
- 活动监视器里的 "15G 已用" 包含 5-6GB 文件缓存(可释放) 和 3-4GB 压缩内存(实际压缩了10GB+数据)。
- **风险**: 加载超过 2-3GB 的模型会击穿文件缓存，逼迫操作系统解压大量闲置数据，引发 Swap 狂飙和系统卡死。严格遵守 1.5B 路线是唯一解。

## 工程规则
- **寻找崩点**: 测出帕累托前沿，并报告量化到什么极限量位时模型逻辑完全崩溃。
- **诚实底线**: Apple Silicon 缺乏完整的 INT8 点积加速。如果发现 INT8 变小但比 FP16 慢，必须如实记录，禁止挑选好数据。
- **数据不入库**: 原始模型、GGUF/Safetensors 文件、校准数据集必须留在 .gitignore 中。
