# AGENTS.md

## 常用命令
- **服务启动 (Serve)**: 固定监听 0.0.0.0:8000 (局域网固定IP访问)。命令: `python scripts/serve_gguf.py --port 8000`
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

### 双轨例外 (Linux 桌面 CUDA)
- **适用范围**: 仅 Linux WSL2 桌面开发机 (GTX 1660 6GB / CUDA 12.6)，入口为 `scripts/serve_cuda.py`。
- **放开项**: 目标机器改为上述 Linux 桌面机；模型上限放宽到 3B (如 Qwen2.5-3B)；计算后端改为 PyTorch + CUDA。
- **不放开项**: Mac M3 路径 (`scripts/serve.py`, MLX) 的 1.5B / Metal 约束不变，两轨互不影响；PTQ-only、无训练、内存口径等其余约束不变。

### 三轨例外 (Linux 桌面 CUDA + GGUF)
- **适用范围**: 同上 Linux WSL2 桌面开发机，第三轨入口为 `scripts/serve_gguf.py` (llama.cpp CUDA + GGUF 量化权重)，评测驱动为 `scripts/benchmark_quant.py`。
- **放开项**: 允许 llama.cpp CUDA 后端与 GGUF 量化格式（Q8_0 / Q4_K_M 等），模型上限同样 3B。
- **统一契约**: 三轨（MLX / PyTorch FP16 / llama.cpp GGUF）共享同一 OpenAI 兼容 API 与日志契约（Bearer 进程内鉴权、`/health`、`/v1/models`、四日志字面量），因测试客户端、报告格式与门禁命令一致。
- **不放开项**: 与双轨条目相同（Mac M3 轨不变；PTQ-only；无训练；内存口径含 KV Cache）。

## 本机内存雷区 (加载模型前必读)
- 活动监视器里的 "15G 已用" 包含 5-6GB 文件缓存(可释放) 和 3-4GB 压缩内存(实际压缩了10GB+数据)。
- **风险**: 加载超过 2-3GB 的模型会击穿文件缓存，逼迫操作系统解压大量闲置数据，引发 Swap 狂飙和系统卡死。严格遵守 1.5B 路线是唯一解。
  - 本段结论**仅适用于 Mac M3 轨**；Linux 桌面 CUDA 轨（见上文「双轨例外」/「三轨例外」，允许 3B）已由 `max_memory` / `n_gpu_layers` 显式上限 + 分层 offload 约束显存/内存峰值，不适用本条。

## 工程规则
- **寻找崩点**: 测出帕累托前沿，并报告量化到什么极限量位时模型逻辑完全崩溃。
- **诚实底线**: Apple Silicon 缺乏完整的 INT8 点积加速。如果发现 INT8 变小但比 FP16 慢，必须如实记录，禁止挑选好数据。
- **数据不入库**: 原始模型、GGUF/Safetensors 文件、校准数据集必须留在 .gitignore 中。
