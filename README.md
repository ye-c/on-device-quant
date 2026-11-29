# On-Device Quantization Experiment

## 目标
在端侧硬件（如 Mac M3 16GB、高内存压力状态下）进行 LLM 的量化实验。
针对 1.5B/3B 级别模型，度量量化对体积、推理速度 (RTF)、峰值内存和模型精度 (困惑度) 的影响。

## 目录结构
见 `project_structure.txt`。

## 实验管线
1. 下载基座模型 (`scripts/download.py`)。
2. 将基座量化为不同位宽档位 (`scripts/quantize.py`)。
3. 评测每档位的困惑度退化 (`scripts/evaluate.py`)。
4. 测试各档位的性能与内存消耗 (`scripts/benchmark.py`)。
