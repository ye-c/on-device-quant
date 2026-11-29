# AGENTS.md

## Commands
- **Benchmark**: `python scripts/benchmark.py`
- **Quantize**: `python scripts/quantize.py`
- **Evaluate**: `python scripts/evaluate.py`
- **Format**: `uv run ruff check . --fix`

## Hard Constraints
- **Hardware Profile**: M3 (16GB unified memory).
- **Model Size Limit**: 1.5B (e.g., Qwen2.5-1.5B). Do NOT load 7B/8B models.
- **Engine**: Metal ONLY (Apple MLX or llama.cpp Metal backend).
- **Objective**: Constraint optimization. `minimize(size, RTF, peak_RSS) s.t. PPL_degradation <= threshold`.
- **Scope**: Post-Training Quantization (PTQ) only. No training, no backprop.
- **Memory Metric**: Peak RSS must include KV Cache under long contexts.

## Local Memory Caveats
- "15G Used" in Activity Monitor includes 5-6GB file-backed cache (evictable) and 3-4GB compressor (stores 10GB+). 
- **Risk**: Loading models larger than 2-3GB evicts file cache and forces the compressor to decompress, triggering massive Swap thrashing. Stick strictly to 1.5B models to avoid system freeze.

## Engineering Rules
- **Pareto Front**: Find and report the "breaking point" (where logic collapses).
- **Truthfulness**: Apple Silicon lacks full INT8 dotprod support. If INT8 is smaller but slower than FP16, report it honestly. Do not cherry-pick metrics.
- **Data**: Exclude raw models, GGUF/Safetensors, and calibration datasets from git.
