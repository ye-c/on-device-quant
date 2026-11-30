#!/usr/bin/env python3
"""原生精度（bfloat16/fp16）基线推理压测：TTFT / Decode 吞吐 / 双口径内存峰值。

用法::

    .venv/bin/python3 scripts/benchmark.py --model-path models/Qwen2.5-1.5B --max-tokens 16
    .venv/bin/python3 scripts/benchmark.py --json   # 仅输出 JSON 报告

退出码：0 = 完成；1 = 环境内存不足/熔断/推理失败。
"""

import argparse
import gc
import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # 支持 python3 scripts/benchmark.py 直接运行
    sys.path.insert(0, str(REPO_ROOT))

import psutil  # noqa: E402

from src.metrics.latency import LatencyTracker  # noqa: E402
from src.metrics.memory import (  # noqa: E402
    MemoryTracker,
    conservative_available_bytes,
)
from src.quant.mlx_runner import MLXRunner  # noqa: E402

DEFAULT_MODEL_PATH = 'models/Qwen2.5-1.5B'
DEFAULT_PROMPT = 'The quick brown fox jumps over the lazy dog because'
DEFAULT_MAX_TOKENS = 128
MEMORY_FORMULA = '保守可用内存 = available - 800MB 预留（available 已含 free/inactive/speculative）'
BACKOFF_ATTEMPTS = 3
BACKOFF_DELAY_S = 12


def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return 'unknown'


def _read_config(model_path):
    try:
        return json.loads((Path(model_path) / 'config.json').read_text())
    except (OSError, ValueError):
        return {}


def _model_precision(model_path):
    """返回 ``(短标签, 量化超参或 None)``。

    D1：优先看 config.json 的 quantization 段（量化产物）→ ``INT8`` / ``INT4``；
    否则取权重 dtype（原生 bfloat16/fp16）。超参只进明细，不进标题。
    """
    config = _read_config(model_path)
    quant = config.get('quantization')
    if isinstance(quant, dict) and quant.get('bits'):
        detail = {key: quant.get(key) for key in ('bits', 'group_size', 'mode')}
        return f'INT{quant["bits"]}', detail
    dtype = config.get('torch_dtype') or config.get('dtype')
    return str(dtype or 'unknown'), None


def preflight_with_backoff(memory):
    """预检失败最多 3 次 × 12s 复核（macOS 文件缓存释放有数十秒延迟）。"""
    for attempt in range(1, BACKOFF_ATTEMPTS + 1):
        try:
            info = memory.preflight()
            if attempt > 1:
                print(
                    f'[benchmark] 第 {attempt} 次复核通过: swap={info["swap_used_mb"]}MB '
                    f'保守可用={info["conservative_avail_mb"]}MB',
                    file=sys.stderr,
                )
            return info
        except MemoryError:
            if attempt == BACKOFF_ATTEMPTS:
                raise
            gc.collect()
            print(
                f'[benchmark] 预检未通过（{attempt}/{BACKOFF_ATTEMPTS}）: 保守可用 '
                f'{conservative_available_bytes() / 1024**2:.0f}MB, '
                f'swap 已用 {psutil.swap_memory().used / 1024**2:.0f}MB；'
                f'{BACKOFF_DELAY_S}s 后复核',
                file=sys.stderr,
            )
            time.sleep(BACKOFF_DELAY_S)


def build_report(args, runner, gen, memory):
    stats = memory.stats.as_dict() if memory.stats else {}
    precision, quantization = _model_precision(args.model_path)
    return {
        'environment': {
            'python': platform.python_version(),
            'machine': platform.machine(),
            'macos': platform.mac_ver()[0],
            'mlx': _version('mlx'),
            'mlx-lm': _version('mlx-lm'),
            'psutil': _version('psutil'),
        },
        'model': {
            'path': str(args.model_path),
            'precision': precision,
            'quantization': quantization,
            'load_seconds': runner.load_seconds,
            'prompt': args.prompt,
            'prompt_chars': len(args.prompt),
            'max_tokens': args.max_tokens,
            'sampler': gen['sampler'],
        },
        'metrics': {
            'ttft_ms': gen['ttft_ms'],
            'decode_tokens_per_s': gen['decode_tokens_per_s'],
            'prompt_tokens': gen['prompt_tokens'],
            'generated_tokens': gen['generated_tokens'],
            'inference_seconds': gen['inference_seconds'],
            'finish_reason': gen['finish_reason'],
        },
        'memory': {
            'baseline_rss_mb': stats.get('baseline_rss_mb'),
            'peak_rss_mb': stats.get('peak_rss_mb'),
            'rss_delta_mb': stats.get('rss_delta_mb'),
            'peak_metal_mb': stats.get('peak_metal_mb'),
            'swap_used_base_mb': stats.get('swap_used_base_mb'),
            'swap_used_peak_mb': stats.get('swap_used_peak_mb'),
            'swap_delta_mb': stats.get('swap_delta_mb'),
            'conservative_avail_mb': stats.get('conservative_avail_mb'),
            'conservative_avail_after_mb': stats.get('conservative_avail_after_mb'),
            'formula': MEMORY_FORMULA,
            'swap_scope': '全系统口径（psutil.swap_memory）',
        },
        'output': {'text': gen['text']},
    }


def print_table(report):
    env, model, metrics, memory = (
        report['environment'],
        report['model'],
        report['metrics'],
        report['memory'],
    )
    rows = [
        ('env', f"macOS {env['macos']} / {env['machine']} / python {env['python']}"),
        ('backend', f"mlx {env['mlx']} / mlx-lm {env['mlx-lm']} / psutil {env['psutil']}"),
        ('model', f"{model['path']} ({model['precision']}) load {model['load_seconds']}s"),
        ('prompt', f"{model['prompt_chars']} chars / {metrics['prompt_tokens']} tokens"),
        ('max_tokens', model['max_tokens']),
        ('TTFT (ms)', metrics['ttft_ms']),
        ('Decode (tokens/s)', metrics['decode_tokens_per_s']),
        ('generated tokens', metrics['generated_tokens']),
        ('inference (s)', metrics['inference_seconds']),
        ('Peak RSS (MB)', f"{memory['peak_rss_mb']} (base {memory['baseline_rss_mb']}, +{memory['rss_delta_mb']})"),
        ('Peak Metal (MB)', memory['peak_metal_mb']),
        ('Swap delta (MB)', f"{memory['swap_delta_mb']} (系统口径, base {memory['swap_used_base_mb']})"),
        ('conservative avail (MB)', f"preflight {memory['conservative_avail_mb']} → after {memory['conservative_avail_after_mb']}"),
        ('continuation', report['output']['text'].replace('\n', ' ')[:120]),
    ]
    width = max(len(k) for k, _ in rows)
    print('=' * (width + 44))
    print(f"Native Baseline Benchmark（{model['precision']}）")
    print('=' * (width + 44))
    for key, value in rows:
        print(f'{key.ljust(width)} : {value}')
    print(f'{"memory formula".ljust(width)} : {memory["formula"]}')
    print('=' * (width + 44))


def main(argv=None):
    parser = argparse.ArgumentParser(description='原生精度基线压测：TTFT / Decode 吞吐 / 双口径内存峰值')
    parser.add_argument('--model-path', default=DEFAULT_MODEL_PATH, help='本地模型目录')
    parser.add_argument('--prompt', default=DEFAULT_PROMPT, help='续写型基座 prompt')
    parser.add_argument('--max-tokens', type=int, default=DEFAULT_MAX_TOKENS, help='生成长度上限')
    parser.add_argument('--json', action='store_true', help='只输出 JSON 报告')
    args = parser.parse_args(argv)

    if not Path(args.model_path).is_dir():
        print(f'[benchmark] 模型目录不存在: {args.model_path}', file=sys.stderr)
        return 1
    if args.max_tokens < 2:
        print('[benchmark] --max-tokens 至少为 2，否则无 decode 阶段可测', file=sys.stderr)
        return 1

    memory = MemoryTracker()
    try:
        preflight_with_backoff(memory)
        with memory:
            runner = MLXRunner(args.model_path).load()
            gen = runner.generate(
                args.prompt, args.max_tokens, LatencyTracker(), memory.abort_event
            )
    except MemoryError as exc:  # 预检不过 / OverloadAbort 熔断
        print(f'[benchmark] 环境内存不足，非模型问题: {exc}', file=sys.stderr)
        return 1
    except Exception as exc:  # 载入/推理失败如实报错，不静默
        print(f'[benchmark] 推理失败（{type(exc).__name__}）: {exc}', file=sys.stderr)
        return 1

    report = build_report(args, runner, gen, memory)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_table(report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())