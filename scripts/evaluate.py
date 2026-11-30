#!/usr/bin/env python3
"""WikiText-2 标准滑动窗口困惑度（PPL）评测。

口径（spec D2 / E1，逐条写死以保证三档横向可比）：
- 纯文本直接 tokenize，**不注入 BOS/EOS**
- 窗口 ``--context-size``（默认 512）、步长 ``--stride``（默认 512），尾部不足一窗直接丢弃
- shift 对齐：``logits[:, :-1, :]`` 预测 ``tokens[:, 1:]``
- E1 精度：送入 cross_entropy 前 ``logits.astype(mx.float32)``，``reduction='sum'`` 逐窗总 NLL
  用 Python float 累加（bf16 千级求和实测有 0.3%~1% 截断误差，会污染 INT4 vs INT8 的差值判定）
- ``PPL = exp(total_nll / total_tokens)``

用法::

    .venv/bin/python3 scripts/evaluate.py --model-path models/Qwen2.5-1.5B-INT8
    .venv/bin/python3 scripts/evaluate.py --model-path models/Qwen2.5-1.5B-INT8 --max-windows 2

退出码：0 = 正常完成；1 = 环境内存不足/熔断/评测失败。
"""

import argparse
import gc
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # 支持 python3 scripts/evaluate.py 直接运行
    sys.path.insert(0, str(REPO_ROOT))

import psutil  # noqa: E402

from src.metrics.memory import MemoryTracker, OverloadAbort, conservative_available_bytes  # noqa: E402

DEFAULT_DATA_PATH = 'data/val.txt'
DEFAULT_CONTEXT_SIZE = 512
DEFAULT_STRIDE = 512
BACKOFF_ATTEMPTS = 3
BACKOFF_DELAY_S = 12


def log(msg):
    print(f'[evaluate] {msg}', flush=True)


def preflight_with_backoff(tracker):
    """预检失败最多 3 次 × 12s 复核（macOS 文件缓存释放有数十秒延迟）。"""
    for attempt in range(1, BACKOFF_ATTEMPTS + 1):
        try:
            info = tracker.preflight()
            if attempt > 1:
                log(f'第 {attempt} 次复核通过: swap={info["swap_used_mb"]}MB '
                    f'保守可用={info["conservative_avail_mb"]}MB')
            return info
        except MemoryError:
            if attempt == BACKOFF_ATTEMPTS:
                raise
            gc.collect()
            log(
                f'预检未通过（{attempt}/{BACKOFF_ATTEMPTS}）: 保守可用 '
                f'{conservative_available_bytes() / 1024**2:.0f}MB, '
                f'swap 已用 {psutil.swap_memory().used / 1024**2:.0f}MB；{BACKOFF_DELAY_S}s 后复核'
            )
            time.sleep(BACKOFF_DELAY_S)


def window_starts(total_tokens, context, stride):
    """完整窗起点；返回 (starts, 被丢弃的尾部 token 数)。"""
    starts = list(range(0, total_tokens - context + 1, stride))
    if not starts:
        return [], total_tokens
    tail = total_tokens - (starts[-1] + context)
    return starts, tail


def evaluate(model_path, data_path, context, stride, max_windows):
    from mlx_lm import load
    import mlx.core as mx
    import mlx.nn as nn

    text = Path(data_path).read_text(encoding='utf-8')
    tracker = MemoryTracker()
    # 预检两次是刻意保留的：第一次带 3×12s 退避（本脚本负责），
    # 第二次在 __enter__ 内无退避，作用是退避窗口内的竞态兼底。
    # 退避无法内置到 tracker（src/ 不在本任务白名单）。
    preflight_with_backoff(tracker)
    try:
        with tracker:
            started = time.perf_counter()
            model, tokenizer = load(str(model_path))
            load_seconds = time.perf_counter() - started

            token_ids = tokenizer.encode(text)  # 纯文本，无 BOS/EOS
            total_text_tokens = len(token_ids)
            starts, dropped = window_starts(total_text_tokens, context, stride)
            if not starts:
                raise RuntimeError(f'评测文本太短：{total_text_tokens} tokens < 窗口 {context}')
            selected = starts[:max_windows] if max_windows else starts
            log(
                f'模型 {model_path} | 文本 {total_text_tokens} tokens | 完整窗 {len(starts)} '
                f'（本次评估 {len(selected)}）| 丢弃尾部 {dropped} tokens | context={context} stride={stride}'
            )

            tokens = mx.array(token_ids)[None]  # [1, N]
            total_nll = 0.0  # E1：Python float 累加
            total_tokens = 0
            for index, start in enumerate(selected, start=1):
                if tracker.abort_event.is_set():
                    raise OverloadAbort(tracker.abort_reason or '内存熔断')
                window = tokens[:, start : start + context]
                logits = model(window)
                # E1：先转 fp32 再算 loss，避免 bf16 千级求和截断
                logits = logits[:, :-1, :].astype(mx.float32)
                targets = window[:, 1:]
                window_nll = nn.losses.cross_entropy(logits, targets, reduction='sum')
                mx.eval(window_nll)
                total_nll += float(window_nll)
                total_tokens += context - 1
                if index % 100 == 0 or index == len(selected):
                    elapsed = time.perf_counter() - started
                    log(
                        f'  {index}/{len(selected)} 窗 | {total_tokens} tokens | '
                        f'累计 NLL {total_nll:.2f} | 已耗时 {elapsed:.1f}s'
                    )
                    mx.clear_cache()

            elapsed = time.perf_counter() - started
            avg_loss = total_nll / total_tokens
            ppl = math.exp(avg_loss)
    except MemoryError as exc:  # 预检不过 / OverloadAbort
        print(f'[evaluate] 环境内存不足，非实现问题: {exc}', file=sys.stderr)
        return 1
    except Exception as exc:
        print(f'[evaluate] 评测失败（{type(exc).__name__}）: {exc}', file=sys.stderr)
        return 1

    stats = tracker.stats.as_dict() if tracker.stats else {}
    log(
        f'结果: windows={len(selected)} tokens={total_tokens} total_nll={total_nll:.4f} '
        f'avg_loss={avg_loss:.6f} PPL={ppl:.4f}'
    )
    log(
        f'耗时 {elapsed:.1f}s (载入 {load_seconds:.1f}s) | peak_rss={stats.get("peak_rss_mb")}MB '
        f'peak_metal={stats.get("peak_metal_mb")}MB swap_delta={stats.get("swap_delta_mb")}MB (全系统口径)'
    )
    print(f'PPL {ppl:.4f}')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description='WikiText-2 标准滑动窗口 PPL 评测（512/512、shift 对齐、fp32 累加）')
    parser.add_argument('--model-path', required=True, help='待评测模型目录')
    parser.add_argument('--data-path', default=DEFAULT_DATA_PATH, help='评测纯文本文件')
    parser.add_argument('--context-size', type=int, default=DEFAULT_CONTEXT_SIZE, help='上下文窗口 tokens')
    parser.add_argument('--stride', type=int, default=DEFAULT_STRIDE, help='滑窗步长 tokens')
    parser.add_argument('--max-windows', type=int, help='只评估前 N 个完整窗（冒烟自检用）')
    args = parser.parse_args(argv)

    if not Path(args.model_path).is_dir():
        print(f'[evaluate] 模型目录不存在: {args.model_path}', file=sys.stderr)
        return 1
    if not Path(args.data_path).is_file():
        print(f'[evaluate] 评测数据不存在: {args.data_path}', file=sys.stderr)
        return 1
    if args.max_windows is not None and args.max_windows < 1:
        print('[evaluate] --max-windows 必须 ≥ 1', file=sys.stderr)
        return 1

    return evaluate(
        args.model_path, args.data_path, args.context_size, args.stride, args.max_windows
    )


if __name__ == '__main__':
    sys.exit(main())