#!/usr/bin/env python3
"""1.5B 基座权重 PTQ 量化：串行生成 INT8 / INT4 量化模型。

产物::

    models/<model>-INT8/model.safetensors  （1.36GB ~ 1.84GB）
    models/<model>-INT4/model.safetensors  （0.765GB ~ 1.035GB）

用法::

    .venv/bin/python3 scripts/quantize.py                # 串行量化 8 与 4
    .venv/bin/python3 scripts/quantize.py --bits 8       # 只补跑单档（修复场景）
    .venv/bin/python3 scripts/quantize.py --verify-only  # 仅自检，不联网不加载模型

实现约束（来自 mlx_lm.convert 0.32.2 实装核查）：
- C1 目标目录只要存在就 ValueError → 残缺/需重跑时**仅** rmtree 自管的
  ``models/<model>-INT8|INT4`` 目录后再转换，绝不泛化删除。
- C2 ``convert`` 无返回值，模型随函数栈释放 → 返回后立即 ``mx.clear_cache()``
  + ``gc.collect()``；脚本不持有 model 引用，无需 del。
- C3 ``convert`` 内部 ``lazy=True`` 物化权重，故峰值不等于常驻 3.09GB + 全量中间张量。
- 熔断限制：``convert`` 是阻塞调用，Swap 熔断（>512MB 净增）只能在每套模型结束后的
  检查点生效，无法中断进行中的单个 convert。

退出码：0 = 产物就绪；1 = 自检失败/内存预检不过/熔断/转换失败。
"""

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # 支持 python3 scripts/quantize.py 直接运行
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics.memory import MemoryTracker, OverloadAbort  # noqa: E402

MODELS_DIR = REPO_ROOT / 'models'
DEFAULT_MODEL_PATH = 'models/Qwen2.5-1.5B'
WEIGHTS_FILE = 'model.safetensors'
REQUIRED_OUTPUT_FILES = ('config.json', 'tokenizer.json')
# AC2：±15% 区间，与幂等判定共用同一数字（RV5 已统一口径）。
# 单位口径：下面的 GB = 1024**3（GiB），即区间按二进制口径定义；
# 对应十进制 1.460GB~1.975GB / 0.821GB~1.111GB，实测两档两种口径都落区间。
GB = 1024**3
TARGETS = {
    8: {'dir_suffix': '-INT8', 'min_bytes': 1.36 * GB, 'max_bytes': 1.84 * GB},
    4: {'dir_suffix': '-INT4', 'min_bytes': 0.765 * GB, 'max_bytes': 1.035 * GB},
}


def log(msg):
    print(f'[quantize] {msg}', flush=True)


def fail(msg):
    print(f'[quantize] ERROR: {msg}', file=sys.stderr, flush=True)
    sys.exit(1)


def human(n):
    """同时给十进制 GB 与二进制 GiB，避免 AC2 口径歧义。"""
    return f'{n / 1e9:.3f}GB ({n / GB:.3f}GiB)'


def target_dir(bits, model_path, output_base):
    return output_base / (Path(model_path).name + TARGETS[bits]['dir_suffix'])


def _config_quantization(directory):
    """读产物 config.json 的 quantization 段；缺失或不可解析返回 None。"""
    try:
        config = json.loads((directory / 'config.json').read_text())
    except (OSError, ValueError):
        return None
    section = config.get('quantization')
    return section if isinstance(section, dict) else None


def target_problems(bits, directory, group_size, q_mode):
    """返回该档产物不满足判据的问题列表（空列表 = 就绪）。"""
    problems = []
    weights = directory / WEIGHTS_FILE
    if not directory.is_dir():
        return [f'目录不存在: {directory}']
    if not weights.is_file():
        problems.append(f'权重缺失: {weights.name}')
    else:
        size = weights.stat().st_size
        low, high = TARGETS[bits]['min_bytes'], TARGETS[bits]['max_bytes']
        if not low <= size <= high:
            problems.append(f'{weights.name} 体积 {human(size)} 越界 (期望 {human(low)}~{human(high)})')
    for name in REQUIRED_OUTPUT_FILES:
        path = directory / name
        if not path.is_file():
            problems.append(f'配置文件缺失: {name}')
        elif path.stat().st_size == 0:
            problems.append(f'配置文件为空: {name}')
    # 体积只能间接区分位宽：group_size / mode 改过体积几乎不变，必须直读 config
    section = _config_quantization(directory)
    if section is None:
        problems.append('config.json 缺少 quantization 段')
    else:
        expected = {'bits': bits, 'group_size': group_size, 'mode': q_mode}
        for key, want in expected.items():
            got = section.get(key)
            if got != want:
                problems.append(f'quantization.{key} = {got}，期望 {want}')
    return problems


def verify(model_path, output_base, group_size, q_mode, verbose=True):
    """两套产物齐全、尺寸合规且 quantization 元数据匹配 → True。

    --verify-only 走这条路径，不加载模型。
    """
    problems = []
    for bits in sorted(TARGETS):
        problems.extend(
            target_problems(
                bits, target_dir(bits, model_path, output_base), group_size, q_mode
            )
        )
    if not problems:
        if verbose:
            for bits in sorted(TARGETS):
                directory = target_dir(bits, model_path, output_base)
                size = (directory / WEIGHTS_FILE).stat().st_size
                log(f'INT{bits} 就绪: {directory} ({human(size)})')
        return True
    if verbose:
        for problem in problems:
            print(f'[quantize] 自检失败: {problem}', file=sys.stderr, flush=True)
    return False


def weights_numel(weights_path):
    """只读 safetensors header 求参数总量，不物化权重。"""
    with open(weights_path, 'rb') as fh:
        header_len = int.from_bytes(fh.read(8), 'little')
        header = json.loads(fh.read(header_len))
    total = 0
    for key, meta in header.items():
        if key == '__metadata__':
            continue
        numel = 1
        for dim in meta.get('shape', []):
            numel *= dim
        total += numel
    return total


def report_artifact(bits, directory, source_numel):
    """打印产物目录大小与实测 bits-per-weight（含 scales/biases 开销）。

    分母用**原生权重**参数量：量化 safetensors 的 weight 是 uint32 打包存储，
    其 header 里的 shape 是打包后的字数，直接当参数量会把 bpw 算大 4 倍。
    """
    weights = directory / WEIGHTS_FILE
    size = weights.stat().st_size
    bpw = size * 8 / source_numel if source_numel else float('nan')
    dir_size = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
    log(
        f'INT{bits} 产物: {directory} | 权重 {human(size)} | 目录合计 {human(dir_size)} '
        f'| 原生参数量 {source_numel / 1e9:.3f}B | bits-per-weight {bpw:.3f}'
    )
    low, high = TARGETS[bits]['min_bytes'], TARGETS[bits]['max_bytes']
    if not low <= size <= high:
        fail(f'INT{bits} 权重体积 {human(size)} 越界 (期望 {human(low)}~{human(high)})')


def quantize_one(bits, model_path, output_base, group_size, q_mode):
    """单档量化：清目标目录 → convert → 立即释放后端缓存与垃圾。"""
    import mlx.core as mx
    from mlx_lm import convert

    directory = target_dir(bits, model_path, output_base)
    # C1：convert 对已存在路径直接 ValueError，故先清空本档自管目录（仅限此两处）
    if directory.exists():
        log(f'清理 {bits}-bit 目标目录: {directory}')
        shutil.rmtree(directory)

    log(f'开始 INT{bits} 量化: {model_path} -> {directory} (group_size={group_size}, q_mode={q_mode})')
    started = time.perf_counter()
    # 不传 quant_predicate：按标准谓词全量量化（含 embedding），保证体积落区间
    convert(
        hf_path=str(model_path),
        mlx_path=str(directory),
        quantize=True,
        q_bits=bits,
        q_group_size=group_size,
        q_mode=q_mode,
    )
    # C2：convert 返回即模型已随栈释放；此处只清后端缓存与 Python 垃圾
    mx.clear_cache()
    gc.collect()
    log(f'INT{bits} 量化完成，耗时 {time.perf_counter() - started:.1f}s；已 clear_cache + gc.collect')
    report_artifact(bits, directory, weights_numel(Path(model_path) / WEIGHTS_FILE))


def run(args, ladder):
    model_path = Path(args.model_path)
    output_base = Path(args.output_dir)

    tracker = MemoryTracker()
    try:
        with tracker:
            for bits in ladder:
                if tracker.abort_event.is_set():
                    raise OverloadAbort(tracker.abort_reason or '内存熔断')
                info = tracker.preflight()  # 每套之前重新预检，压力累积不容忽视
                log(f'INT{bits} 预检通过: swap_used={info["swap_used_mb"]}MB '
                    f'保守可用={info["conservative_avail_mb"]}MB')
                quantize_one(bits, model_path, output_base, args.group_size, args.q_mode)
                if tracker.abort_event.is_set():
                    raise OverloadAbort(tracker.abort_reason or '内存熔断')
    except MemoryError as exc:  # 预检不过 / OverloadAbort
        print(
            f'[quantize] 环境内存不足，非实现问题: {exc}\n'
            '  处置: 等待系统缓存回收或关闭同机其他重任务后重跑；严禁下调阈值硬跑。',
            file=sys.stderr,
        )
        return 1

    stats = tracker.stats.as_dict() if tracker.stats else {}
    log(
        f'全周期内存: peak_rss={stats.get("peak_rss_mb")}MB peak_metal={stats.get("peak_metal_mb")}MB '
        f'swap_delta={stats.get("swap_delta_mb")}MB (全系统口径)'
    )
    if not verify(model_path, output_base, args.group_size, args.q_mode):
        return 1
    log('两套量化产物自检通过')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description='1.5B 基座权重 PTQ 量化：串行产出 INT8 与 INT4')
    parser.add_argument('--model-path', default=DEFAULT_MODEL_PATH, help='原生模型目录')
    parser.add_argument('--output-dir', default=str(MODELS_DIR), help='量化产物存放的父目录')
    parser.add_argument('--bits', type=int, choices=(8, 4), help='只量化单档（修复场景）')
    parser.add_argument('--group-size', type=int, default=64, help='量化分组大小')
    parser.add_argument('--q-mode', default='affine', help='量化模式')
    parser.add_argument('--verify-only', action='store_true', help='仅自检产物，不加载模型')
    args = parser.parse_args(argv)

    if args.verify_only:
        if verify(args.model_path, Path(args.output_dir), args.group_size, args.q_mode):
            return 0
        fail('量化产物不完整，请先执行 .venv/bin/python3 scripts/quantize.py')

    if not Path(args.model_path).is_dir():
        fail(f'原生模型目录不存在: {args.model_path}')

    ladder = [args.bits] if args.bits else [8, 4]
    pending = [
        bits for bits in ladder
        if target_problems(
            bits,
            target_dir(bits, args.model_path, Path(args.output_dir)),
            args.group_size,
            args.q_mode,
        )
    ]
    if not pending:
        log('两套量化产物已完整，跳过转换（如需重建先删除对应目录）')
        return 0
    return run(args, pending)


if __name__ == '__main__':
    sys.exit(main())