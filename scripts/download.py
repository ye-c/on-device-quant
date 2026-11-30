#!/usr/bin/env python3
"""下载 1.5B 基座模型与 WikiText-2 评测数据到本地。

产物：
  models/Qwen2.5-1.5B/   Qwen/Qwen2.5-1.5B 完整权重与分词配置
  data/val.txt           WikiText-2 raw test split（纯文本，约 1.26MB）

用法：
  python3 scripts/download.py                # 下载（已就绪则跳过）
  python3 scripts/download.py --verify-only  # 仅校验本地完整性，<5s 返回
  python3 scripts/download.py --force        # 忽略幂等检查重新下载

退出码：0 = 产物完整；1 = 校验失败/下载失败/环境不可用。
"""

import argparse
import json
import shutil
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / 'models'
DATA_DIR = REPO_ROOT / 'data'

MODEL_REPO = 'Qwen/Qwen2.5-1.5B'
MODEL_DIR = MODELS_DIR / 'Qwen2.5-1.5B'
WEIGHTS_FILE = 'model.safetensors'
WEIGHTS_BYTES = 3_087_467_144  # 3.087GB；仅在无 manifest 时作为离线 fallback
WEIGHTS_TOL = 0.05  # ±5%
# 下载时写入的各文件权威字节数（远端 meta.size），使『已就绪』判据能跟上上游重传；
# --verify-only 读它，仍然不联网
MANIFEST_FILE = MODEL_DIR / '.hf_sizes.json'
# tokenizer.json 供 fast tokenizer；vocab.json + merges.txt 供 BPE 回退路径
REQUIRED_MODEL_FILES = ('config.json', 'tokenizer.json', 'vocab.json', 'merges.txt')

DATASET_REPO = 'ggml-org/ci'
DATASET_ZIP = 'wikitext-2-raw-v1.zip'
VAL_FILE = DATA_DIR / 'val.txt'
VAL_MIN_BYTES = 1_000_000
VAL_MAX_BYTES = 2_000_000
ZIP_MEMBER_SUFFIX = 'test.raw'

MIN_FREE_BYTES = 4 * 1024**3  # 装配时逐片删，峰值 ≈ 单个大文件大小（3.1GB）+ 余量
# 本机出口代理对单连接限速（实测单流 25~134KB/s，8 并发聚合 ~770KB/s），
# 大文件必须分片并发才能拉完；连接常被代理中途切断，故片内续传 + 多次重试。
CHUNK_BYTES = 32 * 1024 * 1024
CHUNK_WORKERS = 8
LARGE_FILE_BYTES = 64 * 1024 * 1024
CHUNK_RETRIES = 8


def log(msg):
    print(f'[download] {msg}', flush=True)


def fail(msg):
    print(f'[download] ERROR: {msg}', file=sys.stderr, flush=True)
    sys.exit(1)


def human(n):
    return f'{n / 1024**3:.2f}GB' if n >= 1024**3 else f'{n / 1024**2:.2f}MB'


def incomplete_stubs(root):
    """递归查 HF 未完成分片标记。

    传 local_dir 时 HF 把中断的分片放在 .cache/huggingface/download/ 或
    .huggingface/download/ 下，文件名以 .incomplete 结尾；只扫顶层会漏判。
    """
    if not root.exists():
        return []
    return [p for p in root.rglob('*.incomplete') if p.is_file()]


def expected_weights_bytes():
    """权重期望字节数：下载时落盘的 manifest 优先，缺失则用常量 fallback。"""
    try:
        recorded = json.loads(MANIFEST_FILE.read_text()).get(WEIGHTS_FILE)
    except (OSError, ValueError):
        recorded = None
    return recorded if isinstance(recorded, int) and recorded > 0 else WEIGHTS_BYTES


def model_problems():
    """返回模型端不满足完整性判据的问题列表（空列表 = 通过）。"""
    problems = []
    if not MODEL_DIR.is_dir():
        return [f'模型目录不存在: {MODEL_DIR}']

    weights = MODEL_DIR / WEIGHTS_FILE
    if not weights.is_file():
        problems.append(f'权重文件缺失: {weights.name}')
    else:
        size = weights.stat().st_size
        expected = expected_weights_bytes()
        low = expected * (1 - WEIGHTS_TOL)
        high = expected * (1 + WEIGHTS_TOL)
        if not low <= size <= high:
            problems.append(
                f'{WEIGHTS_FILE} 大小 {human(size)} 越界 '
                f'(期望 {human(int(low))}~{human(int(high))})'
            )

    for name in REQUIRED_MODEL_FILES:
        path = MODEL_DIR / name
        if not path.is_file():
            problems.append(f'配置文件缺失: {name}')
        elif path.stat().st_size == 0:
            problems.append(f'配置文件为空: {name}')

    stubs = incomplete_stubs(MODEL_DIR)
    if stubs:
        problems.append(f'存在 {len(stubs)} 个未完成分片标记(.incomplete)，如 {stubs[0].name}')
    return problems


def data_problems():
    """返回数据端不满足完整性判据的问题列表（空列表 = 通过）。"""
    if not VAL_FILE.is_file():
        return [f'评测数据缺失: {VAL_FILE}']
    size = VAL_FILE.stat().st_size
    if not VAL_MIN_BYTES <= size <= VAL_MAX_BYTES:
        return [f'{VAL_FILE.name} 大小 {human(size)} 越界 (期望 1MB~2MB)']
    return []


def verify(verbose=True):
    """校验本地完整性；通过返回 True。"""
    problems = model_problems() + data_problems()
    if not problems:
        if verbose:
            log(f'完整性校验通过: {MODEL_DIR} / {VAL_FILE}')
        return True
    if verbose:
        for p in problems:
            print(f'[download] 校验失败: {p}', file=sys.stderr, flush=True)
    return False


def check_disk():
    free = shutil.disk_usage(REPO_ROOT).free
    if free < MIN_FREE_BYTES:
        fail(f'可用磁盘空间不足: {human(free)} < {human(MIN_FREE_BYTES)}')


# ---------------------------------------------------------------- 分片下载

def fetch_range(url, start, end, dest):
    """下载 url 的 [start, end] 字节区间到 dest，断点续传、已存满则跳过。"""
    expect = end - start + 1
    if dest.is_file() and dest.stat().st_size > expect:
        dest.unlink()  # 残留脏片，重下
    last = None
    for _ in range(CHUNK_RETRIES):
        have = dest.stat().st_size if dest.is_file() else 0
        if have == expect:
            return
        try:
            req = urllib.request.Request(
                url, headers={'Range': f'bytes={start + have}-{end}', 'Connection': 'close'}
            )
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest, 'ab') as fh:
                shutil.copyfileobj(resp, fh, 1024 * 256)
        except Exception as exc:  # 代理中途断连/超时/证书，续传重试
            last = f'{type(exc).__name__}: {exc}'
            time.sleep(2)
            continue
        have = dest.stat().st_size if dest.is_file() else 0
        if have == expect:
            return
        last = f'长度不符 {have} != {expect}'
    raise RuntimeError(f'分片 {start}-{end} 下载失败: {last}')


def download_file(url, size, target, label):
    """下单个文件：小文件单流，大文件分片并发（本机单流被限速）。"""
    if size == 0:  # 空文件无 Range 可下，直接落盘
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'')
        return
    if target.is_file() and target.stat().st_size == size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + '.part')

    if size <= LARGE_FILE_BYTES:
        fetch_range(url, 0, size - 1, part)
    else:
        chunk_dir = target.with_name(target.name + '.chunks')
        chunk_dir.mkdir(exist_ok=True)
        ranges = [(s, min(s + CHUNK_BYTES, size) - 1) for s in range(0, size, CHUNK_BYTES)]
        total = len(ranges)

        def work(idx):
            s, e = ranges[idx]
            fetch_range(url, s, e, chunk_dir / f'{idx:05d}.part')
            return idx

        with ThreadPoolExecutor(max_workers=CHUNK_WORKERS) as pool:
            for done, _ in enumerate(pool.map(work, range(total)), start=1):
                if done % 20 == 0 or done == total:
                    log(f'  {label}: {done}/{total} 分片 ({done * CHUNK_BYTES / 1024**3:.2f}GB)')
        with open(part, 'wb') as out:
            for idx in range(total):
                chunk = chunk_dir / f'{idx:05d}.part'
                with open(chunk, 'rb') as src:
                    shutil.copyfileobj(src, out, 1024 * 256)
                # 装配时立即删分片：峰值 ≈ size 而非 2×size，4GB 预检才自洽
                chunk.unlink()
        shutil.rmtree(chunk_dir)

    got = part.stat().st_size
    if got != size:
        fail(f'{label} 拼装后大小 {got} != 远端 {size}')
    part.replace(target)


def download_model():
    from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url

    if not model_problems():
        log('模型已就绪，跳过拉取')
        return

    # 清理上次 hub 中断残留的 .huggingface 分片标记，避免误判为半成品
    stale = MODEL_DIR / '.huggingface'
    if stale.is_dir():
        shutil.rmtree(stale)

    files = HfApi().list_repo_files(MODEL_REPO)
    log(f'拉取模型 {MODEL_REPO} ({len(files)} 个文件) -> {MODEL_DIR}')
    sizes = {}
    for name in files:
        url = hf_hub_url(MODEL_REPO, name)
        meta = get_hf_file_metadata(url=url)
        sizes[name] = meta.size
        download_file(url, meta.size, MODEL_DIR / name, name)

    # 落权威字节数，后续 verify 据此跟上上游重传，不再依赖硬编码常量
    MANIFEST_FILE.write_text(json.dumps(sizes, indent=2, sort_keys=True) + '\n')
    log(f'模型拉取完成: {MODEL_DIR}')


# ---------------------------------------------------------------- 数据

def extract_val_txt(zip_path):
    """从 wikitext zip 中按后缀匹配 test split，写入 data/val.txt。

    成员名不硬编码（上游为 wikitext-2-raw/wiki.test.raw），只用后缀定位。
    """
    with zipfile.ZipFile(zip_path) as zf:
        members = [n for n in zf.namelist() if n.endswith(ZIP_MEMBER_SUFFIX)]
        if not members:
            fail(f'{zip_path.name} 内未找到 *{ZIP_MEMBER_SUFFIX} 成员，清单: {zf.namelist()}')
        member = members[0]
        log(f'解压 {member} -> {VAL_FILE}')
        tmp = VAL_FILE.with_name(VAL_FILE.name + '.part')
        try:
            with zf.open(member) as src, open(tmp, 'wb') as dst:
                shutil.copyfileobj(src, dst)
            tmp.replace(VAL_FILE)
        finally:
            if tmp.is_file():
                tmp.unlink()


def prepare_data():
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    if not data_problems():
        log('评测数据已就绪，跳过拉取')
        return

    url = hf_hub_url(DATASET_REPO, DATASET_ZIP, repo_type='dataset')
    meta = get_hf_file_metadata(url=url)
    log(f'拉取数据集 {DATASET_REPO}/{DATASET_ZIP} ({human(meta.size)}) -> {DATA_DIR}')
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / DATASET_ZIP
    download_file(url, meta.size, zip_path, DATASET_ZIP)
    extract_val_txt(zip_path)

    # 清理下载残留：data/ 只留 val.txt，避免后续步骤遍历 data/ 时误读 zip 与缓存
    if zip_path.is_file():
        zip_path.unlink()
    for name in ('.cache', '.huggingface'):
        residue = DATA_DIR / name
        if residue.is_dir():
            shutil.rmtree(residue)


def main():
    parser = argparse.ArgumentParser(description='下载 Qwen2.5-1.5B 权重与 WikiText-2 评测数据')
    parser.add_argument('--verify-only', action='store_true', help='仅校验本地完整性，不联网')
    parser.add_argument('--force', action='store_true', help='忽略幂等检查，强制重新下载')
    args = parser.parse_args()

    if args.verify_only:
        # 不导入 huggingface_hub，保证 5 秒内返回
        if verify():
            sys.exit(0)
        fail('本地产物不完整，请先执行 python3 scripts/download.py')

    if not args.force and verify(verbose=False):
        log('本地产物已完整，跳过下载（--force 可强制重下）')
        sys.exit(0)

    check_disk()
    try:
        download_model()
        prepare_data()
    except Exception as exc:  # 网络/证书/认证/磁盘等一律显式非零退出
        fail(
            f'下载失败（{type(exc).__name__}）: {exc}\n'
            '  排查建议: 确认可访问 huggingface.co 与文件分发 CDN；\n'
            '  企业内网 TLS 拦截时需配置 CA bundle 或出口代理。'
        )

    if verify():
        sys.exit(0)
    fail('下载完成但完整性校验未通过')


if __name__ == '__main__':
    main()