#!/usr/bin/env python3
"""客观评测驱动：3B 模型多档后量化的帕累托前沿与崩点探针。

设计要点（对应 plan §2.5 / spec FR5、FR6）：
  - 每个评测点（P1–P4）、每档长上下文、以及崩点探针都在**独立子进程**中执行，
    避免 CUDA 运行时与显存相互污染；子进程把结果打成一行 ``RESULT_JSON`` 回传父进程。
  - 同一测试集、同一解码策略（贪婪，temperature=0）、同一基准上下文 ``-c 4096``。
  - 显存口径统一用 ``nvidia-smi`` 全卡 used（MiB）采样，含桌面基线；同时报采样基线。
  - 遇 OOM / 子进程异常退出：记录 ``{point, -c, vram, 失败原因}`` 后继续，不整体中止。

用法::

    uv run python scripts/benchmark_quant.py                     # 跑全部点并写报告
    uv run python scripts/benchmark_quant.py --points p3 p4      # 只跑指定点
    uv run python scripts/benchmark_quant.py --report /path.md    # 覆盖报告路径

内部模式（父进程调用，勿手工使用）::

    uv run python scripts/benchmark_quant.py --run-point p3 --model x.gguf --ngl 99 --n-ctx 4096
"""

import argparse
import ctypes
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
GGUF_DIR = REPO_ROOT / 'models' / 'Qwen2.5-3B-GGUF'
TORCH_MODEL = REPO_ROOT / 'models' / 'Qwen2.5-3B'
SESSION_DIR = Path('/home/yec/.config/coherd/sessions/ww-20261130222004-26377')
DEFAULT_REPORT = SESSION_DIR / 'ww-20261201014000-01.quant-report.md'

MODELS = {
    'f16': GGUF_DIR / 'Qwen2.5-3B-f16.gguf',
    'q8_0': GGUF_DIR / 'Qwen2.5-3B-Q8_0.gguf',
    'q4_k_m': GGUF_DIR / 'Qwen2.5-3B-Q4_K_M.gguf',
    'q3_k_m': GGUF_DIR / 'Qwen2.5-3B-Q3_K_M.gguf',
}

BASE_CTX = 4096
LONG_CTX = 32768
MAX_TOKENS = 64
PROMPTS = [
    'Count from 1 to 20.',
    'Write a short paragraph about the sea.',
    'List three primary colors and explain why the sky is blue.',
]

# 崩点探针题面：10 道结构化抽取 + 10 道算术/逻辑
JSON_PROMPTS = [
    'Extract JSON only: Name: Alice, Age: 30, City: Paris.',
    'Extract JSON only: Product: laptop, Price: 1299, Stock: 5.',
    'Extract JSON only: Flight AA123, From Tokyo, To Sydney, Gate 12.',
    'Extract JSON only: Author: Orwell, Title: 1984, Year: 1949.',
    'Extract JSON only: Event: WWDC, Month: June, Location: San Jose.',
    'Extract JSON only: User: bob, Email: bob@example.com, Role: admin.',
    'Extract JSON only: Order 77, 3 items, total 45.50, status shipped.',
    'Extract JSON only: Song: Yesterday, Artist: Beatles, Length: 2:05.',
    'Extract JSON only: City: Berlin, Population: 3600000, Country: Germany.',
    'Extract JSON only: Server: web-01, CPU: 8 cores, RAM: 16GB.',
]
REASON_PROMPTS = [
    'What is 17 + 26? Answer with the number only.',
    'What is 144 divided by 12? Answer with the number only.',
    'If a train travels 60 km in 45 minutes, what is its speed in km/h? Answer with the number only.',
    'What is the next number in the sequence 2, 4, 8, 16, ...? Answer with the number only.',
    'A dozen eggs cost 3.60. What does one egg cost in cents? Answer with the number only.',
    'What is 25 percent of 80? Answer with the number only.',
    'How many sides does a hexagon have? Answer with the number only.',
    'What is 9 squared minus 7 squared? Answer with the number only.',
    'Tom has 3 apples, buys 5 more, gives away 2. How many remain? Answer with the number only.',
    'What is the sum of the first five positive even numbers? Answer with the number only.',
]

DEGENERATE_RE = re.compile(r'(.)\1{4,}', re.DOTALL)


# ---------------------------------------------------------------- 通用工具


def preload_cuda_libs() -> None:
    """import llama_cpp 之前预加载 venv 内的 cublas/cudart（RTLD_GLOBAL）。"""
    site = REPO_ROOT / '.venv' / 'lib' / 'python3.12' / 'site-packages'
    for lib in (
        site / 'nvidia' / 'cublas' / 'lib' / 'libcublas.so.12',
        site / 'nvidia' / 'cuda_runtime' / 'lib' / 'libcudart.so.12',
    ):
        if lib.is_file():
            ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)


def gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


class VramSampler:
    """后台采样全卡显存 used(MiB) 与当前进程 RSS(MiB)。"""

    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.vram: list[int] = []
        self.rss: list[int] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self):
        import psutil

        proc = psutil.Process()

        def loop():
            while not self._stop.is_set():
                v = gpu_used_mib()
                if v is not None:
                    self.vram.append(v)
                self.rss.append(int(proc.memory_info().rss / (1024 * 1024)))
                self._stop.wait(self.interval)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def summary(self) -> dict:
        return {
            'vram_peak_mib': max(self.vram) if self.vram else None,
            'vram_base_mib': min(self.vram) if self.vram else None,
            'rss_peak_mib': max(self.rss) if self.rss else None,
            'samples': len(self.vram),
        }


def emit(result: dict) -> None:
    print('RESULT_JSON ' + json.dumps(result, ensure_ascii=False), flush=True)


# ---------------------------------------------------------------- 子进程测点


def run_torch_point() -> dict:
    """P1：PyTorch + Transformers FP16（GPU/CPU 分层 offload）。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

    tok = AutoTokenizer.from_pretrained(str(TORCH_MODEL))
    with VramSampler() as sampler:
        model = AutoModelForCausalLM.from_pretrained(
            str(TORCH_MODEL),
            torch_dtype=torch.float16,
            attn_implementation='sdpa',
            device_map='auto',
            max_memory={0: '4.6GiB', 'cpu': '5GiB'},
            low_cpu_mem_usage=True,
        )
        model.eval()
        device_map = getattr(model, 'hf_device_map', {}) or {}
        cpu_modules = sorted({k for k, v in device_map.items() if str(v) == 'cpu'})
        total_modules = len(device_map)

        ttfts, rates, texts = [], [], []
        for prompt in PROMPTS:
            ids = tok(f'user: {prompt}\nassistant:', return_tensors='pt').input_ids
            streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
            kwargs = {
                'input_ids': ids,
                'max_new_tokens': MAX_TOKENS,
                'do_sample': False,
                'pad_token_id': tok.eos_token_id,
                'streamer': streamer,
            }
            def _generate():
                with torch.inference_mode():
                    model.generate(**kwargs)

            t0 = time.perf_counter()
            thread = threading.Thread(target=_generate, daemon=True)
            thread.start()
            ttft = None
            produced = 0
            pieces = []
            for piece in streamer:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                produced += 1
                pieces.append(piece)
            thread.join()
            total = time.perf_counter() - t0
            ttfts.append(ttft or total)
            rates.append(produced / max(total - (ttft or 0), 1e-6))
            texts.append(''.join(pieces)[:120])

        del model
        torch.cuda.empty_cache()

    return {
        'point': 'P1',
        'engine': 'PyTorch + Transformers',
        'quant': 'FP16 (safetensors)',
        'n_ctx': BASE_CTX,
        'ngl': None,
        'offload': f'{len(cpu_modules)}/{total_modules} 模块在 CPU',
        'ttft_s': round(statistics.mean(ttfts), 3),
        'tok_s': round(statistics.mean(rates), 2),
        'sample_texts': texts,
        **sampler.summary(),
    }


def run_llamacpp_point(model_path: Path, ngl: int, n_ctx: int, tag: str) -> dict:
    """P2–P4 与长上下文专项：llama.cpp GGUF。"""
    preload_cuda_libs()
    from llama_cpp import Llama

    with VramSampler() as sampler:
        t_load0 = time.perf_counter()
        llm = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_gpu_layers=ngl,
            verbose=False,
            seed=0,
        )
        load_s = time.perf_counter() - t_load0

        ttfts, rates, texts, token_counts = [], [], [], []
        for prompt in PROMPTS:
            t0 = time.perf_counter()
            ttft = None
            produced = 0
            pieces = []
            for piece in llm(
                f'user: {prompt}\nassistant:',
                max_tokens=MAX_TOKENS,
                temperature=0.0,
                stop=['\nuser:', '\nassistant:'],
                echo=False,
                stream=True,
            ):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                produced += 1
                pieces.append(piece['choices'][0].get('text', ''))
            total = time.perf_counter() - t0
            ttfts.append(ttft or total)
            rates.append(produced / max(total - (ttft or 0), 1e-6))
            texts.append(''.join(pieces)[:120])
            token_counts.append(produced)
        del llm

    return {
        'point': tag,
        'engine': 'llama.cpp CUDA',
        'quant': model_path.stem,
        'n_ctx': n_ctx,
        'ngl': ngl,
        'offload': '全部驻留显存' if ngl >= 99 else f'n_gpu_layers={ngl}',
        'load_s': round(load_s, 2),
        'ttft_s': round(statistics.mean(ttfts), 3),
        'tok_s': round(statistics.mean(rates), 2),
        'tokens': token_counts,
        'sample_texts': texts,
        **sampler.summary(),
    }


def run_crash_probe(model_path: Path, ngl: int = 99, n_ctx: int = BASE_CTX) -> dict:
    """崩点探针：结构化抽取 + 算术/逻辑，按测前判据判定是否崩溃。"""
    preload_cuda_libs()
    from llama_cpp import Llama

    items = []
    with VramSampler() as sampler:
        llm = Llama(model_path=str(model_path), n_ctx=n_ctx, n_gpu_layers=ngl, verbose=False, seed=0)
        for kind, prompts in (('json', JSON_PROMPTS), ('reason', REASON_PROMPTS)):
            for i, prompt in enumerate(prompts, 1):
                try:
                    out = llm(
                        f'user: {prompt}\nassistant:',
                        max_tokens=96,
                        temperature=0.0,
                        stop=['\nuser:', '\nassistant:'],
                        echo=False,
                    )
                    text = out['choices'][0]['text'].strip()
                except Exception as exc:  # 单题失败不中止
                    text = f'<generation error: {exc}>'
                ok = False
                if kind == 'json':
                    body = text
                    if '```' in body:
                        body = body.split('```')[1]
                        body = body.split('\n', 1)[1] if '\n' in body else body
                    match = re.search(r'\{.*\}', body, re.DOTALL)
                    if match:
                        try:
                            json.loads(match.group())
                            ok = True
                        except Exception:
                            ok = False
                degenerate = bool(DEGENERATE_RE.search(text)) or '\ufffd' in text
                items.append(
                    {
                        'kind': kind,
                        'idx': i,
                        'ok': ok,
                        'degenerate': degenerate,
                        'text': text[:160],
                    }
                )
        del llm

    json_items = [i for i in items if i['kind'] == 'json']
    json_ok = sum(1 for i in json_items if i['ok'])
    json_rate = json_ok / len(json_items)
    degen = sum(1 for i in items if i['degenerate'])
    crashed = json_rate < 0.6 or degen > 3
    return {
        'point': 'probe',
        'quant': model_path.stem,
        'n_ctx': n_ctx,
        'ngl': ngl,
        'json_ok': json_ok,
        'json_total': len(json_items),
        'json_rate': round(json_rate, 3),
        'degenerate': degen,
        'items_total': len(items),
        'crashed': crashed,
        'criterion': 'structured<60% 或 乱码/退化>3/20 判崩',
        'items': items,
        **sampler.summary(),
    }


# ---------------------------------------------------------------- 父进程编排


def run_child(args_list: list[str], timeout: int) -> dict:
    """以独立子进程运行一个测点，返回解析后的 RESULT_JSON 或失败原因。"""
    cmd = [sys.executable, str(Path(__file__).resolve()), *args_list]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {'error': 'timeout', 'detail': f'超过 {timeout}s'}
    for line in proc.stdout.splitlines():
        if line.startswith('RESULT_JSON '):
            return json.loads(line[len('RESULT_JSON ') :])
    tail = (proc.stderr or proc.stdout or '').strip().splitlines()[-6:]
    detail = ' | '.join(tail)
    if 'out of memory' in detail.lower() or 'CUDA error' in detail or proc.returncode in (-9, -11):
        return {'error': 'OOM', 'detail': detail, 'returncode': proc.returncode}
    return {'error': 'child_failed', 'detail': detail, 'returncode': proc.returncode}


def sweep_ngl_f16(max_ngl: int = 99, n_ctx: int = BASE_CTX) -> dict:
    """P2：从 99 起递减试探，找出不 OOM 的最大 n_gpu_layers（步长 4 + 端点细化）。"""
    path = MODELS['f16']
    attempts = []
    chosen = None
    prev_fail = max_ngl + 1
    for ngl in range(max_ngl, -1, -4):
        res = run_child(
            ['--run-point', 'llamacpp', '--model', str(path), '--ngl', str(ngl), '--n-ctx', str(n_ctx), '--tag', 'P2-sweep'],
            timeout=420,
        )
        ok = 'error' not in res
        attempts.append({'ngl': ngl, 'ok': ok, 'vram': res.get('vram_peak_mib'), 'error': res.get('error')})
        print(f'  sweep ngl={ngl}: {"OK" if ok else res.get("error")}', flush=True)
        if ok:
            chosen = ngl
            break
        prev_fail = ngl
    # 端点细化：在 (chosen, prev_fail) 之间尝试更高 ngl
    if chosen is not None:
        for ngl in range(min(chosen + 4, prev_fail - 1), chosen, 1):
            res = run_child(
                ['--run-point', 'llamacpp', '--model', str(path), '--ngl', str(ngl), '--n-ctx', str(n_ctx), '--tag', 'P2-sweep'],
                timeout=420,
            )
            ok = 'error' not in res
            attempts.append({'ngl': ngl, 'ok': ok, 'vram': res.get('vram_peak_mib'), 'error': res.get('error')})
            print(f'  refine ngl={ngl}: {"OK" if ok else res.get("error")}', flush=True)
            if ok:
                chosen = ngl
            else:
                break
    return {'chosen': chosen, 'attempts': attempts}


def service_check_q8_0(port: int = 18090) -> dict:
    """N3：用 test_client 直连模式对 Q8_0 服务跑一次 6 用例验证。"""
    model = MODELS['q8_0']
    expected_id = model.stem
    log_file = Path('/tmp') / f'gguf_q8_{os.getpid()}.log'
    proc = subprocess.Popen(
        [
            sys.executable,
            str(REPO_ROOT / 'scripts' / 'serve_gguf.py'),
            '--model',
            str(model),
            '--port',
            str(port),
            '--log-file',
            str(log_file),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    import urllib.request

    ready = False
    deadline = time.time() + 180
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        try:
            req = urllib.request.Request(
                f'http://127.0.0.1:{port}/health',
                headers={'Authorization': 'Bearer sk-local-test-key-only'},
            )
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                if resp.status == 200 and json.loads(resp.read().decode()).get('status') == 'ok':
                    ready = True
                    break
        except Exception:
            time.sleep(1)
    if not ready:
        proc.kill()
        out = (proc.stdout.read() if proc.stdout else '')[-800:]
        return {'point': 'N3', 'ok': False, 'detail': f'服务未就绪: {out}'}

    t0 = time.perf_counter()
    test = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / 'scripts' / 'test_client.py'),
            '--port',
            str(port),
            '--model-name',
            expected_id,
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    elapsed = time.perf_counter() - t0
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
    return {
        'point': 'N3',
        'ok': test.returncode == 0,
        'returncode': test.returncode,
        'elapsed_s': round(elapsed, 2),
        'detail': (test.stdout or '').strip().splitlines()[-3:],
    }


def fmt_row(res: dict) -> str:
    if 'error' in res:
        return (
            f'| {res.get("point", "?")} | — | -c {res.get("n_ctx", "?")} | — | — | — | — | ❌ {res["error"]}: '
            f'{str(res.get("detail", ""))[:90]} |'
        )
    return (
        f'| {res["point"]} | {res.get("quant")} | -c {res.get("n_ctx")} | {res.get("ngl") if res.get("ngl") is not None else "auto"} '
        f'| {res.get("ttft_s")} | {res.get("tok_s")} | {res.get("vram_peak_mib")} | {res.get("rss_peak_mib")} | {res.get("offload")} |'
    )


def write_report(report_path: Path, data: dict) -> None:
    lines = [
        '# 量化帕累托前沿与崩点实测报告',
        '',
        f'> 生成时间：{time.strftime("%Y-%m-%d %H:%M:%S")}；驱动：`scripts/benchmark_quant.py`',
        f'> 环境：Linux WSL2 / GTX 1660 6144MiB / 共享桌面基线约 {data.get("baseline_vram")} MiB 显存',
        f'> 口径：同测试集 3 题 × max_tokens={MAX_TOKENS}、贪心解码（temperature=0）、基准上下文 -c {BASE_CTX}；'
        'VRAM 为全卡 used 采样峰值（含桌面基线），RSS 为测量进程峰值。',
        '',
        '## 1. 四点横向对照（P1–P4）',
        '',
        '| 点 | 引擎 / 量化 | 上下文 | n_gpu_layers | TTFT (s) | tok/s | VRAM 峰值 (MiB) | RSS 峰值 (MiB) | offload |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- |',
    ]
    for key in ('p1', 'p2', 'p3', 'p4'):
        lines.append(fmt_row(data.get(key) or {'point': key.upper(), 'error': 'not run'}))

    lines += [
        '',
        '## 2. 长上下文专项（-c 32768）',
        '',
        '| 点 | 引擎 / 量化 | 上下文 | n_gpu_layers | TTFT (s) | tok/s | VRAM 峰值 (MiB) | RSS 峰值 (MiB) | offload |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- |',
        fmt_row(data.get('long_q4') or {'point': 'P4@32K', 'error': 'not run'}),
        fmt_row(data.get('long_q8') or {'point': 'P3@32K', 'error': 'not run'}),
        '',
        '## 3. P2 的 n_gpu_layers 试探记录',
        '',
    ]
    sweep = data.get('sweep') or {}
    lines.append(f'最大不 OOM 的 n_gpu_layers = **{sweep.get("chosen")}**')
    lines.append('')
    lines.append('| ngl | 结果 | VRAM (MiB) |')
    lines.append('| --- | --- | --- |')
    for a in sweep.get('attempts', []):
        lines.append(f'| {a["ngl"]} | {"OK" if a["ok"] else a.get("error")} | {a.get("vram")} |')

    lines += [
        '',
        '## 4. Q8_0 服务可用性（N3：test_client 直连 6 用例）',
        '',
        f'`{json.dumps(data.get("n3"), ensure_ascii=False)[:400]}`',
        '',
        '## 5. 崩点探针（Q3_K_M）',
        '',
    ]
    probe = data.get('probe') or {}
    if 'error' in probe:
        lines.append(f'未能取得数据：{probe}')
    else:
        lines += [
            f'- 判据（测前写入）：{probe.get("criterion")}',
            f'- 结构化抽取成功：**{probe.get("json_ok")}/{probe.get("json_total")}** = {probe.get("json_rate")}',
            f'- 乱码/退化条目：**{probe.get("degenerate")}/{probe.get("items_total")}**',
            f'- 结论：**{"判定崩溃（低于崩点）" if probe.get("crashed") else "未达崩溃判据"}**',
            f'- VRAM 峰值：{probe.get("vram_peak_mib")} MiB；RSS 峰值：{probe.get("rss_peak_mib")} MiB',
            '',
            '| # | 类型 | 结构化通过 | 退化 | 输出节选 |',
            '| --- | --- | --- | --- | --- |',
        ]
        for it in probe.get('items', []):
            text = it['text'].replace('|', '\\|').replace('\n', ' ')[:80]
            lines.append(
                f'| {it["idx"]} | {it["kind"]} | {"✓" if it["ok"] else "✗"} | '
                f'{"⚠" if it["degenerate"] else "—"} | `{text}` |'
            )
        json_ok = probe.get('json_ok', 0)
        degen = probe.get('degenerate', 0)
        lines += [
            '',
            '> 注：本探针中 `结构化通过` 仅对 JSON 类计分（算术类不计分，仅统计退化与可读性）。'
            f'算术类共 10 题，退化 {degen} 条已计入统一退化计数（阈值 3/20）。JSON 成功 {json_ok}/10。',
        ]

    lines += [
        '',
        '## 6. 结论与诚实声明',
        '',
        '- 数据全部为实测，未剔除失败点；OOM / 异常退出一律记录原因并保留在表中。',
        '- 吞吐数值受同机桌面负载、page cache 命中与 CUDA 上下文初始化影响，跨机不可直接比较。',
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'报告已写入 {report_path}', flush=True)


def orchestrate(points: list[str], report: Path) -> int:
    baseline_vram = gpu_used_mib()
    data: dict = {'baseline_vram': baseline_vram}

    if 'p1' in points:
        print('[P1] PyTorch + Transformers FP16 ...', flush=True)
        data['p1'] = run_child(['--run-point', 'p1'], timeout=1800)

    if 'p2' in points:
        print('[P2] llama.cpp f16 n_gpu_layers 试探 ...', flush=True)
        sweep = sweep_ngl_f16()
        data['sweep'] = sweep
        if sweep.get('chosen') is not None:
            data['p2'] = run_child(
                [
                    '--run-point',
                    'llamacpp',
                    '--model',
                    str(MODELS['f16']),
                    '--ngl',
                    str(sweep['chosen']),
                    '--n-ctx',
                    str(BASE_CTX),
                    '--tag',
                    'P2',
                ],
                timeout=1800,
            )
        else:
            data['p2'] = {'point': 'P2', 'error': 'OOM', 'detail': '全部 ngl 尝试均 OOM'}

    if 'p3' in points:
        print('[P3] llama.cpp Q8_0 ...', flush=True)
        data['p3'] = run_child(
            ['--run-point', 'llamacpp', '--model', str(MODELS['q8_0']), '--ngl', '99', '--n-ctx', str(BASE_CTX), '--tag', 'P3'],
            timeout=1800,
        )

    if 'p4' in points:
        print('[P4] llama.cpp Q4_K_M ...', flush=True)
        data['p4'] = run_child(
            ['--run-point', 'llamacpp', '--model', str(MODELS['q4_k_m']), '--ngl', '99', '--n-ctx', str(BASE_CTX), '--tag', 'P4'],
            timeout=1800,
        )

    if 'long' in points:
        print(f'[long] Q4_K_M @ {LONG_CTX} ...', flush=True)
        res = run_child(
            [
                '--run-point',
                'llamacpp',
                '--model',
                str(MODELS['q4_k_m']),
                '--ngl',
                '99',
                '--n-ctx',
                str(LONG_CTX),
                '--tag',
                'P4@32K',
            ],
            timeout=3600,
        )
        if 'error' in res:
            res.setdefault('point', 'P4@32K')
            res.setdefault('n_ctx', LONG_CTX)
        data['long_q4'] = res
        print(f'[long] Q8_0 @ {LONG_CTX} ...', flush=True)
        res = run_child(
            [
                '--run-point',
                'llamacpp',
                '--model',
                str(MODELS['q8_0']),
                '--ngl',
                '99',
                '--n-ctx',
                str(LONG_CTX),
                '--tag',
                'P3@32K',
            ],
            timeout=3600,
        )
        if 'error' in res:
            res.setdefault('point', 'P3@32K')
            res.setdefault('n_ctx', LONG_CTX)
        data['long_q8'] = res

    if 'n3' in points:
        print('[N3] Q8_0 服务可用性（test_client 直连）...', flush=True)
        data['n3'] = service_check_q8_0()

    if 'probe' in points:
        print('[probe] Q3_K_M 崩点探针 ...', flush=True)
        probe = run_child(
            ['--run-point', 'probe', '--model', str(MODELS['q3_k_m']), '--ngl', '99', '--n-ctx', str(BASE_CTX)],
            timeout=1800,
        )
        data['probe'] = probe

    write_report(report, data)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description='3B 多档量化帕累托评测与崩点探针')
    parser.add_argument('--run-point', choices=['p1', 'llamacpp', 'probe'], help='内部模式：子进程测点')
    parser.add_argument('--model', help='GGUF 模型路径 (--run-point llamacpp/probe)')
    parser.add_argument('--ngl', type=int, default=99, help='n_gpu_layers')
    parser.add_argument('--n-ctx', type=int, default=BASE_CTX, help='上下文长度')
    parser.add_argument('--tag', default='point', help='测点标签 (P2/P3/P4/...)')
    parser.add_argument(
        '--points',
        nargs='+',
        default=['p1', 'p2', 'p3', 'p4', 'long', 'n3', 'probe'],
        choices=['p1', 'p2', 'p3', 'p4', 'long', 'n3', 'probe'],
        help='要跑的测点集合',
    )
    parser.add_argument('--report', default=str(DEFAULT_REPORT), help='报告输出路径')
    args = parser.parse_args(argv)

    if args.run_point:
        try:
            if args.run_point == 'p1':
                emit(run_torch_point())
            elif args.run_point == 'llamacpp':
                emit(run_llamacpp_point(Path(args.model), args.ngl, args.n_ctx, args.tag))
            else:
                emit(run_crash_probe(Path(args.model), args.ngl, args.n_ctx))
        except Exception as exc:
            traceback.print_exc()
            emit({'point': args.tag, 'error': 'exception', 'detail': f'{type(exc).__name__}: {exc}'})
            return 1
        return 0

    missing = [str(p) for p in MODELS.values() if not p.is_file()]
    if missing:
        print(f'[benchmark] 缺少权重文件，无法评测：{missing}', file=sys.stderr)
        return 1

    return orchestrate(args.points, Path(args.report))


if __name__ == '__main__':
    sys.exit(main())