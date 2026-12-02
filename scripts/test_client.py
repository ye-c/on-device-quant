#!/usr/bin/env python3
"""OpenAI 兼容端侧模型服务端到端测试客户端（基于标准库 urllib，零新依赖）。

测试用例矩阵（6 项完整闭环 + 日志审计断言）：
  1. [401 无 key]   未带 Authorization 请求 /v1/models，断言返回 401
  2. [401 错 key]   携带错误 Bearer key 请求 /v1/models，断言返回 401
  3. [GET models]   携带正确 key 请求 /v1/models，断言 200 且 id 包含 --model-name 特征
  4. [GET health]   携带正确 key 请求 /health，断言 200 OK
  5. [POST chat]    非流式对话请求，断言 200 且返回含数字、无 5 次连续同字符重复的健全文本
  6. [POST stream]  流式 SSE 对话请求，断言 text/event-stream、>=2 个 data: 分片与 [DONE] 收尾
  7. [日志审计断言] --self-test 自动校验 --log-file 文件落地、含 401/200 及耗时，绝无密钥泄漏

用法::

    uv run python scripts/test_client.py --self-test  # 自动拉起服务自测（默认端口 18080）
    uv run python scripts/test_client.py --port 8080  # 针对已有正在运行的服务测试（默认端口 8080）
    uv run python scripts/test_client.py --self-test --serve-script scripts/serve_cuda.py \
        --model-name Qwen2.5-3B --port 18080 --ready-timeout 300  # CUDA 3B 服务门禁

端口口径：不传 `--port` 时，`--self-test` 用 18080（避开 serve 默认 8080 监听口），
直连模式用 8080。

退出码：0 = 6 项测试及日志断言全部通过；1 = 任意测试失败或超时。
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 8080
DEFAULT_SELF_TEST_PORT = 18080
DEFAULT_KEY = 'sk-local-test-key-only'
WRONG_TEST_KEY = 'sk-invalid-wrong-key-401'
READY_TIMEOUT_S = 30
DEFAULT_MODEL_NAME = 'Qwen2.5-1.5B-INT8'
DEFAULT_SERVE_SCRIPT = 'scripts/serve.py'
# 退化乱码判据：同一字符连续重复 >= 5 次
DEGENERATE_REPEAT_RE = re.compile(r'(.)\1{4,}', re.DOTALL)


def log(msg):
    print(f'[test_client] {msg}', flush=True)


def fail(msg):
    print(f'[test_client] FAIL: {msg}', file=sys.stderr, flush=True)
    return False


def run_tests(base_url: str, api_key: str, model_name: str = DEFAULT_MODEL_NAME) -> bool:
    """对指定服务执行 6 项标准测试用例；全部通过返回 True。"""
    headers_auth = {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json',
    }
    headers_wrong = {
        'Authorization': f'Bearer {WRONG_TEST_KEY}',
        'Content-Type': 'application/json',
    }

    log(f'开始执行 6 项测试用例 -> {base_url} (Key: {api_key[:3]}...{api_key[-4:]})')

    # ------------------------------------------------------------- 1. 无 key
    try:
        req = urllib.request.Request(f'{base_url}/models')
        urllib.request.urlopen(req, timeout=5)
        return fail('用例 1 失败：无 key 请求 /v1/models 未被 401 拦截')
    except urllib.error.HTTPError as exc:
        if exc.code != 401:
            return fail(f'用例 1 失败：无 key 请求期望 401，实际返回 {exc.code}')
        log('用例 1 通过: 无 key 请求被 401 Unauthorized 拦截')

    # ------------------------------------------------------------- 2. 错 key
    try:
        req = urllib.request.Request(f'{base_url}/models', headers=headers_wrong)
        urllib.request.urlopen(req, timeout=5)
        return fail('用例 2 失败：错 key 请求 /v1/models 未被 401 拦截')
    except urllib.error.HTTPError as exc:
        if exc.code != 401:
            return fail(f'用例 2 失败：错 key 请求期望 401，实际返回 {exc.code}')
        log('用例 2 通过: 错 key 请求被 401 Unauthorized 拦截')

    # ------------------------------------------------------------- 3. GET /v1/models 200
    try:
        req = urllib.request.Request(f'{base_url}/models', headers=headers_auth)
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status != 200:
                return fail(f'用例 3 失败：/v1/models 状态码 {resp.status} != 200')
            body = json.loads(resp.read().decode('utf-8'))
            model_ids = [m.get('id', '') for m in body.get('data', [])]
            if not any(model_name in mid for mid in model_ids):
                return fail(f'用例 3 失败：models 列表中未包含模型特征 {model_name}，实际: {model_ids}')
        log(f'用例 3 通过: GET /v1/models 200 OK，包含模型特征 {model_name} ({model_ids[0]})')
    except Exception as exc:
        return fail(f'用例 3 异常: {exc}')

    # ------------------------------------------------------------- 4. GET /health 200
    health_url = base_url.rsplit('/v1', 1)[0] + '/health'
    try:
        req = urllib.request.Request(health_url, headers=headers_auth)
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status != 200:
                return fail(f'用例 4 失败：/health 状态码 {resp.status} != 200')
            body = json.loads(resp.read().decode('utf-8'))
            if body.get('status') != 'ok':
                return fail(f'用例 4 失败：health 返回状态非 ok: {body}')
        log('用例 4 通过: GET /health 200 OK (status=ok)')
    except Exception as exc:
        return fail(f'用例 4 异常: {exc}')

    # ------------------------------------------------------------- 5. 非流式 Chat 200
    chat_url = f'{base_url}/chat/completions'
    payload_sync = {
        'model': model_name,
        'messages': [{'role': 'user', 'content': 'Count from 1 to 3.'}],
        'max_tokens': 16,
        'temperature': 0.0,
        'stream': False,
    }
    try:
        req = urllib.request.Request(
            chat_url,
            headers=headers_auth,
            data=json.dumps(payload_sync).encode('utf-8'),
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status != 200:
                return fail(f'用例 5 失败：非流式 chat 状态码 {resp.status} != 200')
            body = json.loads(resp.read().decode('utf-8'))
            choices = body.get('choices', [])
            if not choices or 'message' not in choices[0]:
                return fail(f'用例 5 失败：非流式响应格式异常: {body}')
            content = choices[0]['message'].get('content', '')
            if not content.strip():
                return fail('用例 5 失败：非流式回复文本为空')
            # 健全性断言（AC4）：计数请求须含数字，且不得出现退化乱码（同字符连续重复 >= 5）
            if not any(ch.isdigit() for ch in content):
                return fail(f'用例 5 失败：非流式回复不含任何数字字符（疑似退化）: {repr(content[:120])}')
            degenerate = DEGENERATE_REPEAT_RE.search(content)
            if degenerate:
                return fail(
                    f'用例 5 失败：非流式回复出现退化乱码（同字符连续重复 >= 5）: {repr(degenerate.group())}'
                )
        log(f'用例 5 通过: POST /v1/chat/completions 非流式 200 OK，回复: {repr(content[:40])}')
    except Exception as exc:
        return fail(f'用例 5 异常: {exc}')

    # ------------------------------------------------------------- 6. 流式 Chat 200 (SSE)
    payload_stream = {
        'model': model_name,
        'messages': [{'role': 'user', 'content': 'Say hello.'}],
        'max_tokens': 16,
        'temperature': 0.0,
        'stream': True,
    }
    try:
        req = urllib.request.Request(
            chat_url,
            headers=headers_auth,
            data=json.dumps(payload_stream).encode('utf-8'),
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status != 200:
                return fail(f'用例 6 失败：流式 chat 状态码 {resp.status} != 200')
            content_type = resp.headers.get('Content-Type', '')
            if 'text/event-stream' not in content_type:
                return fail(f'用例 6 失败：响应头 Content-Type 缺少 text/event-stream: {content_type}')

            data_chunks = []
            has_done = False
            for raw_line in resp:
                line = raw_line.decode('utf-8').strip()
                if line.startswith('data:'):
                    data_chunks.append(line)
                    if '[DONE]' in line:
                        has_done = True

            if len(data_chunks) < 2:
                return fail(f'用例 6 失败：接收到的 data 分片数量少于 2 (实收 {len(data_chunks)})')
            if not has_done:
                return fail('用例 6 失败：流式响应未正常以 data: [DONE] 收尾')

        log(f'用例 6 通过: POST /v1/chat/completions 流式 SSE 200 OK ({len(data_chunks)} chunks, 含 [DONE])')
    except Exception as exc:
        return fail(f'用例 6 异常: {exc}')

    log('全部 6 项测试用例顺利通过！')
    return True


def verify_log_file(log_file: Path, api_key: str) -> bool:
    """断言服务持久化日志：包含 401 与 200 记录、耗时打点，且绝无密钥泄漏。"""
    if not log_file.is_file() or log_file.stat().st_size == 0:
        return fail(f'日志文件未生成或为空: {log_file}')

    content = log_file.read_text(encoding='utf-8')
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    log(f'开始审计日志记录 (共 {len(lines)} 行) -> {log_file}')

    # 1. 状态码与耗时断言
    has_401 = any('-> 401' in l or ' 401 ' in l for l in lines)
    has_200 = any('-> 200' in l or ' 200 ' in l for l in lines)
    has_timing = any('ms)' in l for l in lines)
    has_warning = any('Auth FAILED' in l for l in lines)

    if not has_401:
        return fail('日志中未找到 401 状态码记录')
    if not has_200:
        return fail('日志中未找到 200 状态码记录')
    if not has_timing:
        return fail('日志中未找到请求耗时 (ms) 打点')
    if not has_warning:
        return fail('日志中未找到 401 鉴权告警行 (Auth FAILED)')

    # 2. 安全性断言：严禁暴露密钥明文 (F2)
    if api_key in content:
        return fail(f'日志文件中泄漏了正确 API Key 明文 ({api_key})！')
    if WRONG_TEST_KEY in content:
        return fail(f'日志文件中泄漏了非法测试 Key 明文 ({WRONG_TEST_KEY})！')

    log('日志审计断言通过: 成功产生记录、含 401/200 及耗时 (ms)，且绝无凭证泄漏')
    return True


def self_test(
    port: int = DEFAULT_SELF_TEST_PORT,
    api_key: str = DEFAULT_KEY,
    model_name: str = DEFAULT_MODEL_NAME,
    serve_script_arg: str = DEFAULT_SERVE_SCRIPT,
    ready_timeout: int = READY_TIMEOUT_S,
) -> int:
    """自动化门禁自测：拉起独立服务子进程（挂载临时日志文件）、探测就绪、跑 6 用例、回收并断言日志。"""
    serve_script = Path(serve_script_arg)
    if not serve_script.is_absolute():
        serve_script = REPO_ROOT / serve_script
    python_bin = sys.executable

    log_file = Path(tempfile.gettempdir()) / f'test_serve_{os.getpid()}_{int(time.time())}.log'
    if log_file.exists():
        log_file.unlink()

    log(f'启动自测试服务端子进程: port={port}, key={api_key[:3]}...{api_key[-4:]}, log_file={log_file}')
    cmd = [
        python_bin,
        str(serve_script),
        '--port',
        str(port),
        '--api-key',
        api_key,
        '--log-file',
        str(log_file),
    ]
    env = os.environ.copy()
    proc = None
    tests_ok = False
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
        )

        health_url = f'http://{DEFAULT_HOST}:{port}/health'
        headers = {'Authorization': f'Bearer {api_key}'}
        ready = False
        start_time = time.time()
        log(f'轮询探测健康探针: {health_url} (至多等待 {ready_timeout}s 权重加载)...')

        while time.time() - start_time < ready_timeout:
            if proc.poll() is not None:
                _, err = proc.communicate()
                print(f'[test_client] 服务端子进程过早退出 (exit {proc.returncode}):\n{err}', file=sys.stderr)
                return 1
            try:
                req = urllib.request.Request(health_url, headers=headers)
                with urllib.request.urlopen(req, timeout=1.0) as resp:
                    if resp.status == 200:
                        body = json.loads(resp.read().decode('utf-8'))
                        if body.get('status') == 'ok':
                            ready = True
                            break
            except Exception:
                pass
            time.sleep(0.5)

        if not ready:
            print(f'[test_client] 服务端在 {ready_timeout}s 内未就绪', file=sys.stderr)
            return 1

        elapsed = time.time() - start_time
        log(f'服务端已就绪 (耗时 {elapsed:.1f}s)')

        base_url = f'http://{DEFAULT_HOST}:{port}/v1'
        tests_ok = run_tests(base_url, api_key, model_name)
    finally:
        if proc is not None and proc.poll() is None:
            log('回收服务端子进程 (terminate)...')
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                log('子进程超时未退出，强制 kill...')
                proc.kill()
                proc.wait()
            log('服务端子进程已安全回收，释放端口')

    if not tests_ok:
        if log_file.exists():
            log_file.unlink()
        return 1

    # 在服务停止后验证日志文件并清理
    try:
        log_ok = verify_log_file(log_file, api_key)
        return 0 if log_ok else 1
    finally:
        if log_file.exists():
            log_file.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description='OpenAI 兼容端侧模型服务端到端测试客户端')
    parser.add_argument('--host', default=DEFAULT_HOST, help='服务监听地址')
    parser.add_argument(
        '--port',
        type=int,
        default=None,
        help='服务端口 (--self-test 缺省 18080，直连缺省 8080)',
    )
    parser.add_argument('--api-key', default=DEFAULT_KEY, help='鉴权密钥')
    parser.add_argument('--self-test', action='store_true', help='自动化启动 18080 端口服务并完整自测')
    parser.add_argument('--model-name', default=DEFAULT_MODEL_NAME, help='被测服务挂载的模型标识特征')
    parser.add_argument('--serve-script', default=DEFAULT_SERVE_SCRIPT, help='--self-test 拉起的服务端脚本')
    parser.add_argument(
        '--ready-timeout',
        type=int,
        default=READY_TIMEOUT_S,
        help='--self-test 等待服务就绪的秒数 (大模型权重加载需放宽)',
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test(
            port=args.port or DEFAULT_SELF_TEST_PORT,
            api_key=args.api_key,
            model_name=args.model_name,
            serve_script_arg=args.serve_script,
            ready_timeout=args.ready_timeout,
        )

    base_url = f'http://{args.host}:{args.port or DEFAULT_PORT}/v1'
    success = run_tests(base_url, args.api_key, args.model_name)
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())