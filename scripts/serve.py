#!/usr/bin/env python3
"""OpenAI 兼容端侧量化模型 HTTP 服务（搭载 Bearer Token 进程内鉴权与结构化日志）。

基于 mlx_lm.server 原生支持，通过子类化 APIHandler 在进程内部拦截并校验
``Authorization: Bearer <api_key>``，无外部反代旁路漏洞，原生透传 SSE 流式。

默认配置：
  - 基础地址: http://127.0.0.1:8080/v1
  - 挂载模型: models/Qwen2.5-1.5B-INT8（端侧帕累托最优推荐档位）
  - 鉴权密钥: --api-key > $LOCAL_API_KEY > 占位符 sk-local-test-key-only（非敏感虚构）
  - 结构化日志: 支持 --log-file 持久化（如 logs/server.log），记录 IP/方法/路径/状态码/耗时(ms)

用法::

    .venv/bin/python3 scripts/serve.py
    .venv/bin/python3 scripts/serve.py --port 18080 --api-key my-secret-key --log-file logs/server.log

退出码：0 = 正常停止；1 = 启动失败/端口被占/模型不存在。
"""

import argparse
import logging
import os
import signal
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = str(REPO_ROOT / 'models' / 'Qwen2.5-1.5B-INT8')
DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 8080
DEFAULT_API_KEY = 'sk-local-test-key-only'

logger = logging.getLogger('serve')


def mask_key(key: str) -> str:
    """掩码显示密钥，严禁在日志中暴露明文。"""
    if len(key) <= 8:
        return '***'
    return f'{key[:3]}...{key[-4:]}'


def resolve_api_key(cli_key: str | None) -> str:
    if cli_key:
        return cli_key
    env_key = os.environ.get('LOCAL_API_KEY')
    if env_key:
        return env_key
    return DEFAULT_API_KEY


def setup_logging(log_file: str | None = None) -> logging.Logger:
    """配置结构化日志，同时输出至控制台；若指定 --log-file 则同步写入文件。"""
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter(
        '[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_path), encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def main(argv=None):
    parser = argparse.ArgumentParser(description='OpenAI 兼容端侧量化模型服务（Bearer Key 进程内鉴权）')
    parser.add_argument('--model', default=DEFAULT_MODEL, help='量化模型目录')
    parser.add_argument('--host', default=DEFAULT_HOST, help='监听地址 (默认 127.0.0.1 环回)')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help='监听端口 (默认 8080)')
    parser.add_argument('--api-key', help='鉴权密钥 (覆盖 $LOCAL_API_KEY)')
    parser.add_argument('--log-file', help='日志文件输出路径 (如 logs/server.log，自动创建父目录)')
    parser.add_argument('--prompt-cache-size', type=int, default=10, help='KV 提示词缓存大小')
    parser.add_argument('--max-tokens', type=int, default=512, help='单次生成 token 默认上限')
    args = parser.parse_args(argv)

    model_path = Path(args.model)
    if not model_path.is_dir():
        print(f'[serve] ERROR: 模型目录不存在: {model_path}', file=sys.stderr)
        return 1

    setup_logging(args.log_file)
    api_key = resolve_api_key(args.api_key)

    import mlx_lm.server as s

    # 1. 进程内 Bearer Token 鉴权与生命周期耗时打点 Handler
    class AuthenticatedHandler(s.APIHandler):
        expected_key = api_key

        def send_response(self, code, message=None):
            self.status_code = code
            super().send_response(code, message)

        def send_error(self, code, message=None, explain=None):
            self.status_code = code
            super().send_error(code, message, explain)

        def log_message(self, format, *args):
            # 抑制 BaseHTTPRequestHandler 默认写向 stderr 的非结构化访问行
            pass

        def handle_auth(self) -> bool:
            auth = self.headers.get('Authorization', '')
            client_ip = self.client_address[0] if self.client_address else 'unknown'
            if not auth.startswith('Bearer ') or auth[7:] != self.expected_key:
                self.status_code = 401
                # F2: 严禁在日志中回显 Authorization 密钥明文
                logger.warning(
                    'Auth FAILED from %s: 401 Unauthorized for %s %s (key mismatch or missing)',
                    client_ip,
                    self.command,
                    self.path,
                )
                self.send_error(401, 'Unauthorized: Invalid or missing API key')
                return False
            return True

        def do_GET(self):
            # F1: 耗时在外层 try...finally 结算，避免 send_response 被多次调用导致重复或丢失
            self.status_code = 200
            start_time = time.perf_counter()
            client_ip = self.client_address[0] if self.client_address else 'unknown'
            try:
                if self.handle_auth():
                    super().do_GET()
            finally:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                code = getattr(self, 'status_code', 200)
                logger.info(
                    '%s %s %s -> %s (%.2fms)',
                    client_ip,
                    self.command,
                    self.path,
                    code,
                    elapsed_ms,
                )

        def do_POST(self):
            # F1: 耗时在外层 try...finally 结算，流式 SSE 分块不影响整体耗时统计
            self.status_code = 200
            start_time = time.perf_counter()
            client_ip = self.client_address[0] if self.client_address else 'unknown'
            try:
                if self.handle_auth():
                    super().do_POST()
            finally:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                code = getattr(self, 'status_code', 200)
                logger.info(
                    '%s %s %s -> %s (%.2fms)',
                    client_ip,
                    self.command,
                    self.path,
                    code,
                    elapsed_ms,
                )

    # 2. 补齐 mlx_lm.server 内部组件期待的默认参数
    cli_args = argparse.Namespace(
        model=str(model_path.resolve()),
        adapter_path=None,
        draft_model=None,
        num_draft_tokens=3,
        host=args.host,
        port=args.port,
        allowed_origins=['*'],
        trust_remote_code=False,
        log_level='INFO',
        chat_template='',
        use_default_chat_template=False,
        temp=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        max_tokens=args.max_tokens,
        chat_template_args={},
        decode_concurrency=32,
        prompt_concurrency=8,
        prefill_step_size=2048,
        prompt_cache_size=args.prompt_cache_size,
        prompt_cache_bytes=None,
        kv_bits=None,
        kv_group_size=64,
        quantized_kv_start=s.DEFAULT_QUANTIZED_KV_START,
        pipeline=False,
    )

    # 3. 单模型提供器：任何客户端请求的 model 标识均映射到已加载的本地量化模型
    class SingleModelProvider(s.ModelProvider):
        def load(self, model_path, adapter_path=None, draft_model_path=None):
            return super().load('default_model', adapter_path, draft_model_path)

    provider = SingleModelProvider(cli_args)

    # mlx_lm.server.run 在 0.32.2 中接受 handler_class 但内部 _run_http_server 未透传；
    # 包装 _run_http_server 确保 AuthenticatedHandler 正确注入底层 ThreadingHTTPServer。
    orig_run_http_server = s._run_http_server

    def _patched_run_http_server(host, port, response_generator, server_class=s.ThreadingHTTPServer, handler_class=None):
        return orig_run_http_server(
            host,
            port,
            response_generator,
            server_class=server_class,
            handler_class=handler_class or AuthenticatedHandler,
        )

    s._run_http_server = _patched_run_http_server

    print('=' * 68)
    print('OpenAI-Compatible MLX Quantized LLM Serving')
    print('=' * 68)
    print(f'Model       : {model_path.name} ({model_path.resolve()})')
    print(f'Base URL    : http://{args.host}:{args.port}/v1')
    print(f'Health      : http://{args.host}:{args.port}/health')
    print(f'API Key     : {mask_key(api_key)} (Bearer auth enforced)')
    if args.log_file:
        print(f'Log File    : {Path(args.log_file).resolve()}')
    print('Security    : Loopback only. Basic security checks per upstream.')
    print('=' * 68)

    try:
        s.run(args.host, args.port, provider, handler_class=AuthenticatedHandler)
    except OSError as exc:
        if exc.errno == 48:
            print(f'[serve] ERROR: 端口 {args.port} 已被占用，请使用 --port 更改端口', file=sys.stderr)
            return 1
        raise
    return 0


if __name__ == '__main__':
    # 收到终止信号时立即退出进程并释放端口，不被后台未设置 daemon 的生成线程阻塞
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        os._exit(0)