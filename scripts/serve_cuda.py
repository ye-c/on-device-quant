#!/usr/bin/env python3
"""OpenAI 兼容 Linux CUDA 推理服务（PyTorch + Transformers + FastAPI）。

与 ``scripts/serve.py``（Mac M3 / MLX 专属）双轨并存：本脚本面向 Linux 桌面 CUDA
环境（GTX 1660 / TU116 SM 7.5 / CUDA 12.6），不修改也不替代原有 MLX 路径。

关键实现约定：
  - 默认挂载 ``models/Qwen2.5-3B``（基座模型），--model 可覆盖。
  - 显式 ``torch.float16`` + ``attn_implementation="sdpa"``：Turing 架构无原生
    bfloat16 算子，且 pre-Ampere 上 Qwen2 的 fp16 注意力需 fp32 累加，否则乱码。
    严禁调用 ``torch.cuda.is_bf16_compatible()`` 动态探测（Turing 下存在误报）。
  - ``max_memory={0: "4.6GiB", "cpu": "5GiB"}`` + ``device_map="auto"``
    + ``low_cpu_mem_usage=True``：权重 6.17GB 超出 6GB 显存，溢出层 offload 到
    系统内存，受本机 11GB RAM 约束不得裸 auto。
  - 进程内 Bearer 鉴权（无外部反代旁路），日志绝不回显密钥明文。
  - 结构化访问日志字面量：``Auth FAILED`` / ``-> 401`` / ``-> 200`` / ``ms)``。
  - 单模型串行生成：``model.generate`` 在 worker 线程内持锁执行，不占用事件循环，
    故 36s 级推理期间 ``/health`` 与 ``/v1/models`` 仍可响应；并发请求排队而非并行。

用法::

    uv run python scripts/serve_cuda.py --port 18080 --log-file logs/serve_cuda.log

退出码：0 = 正常停止；1 = 启动失败/模型目录不存在/端口被占。
"""

import argparse
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = str(REPO_ROOT / 'models' / 'Qwen2.5-3B')
DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 8080
DEFAULT_API_KEY = 'sk-local-test-key-only'
DEFAULT_MAX_TOKENS = 512

# 显存/内存硬约束：GTX 1660 = 6144MiB，系统占 ~880MiB；本机物理内存 11GB。
# 键用整数 0：accelerate >= 1.x 的 get_max_memory 只认整数 GPU 序号，"cuda:0" 会直接抛 ValueError。
MAX_MEMORY = {0: '4.6GiB', 'cpu': '5GiB'}

logger = logging.getLogger('serve_cuda')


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
    """结构化日志：控制台 + 可选持久化文件（自动创建父目录）。"""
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


def use_chat_template(model_path: Path, tokenizer) -> bool:
    """判定是否用 chat template。

    base 检查点（如 Qwen/Qwen2.5-3B）的 tokenizer_config.json 虽自带 im_start 模板，
    但权重未经该格式训练：实测同一提示词走模板输出乱码（`1. 🕑…`），改 role 前缀拼接后正常。
    故仅对 instruct 路径启用模板，其余退化为 role 前缀拼接（N3），不抛异常。
    """
    has_template = bool(getattr(tokenizer, 'chat_template', None))
    if has_template and 'instruct' in str(model_path).lower():
        logger.info('chat_template: enabled (instruct checkpoint)')
        return True
    reason = 'template missing' if not has_template else 'base checkpoint untrained on chat format'
    logger.warning('chat_template: fallback (role-prefix concat, %s)', reason)
    return False


def build_prompt(messages, tokenizer, chat_template: bool) -> str:
    """按启动时判定的模式拼提示词；退化路径为 role 前缀拼接（N3，严禁抛异常）。"""
    if chat_template:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    parts = []
    for msg in messages:
        role = msg.get('role', 'user')
        content = msg.get('content', '')
        parts.append(f'{role}: {content}')
    return '\n'.join(parts) + '\nassistant:'


def load_model(model_path: Path):
    """按 TU116 约束加载模型：显式 fp16 + sdpa + 受限 device_map auto。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(
        'loading model %s (dtype=torch.float16, attn=sdpa, max_memory=%s)',
        model_path,
        MAX_MEMORY,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.float16,
        attn_implementation='sdpa',
        device_map='auto',
        max_memory=MAX_MEMORY,
        low_cpu_mem_usage=True,
    )
    model.eval()

    device_map = getattr(model, 'hf_device_map', None) or {}
    if device_map:
        on_disk = sorted({str(dev) for dev in device_map.values()})
        logger.info('device_map placement: %s', ','.join(on_disk))
    return model, tokenizer


def create_app(model, tokenizer, api_key: str, chat_template: bool = False, model_id: str = 'model'):
    from fastapi import FastAPI, Request
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import JSONResponse, StreamingResponse

    app = FastAPI(title='on-device-quant CUDA serving')
    # 单模型服务：生成必须串行（跨线程并发调 model.generate 不安全，且会抢 GPU 显存）。
    # 生成在 worker 线程内持锁执行，故最长 36s 推理期间事件循环仍能响应 /health、/v1/models。
    gen_lock = threading.Lock()

    @app.middleware('http')
    async def access_log_middleware(request: Request, call_next):
        start_time = time.perf_counter()
        client_ip = request.client.host if request.client else 'unknown'
        auth = request.headers.get('authorization', '')
        token = auth[7:] if auth.startswith('Bearer ') else ''

        if not auth.startswith('Bearer ') or token != api_key:
            # INV1: 严禁回显 Authorization 明文
            logger.warning(
                'Auth FAILED from %s: 401 Unauthorized for %s %s (key mismatch or missing)',
                client_ip,
                request.method,
                request.url.path,
            )
            response = JSONResponse(
                {
                    'error': {
                        'message': 'Unauthorized: Invalid or missing API key',
                        'type': 'invalid_request_error',
                        'code': 401,
                    }
                },
                status_code=401,
            )
        else:
            response = await call_next(request)

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        logger.info(
            '%s %s %s -> %s (%.2fms)',
            client_ip,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @app.get('/health')
    async def health():
        return {'status': 'ok'}

    @app.get('/v1/models')
    async def list_models():
        # N1: id 含模型目录名特征（test_client 用例 3 断言）
        return {
            'object': 'list',
            'data': [
                {
                    'id': model_id,
                    'object': 'model',
                    'created': int(time.time()),
                    'owned_by': 'local',
                }
            ],
        }

    def _gen_kwargs(body: dict, input_ids):
        max_tokens = body.get('max_tokens') or DEFAULT_MAX_TOKENS
        temperature = body.get('temperature', 0.0)
        kwargs = {
            'input_ids': input_ids,
            'max_new_tokens': int(max_tokens),
            'pad_token_id': tokenizer.eos_token_id,
        }
        if temperature and float(temperature) > 0:
            kwargs.update(
                do_sample=True,
                temperature=float(temperature),
                top_p=float(body.get('top_p', 1.0) or 1.0),
            )
        else:
            kwargs['do_sample'] = False
        return kwargs

    @app.post('/v1/chat/completions')
    async def chat_completions(request: Request):
        from transformers import TextIteratorStreamer

        body = await request.json()
        messages = body.get('messages') or []
        # N2: 单模型挂载，忽略请求体 model 字段，不做名称校验
        prompt = build_prompt(messages, tokenizer, chat_template)
        input_ids = tokenizer(prompt, return_tensors='pt').input_ids
        kwargs = _gen_kwargs(body, input_ids)

        if not body.get('stream'):
            def _generate_serialized():
                import torch
                with gen_lock, torch.inference_mode():
                    return model.generate(**kwargs)

            output = await run_in_threadpool(_generate_serialized)
            text = tokenizer.decode(output[0][input_ids.shape[1] :], skip_special_tokens=True)
            completion_tokens = int(output.shape[1] - input_ids.shape[1])
            hit_limit = output[0][-1].item() != tokenizer.eos_token_id
            return {
                'id': f'chatcmpl-{int(time.time() * 1000)}',
                'object': 'chat.completion',
                'created': int(time.time()),
                'model': model_id,
                'choices': [
                    {
                        'index': 0,
                        'message': {'role': 'assistant', 'content': text},
                        'finish_reason': 'length' if hit_limit else 'stop',
                    }
                ],
                'usage': {
                    'prompt_tokens': int(input_ids.shape[1]),
                    'completion_tokens': completion_tokens,
                    'total_tokens': int(output.shape[1]),
                },
            }

        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        # generate 的返回值（含 output ids）由线程写回，供终端 chunk 判定 finish_reason
        gen_result = {}

        def _run_stream():
            import torch
            with gen_lock, torch.inference_mode():
                gen_result['ids'] = model.generate(**{**kwargs, 'streamer': streamer})

        thread = threading.Thread(target=_run_stream, daemon=True)
        thread.start()
        created = int(time.time())
        chunk_id = f'chatcmpl-{int(time.time() * 1000)}'

        def event_stream():
            for piece in streamer:
                payload = {
                    'id': chunk_id,
                    'object': 'chat.completion.chunk',
                    'created': created,
                    'model': model_id,
                    'choices': [{'index': 0, 'delta': {'content': piece}, 'finish_reason': None}],
                }
                yield f'data: {json.dumps(payload, ensure_ascii=False)}\n\n'

            # OpenAI 流式契约：末尾必须有一个携带 finish_reason 的 chunk，
            # 只发 [DONE] 会让客户端报 'Stream ended without finish_reason'
            thread.join(timeout=5)
            ids = gen_result.get('ids')
            if ids is not None and ids.shape[1] > input_ids.shape[1]:
                hit_limit = ids[0][-1].item() != tokenizer.eos_token_id
            else:
                hit_limit = True
            final = {
                'id': chunk_id,
                'object': 'chat.completion.chunk',
                'created': created,
                'model': model_id,
                'choices': [
                    {'index': 0, 'delta': {}, 'finish_reason': 'length' if hit_limit else 'stop'}
                ],
            }
            yield f'data: {json.dumps(final, ensure_ascii=False)}\n\n'
            yield 'data: [DONE]\n\n'

        return StreamingResponse(event_stream(), media_type='text/event-stream')

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description='OpenAI 兼容 Linux CUDA 推理服务（Bearer Key 进程内鉴权）')
    parser.add_argument('--model', default=DEFAULT_MODEL, help='模型目录 (默认 models/Qwen2.5-3B)')
    parser.add_argument('--host', default=DEFAULT_HOST, help='监听地址 (默认 127.0.0.1 环回)')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help='监听端口 (默认 8080)')
    parser.add_argument('--api-key', help='鉴权密钥 (覆盖 $LOCAL_API_KEY)')
    parser.add_argument('--log-file', help='日志文件输出路径 (自动创建父目录)')
    args = parser.parse_args(argv)

    model_path = Path(args.model)
    if not model_path.is_dir():
        print(f'[serve_cuda] ERROR: 模型目录不存在: {model_path}', file=sys.stderr)
        return 1

    setup_logging(args.log_file)
    api_key = resolve_api_key(args.api_key)

    import uvicorn

    model, tokenizer = load_model(model_path)
    chat_template = use_chat_template(model_path, tokenizer)
    app = create_app(model, tokenizer, api_key, chat_template, model_path.name)

    print('=' * 68)
    print('OpenAI-Compatible CUDA FP16 Serving (PyTorch + Transformers)')
    print('=' * 68)
    print(f'Model       : {model_path.name} ({model_path.resolve()})')
    print(f'Base URL    : http://{args.host}:{args.port}/v1')
    print(f'Health      : http://{args.host}:{args.port}/health')
    print(f'API Key     : {mask_key(api_key)} (Bearer auth enforced)')
    if args.log_file:
        print(f'Log File    : {Path(args.log_file).resolve()}')
    print(f'Precision   : float16 / attn=sdpa / max_memory={MAX_MEMORY}')
    print('=' * 68)

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level='warning', access_log=False)
    except OSError as exc:
        print(f'[serve_cuda] ERROR: 启动失败 (端口 {args.port} 可能被占用): {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        os._exit(0)