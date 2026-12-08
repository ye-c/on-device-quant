#!/usr/bin/env python3
"""OpenAI 兼容 GGUF 推理服务（llama.cpp CUDA + FastAPI），三轨中的第三轨。

与 ``scripts/serve.py``（Mac M3 / MLX）、``scripts/serve_cuda.py``（Linux / PyTorch FP16）
三轨并存：三轨共享同一 OpenAI 兼容 API 与日志契约，互不修改。

关键实现约定：
  - ``--models-dir`` 扫描目录下全部 ``*.gguf`` 自动注册量化档位；``/v1/models`` 返回全量列表，
    id 取模型文件 stem（如 ``Qwen2.5-3B-Instruct-Q4_K_M``）。显式传 ``--model`` 则退化为单模型模式。
  - 显存只能驻留一个模型实例：请求到达非活跃模型时**互斥切换**（卸载 -> 显存回落校验 -> 加载）。
    切换与生成共享同一把锁，等锁超时（默认 30s，可注入）返回 503，禁止无限挂起。
  - 切换失败先回滚旧模型；回滚亦失败则进入降级态：``/health`` -> 503，推理 -> 500，进程存活。
  - 顶层在 ``import llama_cpp`` 之前用 ``ctypes.CDLL(..., RTLD_GLOBAL)`` 预加载虚拟环境内的
    ``libcublas.so.12`` / ``libcudart.so.12``：cu124 轮子动态链接这两个库，而系统无 ldconfig 条目。
  - Instruct 检查点（stem 含 ``instruct``）走 ChatML（``<|im_start|>`` / ``<|im_end|>``）；
    其余退化为 role 前缀拼接，与 ``serve_cuda.py`` 的 fallback 语义一致。
  - 生成在 worker 线程内持锁执行（``run_in_threadpool``）：``create_completion`` 是同步阻塞调用，
    不能占用事件循环，且单模型实例不允许并发解码。
  - 结构化访问日志字面量：``Auth FAILED`` / ``-> 401`` / ``-> 200`` / ``ms)``；严禁回显密钥明文。

用法::

    uv run python scripts/serve_gguf.py --port 18080 --log-file logs/serve_gguf.log
    uv run python scripts/serve_gguf.py --model models/.../Qwen2.5-3B-Instruct-Q8_0.gguf --n-gpu-layers 99

退出码：0 = 正常停止；1 = 启动失败/模型文件不存在/端口被占。
"""

import argparse
import contextlib
import ctypes
import gc
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = REPO_ROOT / 'models'
# 默认预载档位（spec 修订版）：Q4_K_M 权重文件已损坏（见交审报告），改用健康的 Q8_0。
# 注册表里找不到该档位时退回 registry.default_id()。
DEFAULT_MODEL_ID = 'Qwen2.5-3B-Instruct-Q8_0'
DEFAULT_HOST = '0.0.0.0'
DEFAULT_PORT = 8088
DEFAULT_API_KEY = 'sk-local-test-key-only'
DEFAULT_MAX_TOKENS = 512
DEFAULT_N_CTX = 65536
DEFAULT_N_GPU_LAYERS = 99
DEFAULT_SWAP_TIMEOUT_S = 30.0
# 显存回落基线（MiB）：低于该值视为旧模型已完全释放，可安全载入新模型
VRAM_FALLBACK_LIMIT_MIB = 1536.0
VRAM_POLL_DEADLINE_S = 2.0
VRAM_POLL_INTERVAL_S = 0.1
SECURITY_WARNING = 'WARNING: default test key exposed on non-loopback interface'

# nvidia-smi 在 WSL2 中位于 /usr/lib/wsl/lib，未进 PATH，需显式探测候选路径
NVIDIA_SMI_CANDIDATES = ('nvidia-smi', '/usr/lib/wsl/lib/nvidia-smi')

logger = logging.getLogger('serve_gguf')


class SwapTimeout(RuntimeError):
    """等待互斥锁超时：返回 503，服务本身仍健康。"""


class SwapFailed(RuntimeError):
    """切换失败但已回滚旧模型：本次请求 500，服务未降级。"""


class EngineUnavailable(RuntimeError):
    """引擎不可用（降级态或回滚亦失败）：推理 500，健康检查 503。"""


def preload_cuda_libs() -> None:
    """在 import llama_cpp 前把 venv 内的 cublas/cudart 全局预加载（RTLD_GLOBAL）。"""
    site = Path(__file__).resolve().parent.parent / '.venv' / 'lib' / 'python3.12' / 'site-packages'
    candidates = [
        site / 'nvidia' / 'cublas' / 'lib' / 'libcublas.so.12',
        site / 'nvidia' / 'cuda_runtime' / 'lib' / 'libcudart.so.12',
    ]
    for lib in candidates:
        if lib.is_file():
            ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)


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


def is_loopback(host: str) -> bool:
    return host in ('127.0.0.1', 'localhost', '::1')


def setup_logging(log_file: str | None = None) -> logging.Logger:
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


def is_instruct_model(model_id: str) -> bool:
    """仅 instruct 检查点用 ChatML；base 检查点未经该格式训练，走 role 前缀拼接。"""
    return 'instruct' in model_id.lower()


def extract_text(content) -> str:
    """支持多模态或 block 格式的 content（如 [{'type': 'text', 'text': '...'}]）提取为纯文本。"""
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get('type') == 'text':
                parts.append(item.get('text', ''))
            elif isinstance(item, str):
                parts.append(item)
        return '\n'.join(parts)
    return str(content)


def parse_tool_calls(text: str) -> tuple[list[dict], str]:
    """从模型输出文本中提取 <tool_call> 标签内的工具调用。返回 (tool_calls, stripped_text)。"""
    tool_calls = []
    valid_spans = []
    pattern = re.compile(r'<tool_call>\s*(.*?)\s*</tool_call>', re.DOTALL)
    for m in pattern.finditer(text):
        raw_snippet = m.group(1).strip()
        try:
            data = json.loads(raw_snippet)
            if not isinstance(data, dict):
                continue
            name = data.get('name')
            if not name or not isinstance(name, str):
                continue
            args = data.get('arguments', {})
            if isinstance(args, (dict, list)):
                args_str = json.dumps(args, ensure_ascii=False)
            elif isinstance(args, str):
                args_str = args
            else:
                args_str = json.dumps(args, ensure_ascii=False)
            tool_calls.append(
                {
                    'index': len(tool_calls),
                    'id': f'call_{uuid.uuid4().hex[:8]}',
                    'type': 'function',
                    'function': {'name': name, 'arguments': args_str},
                }
            )
            valid_spans.append((m.start(), m.end()))
        except Exception:
            continue

    if not valid_spans:
        return tool_calls, text

    parts = []
    last_end = 0
    for s_start, s_end in valid_spans:
        parts.append(text[last_end:s_start])
        last_end = s_end
    parts.append(text[last_end:])
    stripped = ''.join(parts).strip()
    return tool_calls, stripped


def build_prompt(
    messages,
    model_id: str,
    tools: list | None = None,
    tool_choice: str | dict | None = None,
) -> str:
    """按模型类型拼提示词：instruct -> ChatML，其余 -> role 前缀拼接（不抛异常）。"""
    if not is_instruct_model(model_id):
        parts = []
        for msg in messages:
            parts.append(f'{msg.get("role", "user")}: {extract_text(msg.get("content"))}')
        return '\n'.join(parts) + '\nassistant:'

    parts = []
    use_tools = bool(tools) and tool_choice != 'none'

    has_initial_system = bool(messages) and messages[0].get('role') == 'system'
    system_content = extract_text(messages[0].get('content')) if has_initial_system else ''

    if use_tools:
        tools_text = '\n'.join(json.dumps(t, ensure_ascii=False) for t in tools)
        base_system = (
            system_content
            if system_content
            else 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'
        )
        full_system = (
            f'{base_system}\n\n'
            f'# Tools\n\n'
            f'You may call one or more functions to assist with the user query.\n\n'
            f'You are provided with function signatures within <tools></tools> XML tags:\n'
            f'<tools>\n{tools_text}\n</tools>\n\n'
            f'For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n'
            f'<tool_call>\n'
            f'{{"name": <function-name>, "arguments": <args-json-object>}}\n'
            f'</tool_call>'
        )
        parts.append(f'<|im_start|>system\n{full_system}<|im_end|>\n')
        remaining_messages = messages[1:] if has_initial_system else messages
    else:
        if has_initial_system:
            parts.append(f'<|im_start|>system\n{system_content}<|im_end|>\n')
            remaining_messages = messages[1:]
        else:
            remaining_messages = messages

    i = 0
    while i < len(remaining_messages):
        msg = remaining_messages[i]
        role = msg.get('role', 'user')

        if role in ('tool', 'function'):
            tool_responses = []
            while i < len(remaining_messages) and remaining_messages[i].get('role') in ('tool', 'function'):
                t_content = extract_text(remaining_messages[i].get('content'))
                tool_responses.append(f'<tool_response>\n{t_content}\n</tool_response>')
                i += 1
            joined = '\n'.join(tool_responses)
            parts.append(f'<|im_start|>user\n{joined}<|im_end|>\n')
            continue

        if role == 'assistant' and msg.get('tool_calls'):
            content = extract_text(msg.get('content'))
            tc_blocks = []
            for call in msg.get('tool_calls') or []:
                func = call.get('function') if isinstance(call, dict) and 'function' in call else call
                name = func.get('name', '') if isinstance(func, dict) else ''
                raw_args = func.get('arguments', {}) if isinstance(func, dict) else {}
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except Exception:
                        parsed_args = raw_args
                else:
                    parsed_args = raw_args
                call_json = json.dumps({'name': name, 'arguments': parsed_args}, ensure_ascii=False)
                tc_blocks.append(f'<tool_call>\n{call_json}\n</tool_call>')
            tc_str = '\n'.join(tc_blocks)
            body = f'{content}\n{tc_str}' if content else tc_str
            parts.append(f'<|im_start|>assistant\n{body}<|im_end|>\n')
            i += 1
            continue

        content = extract_text(msg.get('content'))
        parts.append(f'<|im_start|>{role}\n{content}<|im_end|>\n')
        i += 1

    parts.append('<|im_start|>assistant\n')
    return ''.join(parts)


def stop_sequences(model_id: str) -> list[str]:
    if is_instruct_model(model_id):
        return ['<|im_end|>', '<|endoftext|>']
    return ['<|im_end|>', '<|endoftext|>', '\nuser:', '\nassistant:']


def probe_vram_mib() -> float | None:
    """当前显存占用（MiB）；探测不到 nvidia-smi 时返回 None（跳过回落校验）。"""
    for binary in NVIDIA_SMI_CANDIDATES:
        try:
            completed = subprocess.run(
                [binary, '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True,
                timeout=2,
            )
        except (FileNotFoundError, OSError, subprocess.SubprocessError):
            continue
        if completed.returncode != 0:
            continue
        try:
            return float(completed.stdout.strip().splitlines()[0])
        except (IndexError, ValueError):
            continue
    return None


class ModelRegistry:
    """可用模型注册表：完整 stem + 唯一简写别名（忽略大小写，歧义别名作废）。

    别名 = stem 最后一个 ``-`` 分隔段（如 ``Qwen2.5-3B-Instruct-Q4_K_M`` -> ``Q4_K_M``）。
    """

    def __init__(self, model_paths):
        self.models: dict[str, Path] = {}
        self.aliases: dict[str, str] = {}
        self.ambiguous: set[str] = set()
        for path in model_paths:
            path = Path(path)
            self.models[path.stem] = path
        raw: dict[str, list[str]] = {}
        for stem in self.models:
            alias = stem.rsplit('-', 1)[-1].lower()
            raw.setdefault(alias, []).append(stem)
        for alias, stems in raw.items():
            if len(stems) == 1:
                self.aliases[alias] = stems[0]
            else:
                self.ambiguous.add(alias)
                logger.warning(
                    'alias conflict: %r matches %s -> alias disabled, use full names',
                    alias,
                    ', '.join(sorted(stems)),
                )

    @classmethod
    def from_dir(cls, models_dir) -> 'ModelRegistry':
        paths = sorted(Path(models_dir).rglob('*.gguf'))
        return cls(paths)

    def ids(self) -> list[str]:
        return sorted(self.models)

    def resolve(self, name: str | None) -> str | None:
        """模型名 -> 规范 stem；未知或歧义返回 None（调用方回 404）。"""
        if not name:
            return None
        if name in self.models:
            return name
        lowered = name.lower()
        for stem in self.models:
            if stem.lower() == lowered:
                return stem
        if lowered in self.ambiguous:
            return None
        return self.aliases.get(lowered)

    def path_of(self, model_id: str) -> Path:
        return self.models[model_id]

    def default_id(self) -> str | None:
        """默认档位：优先 DEFAULT_MODEL_ID（Q8_0），未注册则退回字典序首个并告警。

        不再特判 Q4_K_M：该档位权重已确认损坏，不能在 fallback 里被隐性选中。
        """
        if DEFAULT_MODEL_ID in self.models:
            return DEFAULT_MODEL_ID
        ids = self.ids()
        if not ids:
            return None
        logger.warning('%s not registered, falling back to %s', DEFAULT_MODEL_ID, ids[0])
        return ids[0]


class Lease:
    """持锁租约：``llm`` 为本请求可用的实例，``release()`` 归还互斥锁（幂等）。"""

    __slots__ = ('llm', 'model_id', '_manager', '_released')

    def __init__(self, manager, llm, model_id: str):
        self.llm = llm
        self.model_id = model_id
        self._manager = manager
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._manager._lock.release()

    def __del__(self) -> None:
        self.release()

    def __enter__(self) -> 'Lease':
        return self

    def __exit__(self, *exc_info) -> None:
        self.release()


class ModelManager:
    """互斥模型生命周期管理：同一时刻仅一个实例驻留显存。

    ``load_fn(model_id) -> llm`` / ``vram_probe() -> float | None`` 可注入（单测用）。
    """

    def __init__(
        self,
        registry: ModelRegistry,
        load_fn,
        swap_timeout_s: float = DEFAULT_SWAP_TIMEOUT_S,
        vram_probe=probe_vram_mib,
        vram_limit_mib: float = VRAM_FALLBACK_LIMIT_MIB,
        vram_deadline_s: float = VRAM_POLL_DEADLINE_S,
        vram_interval_s: float = VRAM_POLL_INTERVAL_S,
    ):
        self.registry = registry
        self.load_fn = load_fn
        self.swap_timeout_s = swap_timeout_s
        self.vram_probe = vram_probe
        self.vram_limit_mib = vram_limit_mib
        self.vram_deadline_s = vram_deadline_s
        self.vram_interval_s = vram_interval_s
        self.active_model_id: str | None = None
        self.is_degraded = False
        self.load_count = 0
        self._llm = None
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- 生命周期
    def preload(self, model_id: str) -> None:
        """启动预载：失败即启动失败（此时无旧模型可回滚）。"""
        self._llm = self.load_fn(model_id)
        self.load_count += 1
        self.active_model_id = model_id
        logger.info('preloaded model %s', model_id)

    def _unload_current(self) -> None:
        llm, self._llm = self._llm, None
        self.active_model_id = None
        if llm is None:
            return
        close = getattr(llm, 'close', None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # 析构失败不应阻断回落校验
                logger.warning('unload: close() raised %s', exc)
        del llm
        gc.collect()

    def _wait_vram_fallback(self) -> bool:
        """等显存回落至基线（≤ vram_limit_mib）；探测不到 nvidia-smi 时跳过。"""
        used = self.vram_probe()
        if used is None:
            logger.warning('vram: nvidia-smi unavailable, skip fallback check')
            return True
        deadline = time.monotonic() + self.vram_deadline_s
        while used > self.vram_limit_mib:
            if time.monotonic() >= deadline:
                logger.error(
                    'vram: fallback failed (used=%.0fMiB > %.0fMiB), refuse to load',
                    used,
                    self.vram_limit_mib,
                )
                return False
            time.sleep(self.vram_interval_s)
            probed = self.vram_probe()
            if probed is None:
                return True
            used = probed
        logger.info('vram: fell back to %.0fMiB, safe to load', used)
        return True

    def _try_load(self, model_id: str) -> bool:
        try:
            llm = self.load_fn(model_id)
        except Exception as exc:
            logger.error('load failed: %s (%s)', model_id, exc)
            return False
        self._llm = llm
        self.active_model_id = model_id
        self.load_count += 1
        logger.info('loaded model %s', model_id)
        return True

    def _swap(self, target_id: str) -> None:
        old_id = self.active_model_id
        logger.info('swap: unload %s -> load %s', old_id, target_id)
        self._unload_current()
        if self._wait_vram_fallback() and self._try_load(target_id):
            return
        logger.warning('swap: target %s unusable, rolling back to %s', target_id, old_id)
        if old_id is not None and self._try_load(old_id):
            raise SwapFailed(f'model swap to {target_id} failed; rolled back to {old_id}')
        self.is_degraded = True
        logger.error('swap: rollback failed, engine degraded')
        raise EngineUnavailable('model swap failed and rollback failed: engine unavailable')

    # ------------------------------------------------------------------- 取用
    def acquire(self, model_id: str) -> Lease:
        """阻塞取锁 + 必要时切换；失败抛 SwapTimeout / SwapFailed / EngineUnavailable。"""
        if not self._lock.acquire(timeout=self.swap_timeout_s):
            raise SwapTimeout(f'busy: model lock not acquired within {self.swap_timeout_s}s')
        try:
            if self.is_degraded:
                raise EngineUnavailable('degraded: model engine unavailable')
            if self.active_model_id != model_id:
                self._swap(model_id)
            return Lease(self, self._llm, model_id)
        except BaseException:
            self._lock.release()
            raise

    @contextlib.contextmanager
    def lease(self, model_id: str):
        lease = self.acquire(model_id)
        try:
            yield lease
        finally:
            lease.release()


def create_app(manager: ModelManager, api_key: str):
    from fastapi import FastAPI, Request
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import JSONResponse, StreamingResponse

    class SafeStreamingResponse(StreamingResponse):
        """确保在客户端断连、异常或任务取消时，生成器被关闭且租约必然释放。"""

        def __init__(self, content, *args, lease: Lease | None = None, **kwargs):
            super().__init__(content, *args, **kwargs)
            self.lease = lease

        async def __call__(self, scope, receive, send):
            try:
                await super().__call__(scope, receive, send)
            finally:
                try:
                    if hasattr(self.body_iterator, 'aclose'):
                        await self.body_iterator.aclose()
                except Exception:
                    pass
                if self.lease is not None:
                    self.lease.release()

    registry = manager.registry
    app = FastAPI(title='on-device-quant GGUF serving')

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
        if manager.is_degraded:
            return JSONResponse(
                {'status': 'degraded', 'reason': 'model engine unavailable'},
                status_code=503,
            )
        return {'status': 'ok'}

    @app.get('/v1/models')
    async def list_models():
        return {
            'object': 'list',
            'data': [
                {
                    'id': model_id,
                    'object': 'model',
                    'created': int(time.time()),
                    'owned_by': 'local',
                }
                for model_id in registry.ids()
            ],
        }

    def _completion_kwargs(body: dict, model_id: str) -> dict:
        max_tok = body.get('max_tokens') or body.get('max_completion_tokens') or DEFAULT_MAX_TOKENS
        return {
            'max_tokens': int(max_tok),
            'temperature': float(body.get('temperature', 0.0) or 0.0),
            'top_p': float(body.get('top_p', 1.0) or 1.0),
            'stop': stop_sequences(model_id),
            'echo': False,
        }

    def _error(status_code: int, message: str) -> JSONResponse:
        return JSONResponse(
            {
                'error': {
                    'message': message,
                    'type': 'invalid_request_error' if status_code == 404 else 'server_error',
                    'code': status_code,
                }
            },
            status_code=status_code,
        )

    @app.post('/v1/chat/completions')
    async def chat_completions(request: Request):
        body = await request.json()
        # 降级态优先判：此时 active_model_id 为 None，若先解析模型会把「引擎不可用」误报为「模型不存在」
        if manager.is_degraded:
            return _error(500, 'degraded: model engine unavailable')
        requested = body.get('model')
        model_id = registry.resolve(requested) if requested else manager.active_model_id
        if model_id is None:
            # 未注册或歧义标识：404，不影响正在运行的模型
            return _error(404, f'Model {requested!r} not found or ambiguous')

        messages = body.get('messages') or []
        tools = body.get('tools')
        tool_choice = body.get('tool_choice')
        use_tools = is_instruct_model(model_id) and bool(tools) and tool_choice != 'none'

        prompt = build_prompt(messages, model_id, tools=tools, tool_choice=tool_choice)
        kwargs = _completion_kwargs(body, model_id)

        try:
            lease = await run_in_threadpool(manager.acquire, model_id)
        except SwapTimeout as exc:
            return _error(503, str(exc))
        except (SwapFailed, EngineUnavailable) as exc:
            return _error(500, str(exc))

        # 预检输入 token 数，若超过模型 n_ctx，直接在握手前返回 400（OpenAI 标准行为），
        # 避免流式建立后底层抛错断流，导致客户端报 'Stream ended without finish_reason'
        if hasattr(lease.llm, 'tokenize') and hasattr(lease.llm, 'n_ctx'):
            try:
                input_tokens = len(lease.llm.tokenize(prompt.encode('utf-8'), add_bos=False))
                max_ctx = lease.llm.n_ctx()
                if input_tokens >= max_ctx:
                    lease.release()
                    return _error(
                        400,
                        f"This model's maximum context length is {max_ctx} tokens. "
                        f"However, your messages resulted in {input_tokens} tokens. Please reduce the length of the messages.",
                    )
            except Exception:
                pass

        if not body.get('stream'):
            try:
                def _complete_serialized():
                    return lease.llm(prompt, **kwargs)

                result = await run_in_threadpool(_complete_serialized)
            finally:
                lease.release()

            choice = result['choices'][0]
            text = choice.get('text', '')
            usage = result.get('usage') or {}
            tokens = int(usage.get('completion_tokens', 0))
            finish_reason = choice.get('finish_reason')

            if use_tools:
                tool_calls, stripped = parse_tool_calls(text)
                if tool_calls:
                    finish_reason = 'tool_calls'
                    msg_obj = {
                        'role': 'assistant',
                        'content': stripped or None,
                        'tool_calls': tool_calls,
                    }
                else:
                    if finish_reason not in ('stop', 'length'):
                        finish_reason = 'length' if tokens >= kwargs['max_tokens'] else 'stop'
                    msg_obj = {'role': 'assistant', 'content': text}
            else:
                if finish_reason not in ('stop', 'length'):
                    finish_reason = 'length' if tokens >= kwargs['max_tokens'] else 'stop'
                msg_obj = {'role': 'assistant', 'content': text}

            return {
                'id': f'chatcmpl-{int(time.time() * 1000)}',
                'object': 'chat.completion',
                'created': int(time.time()),
                'model': model_id,
                'choices': [
                    {
                        'index': 0,
                        'message': msg_obj,
                        'finish_reason': finish_reason,
                    }
                ],
                'usage': {
                    'prompt_tokens': int(usage.get('prompt_tokens', 0)),
                    'completion_tokens': tokens,
                    'total_tokens': int(usage.get('total_tokens', 0)),
                },
            }

        created = int(time.time())
        chunk_id = f'chatcmpl-{int(time.time() * 1000)}'

        def _chunk(delta: dict, finish: str | None = None) -> str:
            payload = {
                'id': chunk_id,
                'object': 'chat.completion.chunk',
                'created': created,
                'model': model_id,
                'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}],
            }
            return f'data: {json.dumps(payload, ensure_ascii=False)}\n\n'

        async def event_stream():
            # Starlette 1.10 起 StreamingResponse 只接受异步迭代器（同步生成器会产出空 body），
            # 而 llama_cpp 的流式迭代是同步阻塞调用 -> 逐片丢进线程池取，事件循环不被占用。
            sentinel = object()
            finish_reason = None
            pieces = 0
            stream_error = None
            try:
                try:
                    # iterator 必须在 try 内创建：首片前抛错（如 prompt 超 n_ctx）也要归还锁
                    iterator = lease.llm(prompt, **kwargs, stream=True)
                    if not use_tools:
                        while True:
                            piece = await run_in_threadpool(next, iterator, sentinel)
                            if piece is sentinel:
                                break
                            choice = piece['choices'][0]
                            if choice.get('finish_reason'):
                                finish_reason = choice['finish_reason']
                            delta = choice.get('text', '')
                            if not delta:
                                continue
                            pieces += 1
                            yield _chunk({'content': delta})
                    else:
                        accumulated_text = ''
                        sent_content_idx = 0
                        tool_mode = False
                        tool_call_state = []
                        tag = '<tool_call>'
                        tag_len = len(tag)

                        while True:
                            piece = await run_in_threadpool(next, iterator, sentinel)
                            if piece is sentinel:
                                break
                            choice = piece['choices'][0]
                            if choice.get('finish_reason'):
                                finish_reason = choice['finish_reason']
                            delta = choice.get('text', '')
                            if not delta:
                                continue
                            pieces += 1
                            accumulated_text += delta

                            if not tool_mode:
                                tag_pos = accumulated_text.find(tag)
                                if tag_pos != -1:
                                    tool_mode = True
                                    unsent = accumulated_text[sent_content_idx:tag_pos]
                                    if unsent:
                                        yield _chunk({'content': unsent})
                                    sent_content_idx = tag_pos
                                else:
                                    overlap = 0
                                    for k in range(min(tag_len - 1, len(accumulated_text)), 0, -1):
                                        if accumulated_text.endswith(tag[:k]):
                                            overlap = k
                                            break
                                    safe_end = len(accumulated_text) - overlap
                                    if safe_end > sent_content_idx:
                                        to_send = accumulated_text[sent_content_idx:safe_end]
                                        yield _chunk({'content': to_send})
                                        sent_content_idx = safe_end

                            if tool_mode:
                                tc_starts = [m.start() for m in re.finditer(r'<tool_call>', accumulated_text)]
                                for i, start_pos in enumerate(tc_starts):
                                    next_start = tc_starts[i + 1] if i + 1 < len(tc_starts) else len(accumulated_text)
                                    close_match = re.search(r'</tool_call>', accumulated_text[start_pos:next_start])
                                    if close_match:
                                        end_pos = start_pos + close_match.start()
                                        has_close = True
                                    else:
                                        end_pos = next_start
                                        has_close = False

                                    tc_text = accumulated_text[start_pos + tag_len:end_pos]

                                    while len(tool_call_state) <= i:
                                        tool_call_state.append({
                                            'id': f'call_{uuid.uuid4().hex[:8]}',
                                            'name': None,
                                            'name_sent': False,
                                            'streamed_args_len': 0,
                                            'closed': False,
                                        })
                                    st = tool_call_state[i]

                                    if not st['name_sent']:
                                        m_name = re.search(r'"name"\s*:\s*"([^"]+)"', tc_text)
                                        if m_name:
                                            st['name'] = m_name.group(1)
                                            st['name_sent'] = True
                                            tc_delta = {
                                                'index': i,
                                                'id': st['id'],
                                                'type': 'function',
                                                'function': {'name': st['name']},
                                            }
                                            yield _chunk({'tool_calls': [tc_delta]})

                                    m_args = re.search(r'"arguments"\s*:\s*', tc_text)
                                    if m_args:
                                        args_start = m_args.end()
                                        while args_start < len(tc_text) and tc_text[args_start].isspace():
                                            args_start += 1
                                        if args_start < len(tc_text):
                                            first_char = tc_text[args_start]
                                            current_args_sub = ''
                                            args_closed = False
                                            if first_char in ('{', '['):
                                                depth = 0
                                                in_str = False
                                                esc = False
                                                for p in range(args_start, len(tc_text)):
                                                    ch = tc_text[p]
                                                    if in_str:
                                                        if esc:
                                                            esc = False
                                                        elif ch == '\\':
                                                            esc = True
                                                        elif ch == '"':
                                                            in_str = False
                                                    else:
                                                        if ch == '"':
                                                            in_str = True
                                                        elif ch in ('{', '['):
                                                            depth += 1
                                                        elif ch in ('}', ']'):
                                                            depth -= 1
                                                            if depth == 0:
                                                                current_args_sub = tc_text[args_start : p + 1]
                                                                args_closed = True
                                                                break
                                                if not args_closed:
                                                    current_args_sub = tc_text[args_start:]
                                            elif first_char == '"':
                                                esc = False
                                                for p in range(args_start + 1, len(tc_text)):
                                                    ch = tc_text[p]
                                                    if esc:
                                                        esc = False
                                                    elif ch == '\\':
                                                        esc = True
                                                    elif ch == '"':
                                                        current_args_sub = tc_text[args_start : p + 1]
                                                        args_closed = True
                                                        break
                                                if not args_closed:
                                                    current_args_sub = tc_text[args_start:]
                                            else:
                                                for p in range(args_start, len(tc_text)):
                                                    if tc_text[p] in (',', '}', ']', '\n'):
                                                        current_args_sub = tc_text[args_start:p]
                                                        args_closed = True
                                                        break
                                                if not args_closed:
                                                    current_args_sub = tc_text[args_start:]

                                            diff = current_args_sub[st['streamed_args_len']:]
                                            if diff:
                                                tc_delta = {
                                                    'index': i,
                                                    'function': {'arguments': diff},
                                                }
                                                yield _chunk({'tool_calls': [tc_delta]})
                                                st['streamed_args_len'] += len(diff)

                                            if args_closed:
                                                st['closed'] = True
                                            elif has_close:
                                                st['closed'] = False
                                                st['illegal_close'] = True
                                        else:
                                            if has_close:
                                                st['closed'] = False
                                                st['illegal_close'] = True
                                    elif has_close:
                                        if st['name_sent']:
                                            st['closed'] = True
                                        else:
                                            st['closed'] = False
                                            st['illegal_close'] = True
                except Exception as exc:
                    stream_error = exc
                    logger.exception('stream generation error: %s', exc)
            finally:
                lease.release()

            if stream_error is not None:
                # 异常发生时必须发送携带 delta 和 finish_reason 的终结 chunk，不能静默断流
                yield _chunk({'content': f'\n[Error: {stream_error}]'}, 'stop')
                yield 'data: [DONE]\n\n'
                return

            if not use_tools:
                if finish_reason not in ('stop', 'length'):
                    finish_reason = 'length' if pieces >= kwargs['max_tokens'] else 'stop'
            else:
                is_truncated = finish_reason == 'length' or pieces >= kwargs['max_tokens']
                if not tool_mode:
                    unsent = accumulated_text[sent_content_idx:]
                    if unsent:
                        yield _chunk({'content': unsent})
                    finish_reason = 'length' if is_truncated else 'stop'
                else:
                    has_valid_tool_call = bool(tool_call_state) and all(
                        st['name_sent'] and st['closed'] and not st.get('illegal_close')
                        for st in tool_call_state
                    )
                    if is_truncated:
                        finish_reason = 'length'
                    elif has_valid_tool_call:
                        finish_reason = 'tool_calls'
                    else:
                        unsent = accumulated_text[sent_content_idx:]
                        if unsent:
                            yield _chunk({'content': unsent})
                        finish_reason = 'stop'

            yield _chunk({}, finish_reason)
            yield 'data: [DONE]\n\n'

        return SafeStreamingResponse(event_stream(), media_type='text/event-stream', lease=lease)

    return app


def build_llama_loader(registry: ModelRegistry, n_ctx: int, n_gpu_layers: int, n_threads: int):
    """返回 load_fn(model_id) -> Llama；文件路径由注册表解析。"""

    def _load(model_id: str):
        from llama_cpp import Llama

        model_path = registry.path_of(model_id)
        # 显存安全保护：Q8_0 权重较重 (3.29G)，开 64k 会超 6GB 显存，故 Q8_0 自动保护在满血 32k(32768)；
        # 主力 Q5_K_M 与 Q3_K_M 则顶格拉满至 64k(65536)！
        actual_n_ctx = n_ctx
        if 'q8_0' in model_id.lower() and actual_n_ctx > 32768:
            actual_n_ctx = 32768
            logger.info('model %s clamped n_ctx from %d to 32768 for 6GB VRAM safety', model_id, n_ctx)

        logger.info(
            'loading %s (n_ctx=%d, n_gpu_layers=%d) from %s',
            model_id,
            actual_n_ctx,
            n_gpu_layers,
            model_path,
        )
        kwargs = {
            'model_path': str(model_path),
            'n_ctx': actual_n_ctx,
            'n_gpu_layers': n_gpu_layers,
            'verbose': False,
            'seed': 0,
        }
        if n_threads > 0:
            kwargs['n_threads'] = n_threads
        return Llama(**kwargs)

    return _load


def main(argv=None):
    parser = argparse.ArgumentParser(description='OpenAI 兼容 GGUF 推理服务（llama.cpp CUDA，Bearer 进程内鉴权）')
    parser.add_argument('--model', help='单个 GGUF 模型文件路径（显式指定则退化为单模型模式）')
    parser.add_argument(
        '--models-dir',
        default=str(DEFAULT_MODELS_DIR),
        help=f'模型仓储目录，递归扫描 *.gguf 自动注册 (默认 {DEFAULT_MODELS_DIR})',
    )
    parser.add_argument('--host', default=DEFAULT_HOST, help='监听地址 (默认 0.0.0.0 面向局域网)')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help='监听端口 (默认 8080)')
    parser.add_argument('--api-key', help='鉴权密钥 (覆盖 $LOCAL_API_KEY)')
    parser.add_argument('--log-file', help='日志文件输出路径 (自动创建父目录)')
    parser.add_argument('--n-ctx', type=int, default=DEFAULT_N_CTX, help='上下文长度 (默认 4096)')
    parser.add_argument(
        '--n-gpu-layers',
        type=int,
        default=DEFAULT_N_GPU_LAYERS,
        help='offload 到 GPU 的层数 (默认 99 = 全部驻留显存)',
    )
    parser.add_argument('--n-threads', type=int, default=0, help='CPU 线程数 (0 = 由 llama.cpp 自选)')
    parser.add_argument(
        '--swap-timeout',
        type=float,
        default=DEFAULT_SWAP_TIMEOUT_S,
        help=f'等锁/切换超时秒数，超时返回 503 (默认 {DEFAULT_SWAP_TIMEOUT_S:.0f})',
    )
    args = parser.parse_args(argv)

    if args.model:
        model_path = Path(args.model).resolve()
        if not model_path.is_file():
            print(f'[serve_gguf] ERROR: 模型文件不存在: {model_path}', file=sys.stderr)
            return 1
        registry = ModelRegistry([model_path])
    else:
        models_dir = Path(args.models_dir).resolve()
        if not models_dir.is_dir():
            print(f'[serve_gguf] ERROR: 模型目录不存在: {models_dir}', file=sys.stderr)
            return 1
        registry = ModelRegistry.from_dir(models_dir)

    default_id = registry.default_id()
    if default_id is None:
        print(f'[serve_gguf] ERROR: 未发现任何 .gguf 模型: {args.models_dir}', file=sys.stderr)
        return 1

    setup_logging(args.log_file)
    api_key = resolve_api_key(args.api_key)

    if not is_loopback(args.host) and api_key == DEFAULT_API_KEY:
        logger.warning(SECURITY_WARNING)

    preload_cuda_libs()
    manager = ModelManager(
        registry,
        build_llama_loader(registry, args.n_ctx, args.n_gpu_layers, args.n_threads),
        swap_timeout_s=args.swap_timeout,
    )

    try:
        manager.preload(default_id)
    except Exception as exc:
        print(f'[serve_gguf] ERROR: 预载模型失败 {default_id}: {exc}', file=sys.stderr)
        return 1

    app = create_app(manager, api_key)

    print('=' * 68)
    print('OpenAI-Compatible GGUF Serving (llama.cpp CUDA)')
    print('=' * 68)
    print(f'Models      : {", ".join(registry.ids())}')
    print(f'Active      : {manager.active_model_id} (n_ctx={args.n_ctx}, n_gpu_layers={args.n_gpu_layers})')
    print(f'Base URL    : http://{args.host}:{args.port}/v1')
    print(f'Health      : http://{args.host}:{args.port}/health')
    print(f'API Key     : {mask_key(api_key)} (Bearer auth enforced)')
    if args.log_file:
        print(f'Log File    : {Path(args.log_file).resolve()}')
    print('=' * 68)

    import uvicorn

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level='warning', access_log=False)
    except OSError as exc:
        print(f'[serve_gguf] ERROR: 启动失败 (端口 {args.port} 可能被占用): {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        os._exit(0)
