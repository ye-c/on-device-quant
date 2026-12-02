#!/usr/bin/env python3
"""``scripts/serve_gguf.py`` 契约门禁测试（纯标准库 unittest，零新增三方依赖）。

覆盖矩阵：
  1. ModelRegistry：完整 stem / 唯一别名（忽略大小写）/ 歧义别名作废 / 未知标识
  2. ModelManager 状态机：活跃模型不复用加载、切换先卸载再加载、显存回落校验
  3. 等锁超时注入（0.05s）-> HTTP 503，不发生永久挂起
  4. 切换失败回滚 / 双重失败 -> 降级 -> /health 503 + 推理 500
  5. 裸 ASGI 往返（不依赖 httpx/pytest）：401 鉴权拦截、404 未知模型、流式尾包 length/stop
  6. ChatML / role 前缀提示词与停止符分流

用法::

    uv run python -m unittest scripts/test_serve_gguf.py -v
"""

import asyncio
import importlib.util
import json
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().with_name('serve_gguf.py')
_SPEC = importlib.util.spec_from_file_location('serve_gguf_under_test', MODULE_PATH)
serve_gguf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(serve_gguf)

ModelRegistry = serve_gguf.ModelRegistry
ModelManager = serve_gguf.ModelManager
create_app = serve_gguf.create_app
build_prompt = serve_gguf.build_prompt
stop_sequences = serve_gguf.stop_sequences

API_KEY = 'sk-unit-test-key'
AUTH = {'authorization': f'Bearer {API_KEY}', 'content-type': 'application/json'}


# --------------------------------------------------------------------- 测试替身
class FakeLlama:
    """替身模型实例：记录调用，可模拟生成、流式分片与 finish_reason。"""

    def __init__(self, model_id, reply='hello', finish='stop', pieces=None, piece_finish=None):
        self.model_id = model_id
        self.reply = reply
        self.finish = finish
        self.pieces = pieces if pieces is not None else ['hel', 'lo']
        self.piece_finish = piece_finish
        self.closed = False
        self.prompts = []

    def __call__(self, prompt, stream=False, **kwargs):
        self.prompts.append(prompt)
        if stream:
            chunks = [
                {'choices': [{'index': 0, 'text': p, 'finish_reason': None}]} for p in self.pieces
            ]
            chunks.append(
                {
                    'choices': [
                        {'index': 0, 'text': '', 'finish_reason': self.piece_finish or self.finish}
                    ]
                }
            )
            return iter(chunks)
        return {
            'choices': [{'index': 0, 'text': self.reply, 'finish_reason': self.finish}],
            'usage': {'prompt_tokens': 3, 'completion_tokens': 2, 'total_tokens': 5},
        }

    def close(self):
        self.closed = True


def make_loader(instances, fail_ids=()):
    """返回 (load_fn, calls)；fail_ids 中的模型加载即抛异常。"""
    calls = []

    def _load(model_id):
        calls.append(model_id)
        if model_id in fail_ids:
            raise RuntimeError(f'cannot load {model_id}')
        if model_id not in instances:
            instances[model_id] = FakeLlama(model_id)
        return instances[model_id]

    return _load, calls


def make_manager(instances=None, fail_ids=(), **kwargs):
    instances = {} if instances is None else instances
    loader, calls = make_loader(instances, fail_ids)
    registry = ModelRegistry([Path(f'/tmp/{name}.gguf') for name in ('Qwen2.5-3B-Instruct-Q4_K_M', 'Qwen2.5-3B-Instruct-Q8_0')])
    manager = ModelManager(registry, loader, vram_probe=lambda: 700.0, **kwargs)
    return manager, calls, instances


# ------------------------------------------------------------------ 裸 ASGI 通道
def asgi_request(app, method, path, headers=None, payload=None):
    """不依赖 httpx：直接以 ASGI 三元组驱动应用，返回 (status, raw_body)。"""
    body = b'' if payload is None else json.dumps(payload).encode()
    raw_headers = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    scope = {
        'type': 'http',
        'asgi': {'version': '3.0', 'spec_version': '2.3'},
        'http_version': '1.1',
        'method': method,
        'scheme': 'http',
        'path': path,
        'raw_path': path.encode(),
        'query_string': b'',
        'root_path': '',
        'headers': raw_headers,
        'client': ('127.0.0.1', 54321),
        'server': ('127.0.0.1', 18080),
    }
    queue = [{'type': 'http.request', 'body': body, 'more_body': False}]
    sent = []
    # 真服务器上 receive() 在无数据时会阻塞；若这里立刻返回 http.disconnect，
    # Starlette(<2.4 spec) 的 listen_for_disconnect 会立刻结束并 cancel 掉流式任务。
    idle = asyncio.Event()

    async def receive():
        if queue:
            return queue.pop(0)
        await idle.wait()
        return {'type': 'http.disconnect'}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    status = next(m['status'] for m in sent if m['type'] == 'http.response.start')
    raw = b''.join(m.get('body', b'') for m in sent if m['type'] == 'http.response.body')
    return status, raw


def parse_sse(raw: bytes):
    """SSE 文本 -> data 载荷列表（保留 [DONE] 标记）。"""
    payloads = []
    for line in raw.decode().splitlines():
        if line.startswith('data: '):
            payloads.append(json.loads(line[6:]) if line[6:] != '[DONE]' else '[DONE]')
    return payloads


# ---------------------------------------------------------------------- 注册表
class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.registry = ModelRegistry(
            [
                Path('/tmp/Qwen2.5-3B-Instruct-Q4_K_M.gguf'),
                Path('/tmp/Qwen2.5-3B-Instruct-Q8_0.gguf'),
            ]
        )

    def test_full_stem_and_alias_resolution(self):
        self.assertEqual(
            self.registry.resolve('Qwen2.5-3B-Instruct-Q4_K_M'), 'Qwen2.5-3B-Instruct-Q4_K_M'
        )
        self.assertEqual(self.registry.resolve('q4_k_m'), 'Qwen2.5-3B-Instruct-Q4_K_M')
        self.assertEqual(self.registry.resolve('Q8_0'), 'Qwen2.5-3B-Instruct-Q8_0')
        self.assertIsNone(self.registry.resolve('unknown_model'))
        self.assertIsNone(self.registry.resolve(None))

    def test_default_prefers_configured_model(self):
        # D1（修订）：默认档为 Q8_0，即使 Q4_K_M 也在仓储里
        self.assertEqual(self.registry.default_id(), 'Qwen2.5-3B-Instruct-Q8_0')

    def test_ambiguous_alias_disabled(self):
        registry = ModelRegistry(
            [Path('/tmp/A-3B-Q4_K_M.gguf'), Path('/tmp/B-3B-Q4_K_M.gguf')]
        )
        # 同名尾段别名作废，必须使用全名
        self.assertIsNone(registry.resolve('Q4_K_M'))
        self.assertEqual(registry.resolve('A-3B-Q4_K_M'), 'A-3B-Q4_K_M')
        self.assertEqual(registry.resolve('B-3B-Q4_K_M'), 'B-3B-Q4_K_M')

    def test_default_model_id_is_sorted_when_absent(self):
        # DEFAULT_MODEL_ID 未注册 -> 字典序首个（Q4_K_M 不再被特殊偏好）
        registry = ModelRegistry([Path('/tmp/B-Q8_0x.gguf'), Path('/tmp/A-Q6_K.gguf')])
        self.assertEqual(registry.default_id(), 'A-Q6_K')


# ----------------------------------------------------------------- 管理器状态机
class ManagerTest(unittest.TestCase):
    def test_active_model_not_reloaded(self):
        manager, calls, instances = make_manager()
        manager.preload('Qwen2.5-3B-Instruct-Q4_K_M')
        with manager.lease('Qwen2.5-3B-Instruct-Q4_K_M') as lease:
            self.assertIs(lease.llm, instances['Qwen2.5-3B-Instruct-Q4_K_M'])
        self.assertEqual(calls, ['Qwen2.5-3B-Instruct-Q4_K_M'])

    def test_swap_unloads_old_then_loads_new(self):
        manager, calls, instances = make_manager()
        manager.preload('Qwen2.5-3B-Instruct-Q4_K_M')
        with manager.lease('Qwen2.5-3B-Instruct-Q8_0'):
            pass
        self.assertTrue(instances['Qwen2.5-3B-Instruct-Q4_K_M'].closed)
        self.assertEqual(manager.active_model_id, 'Qwen2.5-3B-Instruct-Q8_0')
        self.assertEqual(calls, ['Qwen2.5-3B-Instruct-Q4_K_M', 'Qwen2.5-3B-Instruct-Q8_0'])
        self.assertFalse(manager.is_degraded)

    def test_vram_not_released_blocks_load(self):
        manager, calls, instances = make_manager()
        manager.preload('Qwen2.5-3B-Instruct-Q4_K_M')
        # 显存迟迟不回落 -> 拒绝载入新模型，回落校验被触发
        manager.vram_probe = lambda: 3000.0
        manager.vram_deadline_s = 0.0
        with self.assertRaises(serve_gguf.SwapFailed):
            manager.acquire('Qwen2.5-3B-Instruct-Q8_0')
        self.assertNotIn('Qwen2.5-3B-Instruct-Q8_0', calls)
        self.assertEqual(manager.active_model_id, 'Qwen2.5-3B-Instruct-Q4_K_M')

    def test_vram_polling_waits_for_fallback(self):
        manager, calls, _ = make_manager()
        manager.preload('Qwen2.5-3B-Instruct-Q4_K_M')
        readings = iter([3000.0, 3000.0, 700.0])
        manager.vram_probe = lambda: next(readings, 700.0)
        manager.vram_interval_s = 0.0
        manager.vram_deadline_s = 1.0
        with manager.lease('Qwen2.5-3B-Instruct-Q8_0'):
            pass
        self.assertEqual(manager.active_model_id, 'Qwen2.5-3B-Instruct-Q8_0')

    def test_double_failure_degrades(self):
        manager, _, _ = make_manager()
        manager.preload('Qwen2.5-3B-Instruct-Q4_K_M')
        # 目标与回滚目标同时不可用
        manager.load_fn = lambda model_id: (_ for _ in ()).throw(RuntimeError('boom'))
        with self.assertRaises(serve_gguf.EngineUnavailable):
            manager.acquire('Qwen2.5-3B-Instruct-Q8_0')
        self.assertTrue(manager.is_degraded)
        self.assertIsNone(manager.active_model_id)


# --------------------------------------------------------------- HTTP 契约往返
class HttpContractTest(unittest.TestCase):
    def setUp(self):
        self.manager, self.calls, self.instances = make_manager()
        self.manager.preload('Qwen2.5-3B-Instruct-Q4_K_M')
        self.app = create_app(self.manager, API_KEY)

    def test_auth_401_for_all_endpoints(self):
        for path in ('/health', '/v1/models'):
            status, _ = asgi_request(self.app, 'GET', path)
            self.assertEqual(status, 401, path)
            status, _ = asgi_request(
                self.app, 'GET', path, headers={'authorization': 'Bearer wrong-key'}
            )
            self.assertEqual(status, 401, path)
        status, _ = asgi_request(
            self.app, 'POST', '/v1/chat/completions', payload={'messages': []}
        )
        self.assertEqual(status, 401)

        status, raw = asgi_request(self.app, 'GET', '/health', headers=AUTH)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw), {'status': 'ok'})

    def test_models_list_contains_all_registered(self):
        status, raw = asgi_request(self.app, 'GET', '/v1/models', headers=AUTH)
        self.assertEqual(status, 200)
        ids = [item['id'] for item in json.loads(raw)['data']]
        self.assertEqual(
            ids, ['Qwen2.5-3B-Instruct-Q4_K_M', 'Qwen2.5-3B-Instruct-Q8_0']
        )

    def test_unknown_model_404_and_active_untouched(self):
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={'model': 'nope', 'messages': [{'role': 'user', 'content': 'hi'}]},
        )
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(raw)['error']['type'], 'invalid_request_error')
        self.assertEqual(self.manager.active_model_id, 'Qwen2.5-3B-Instruct-Q4_K_M')
        self.assertEqual(len(self.calls), 1)

    def test_hot_swap_served_via_alias(self):
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={'model': 'q8_0', 'messages': [{'role': 'user', 'content': 'hi'}]},
        )
        self.assertEqual(status, 200)
        body = json.loads(raw)
        self.assertEqual(body['model'], 'Qwen2.5-3B-Instruct-Q8_0')
        self.assertEqual(body['choices'][0]['finish_reason'], 'stop')
        self.assertEqual(self.manager.active_model_id, 'Qwen2.5-3B-Instruct-Q8_0')
        self.assertTrue(self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].closed)

    def test_timeout_injection_returns_503(self):
        self.manager.swap_timeout_s = 0.05
        held = self.manager.acquire('Qwen2.5-3B-Instruct-Q4_K_M')
        try:
            status, raw = asgi_request(
                self.app,
                'POST',
                '/v1/chat/completions',
                headers=AUTH,
                payload={'model': 'Q4_K_M', 'messages': [{'role': 'user', 'content': 'hi'}]},
            )
        finally:
            held.release()
        self.assertEqual(status, 503)
        self.assertIn('busy', json.loads(raw)['error']['message'])

    def test_degraded_health_503_and_completion_500(self):
        self.manager.load_fn = lambda model_id: (_ for _ in ()).throw(RuntimeError('boom'))
        status, _ = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={'model': 'Q8_0', 'messages': [{'role': 'user', 'content': 'hi'}]},
        )
        self.assertEqual(status, 500)
        self.assertTrue(self.manager.is_degraded)

        status, raw = asgi_request(self.app, 'GET', '/health', headers=AUTH)
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(raw)['status'], 'degraded')

        status, _ = asgi_request(self.app, 'GET', '/v1/models', headers=AUTH)
        self.assertEqual(status, 200)

        # R2: 降级态下不带 model 字段也不得回 404（模型存在，引擎不可用）
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={'messages': [{'role': 'user', 'content': 'hi'}]},
        )
        self.assertEqual(status, 500)
        self.assertIn('degraded', json.loads(raw)['error']['message'])

    def test_lock_released_when_stream_raises_before_first_chunk(self):
        # R1: 流式首片前抛错（如 prompt 超 n_ctx）也必须归还互斥锁，否则后续请求全 503
        class BoomStream(FakeLlama):
            def __call__(self, prompt, stream=False, **kwargs):
                raise RuntimeError('Requested tokens exceed context window')

        # 单独起一个真正预载了「会抛错的实例」的管理器，避免 setUp 里的正常实例掩盖问题
        instances = {'Qwen2.5-3B-Instruct-Q4_K_M': BoomStream('Qwen2.5-3B-Instruct-Q4_K_M')}
        manager, _, _ = make_manager(instances=instances)
        manager.preload('Qwen2.5-3B-Instruct-Q4_K_M')
        app = create_app(manager, API_KEY)

        # 异常是否穿出 ASGI 层取决于 Starlette 内部 task group（会聚成 ExceptionGroup 或被吸收），
        # 本条只关心它的副作用：互斥锁必须归还。
        try:
            asgi_request(
                app,
                'POST',
                '/v1/chat/completions',
                headers=AUTH,
                payload={
                    'model': 'Q4_K_M',
                    'stream': True,
                    'messages': [{'role': 'user', 'content': 'hi'}],
                },
            )
        except BaseException:  # noqa: BLE001 - 流式异常形态由框架决定
            pass
        self.assertFalse(manager._lock.locked(), 'stream error leaked the lock')

        # 锁已归还：换回正常实例后的普通请求必须能正常服务（不得是 503）
        manager._llm = FakeLlama('Qwen2.5-3B-Instruct-Q4_K_M')
        status, _ = asgi_request(
            app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={'model': 'Q4_K_M', 'messages': [{'role': 'user', 'content': 'hi'}]},
        )
        self.assertEqual(status, 200)

    def test_stream_tail_finish_reason_stop(self):
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={
                'model': 'Q4_K_M',
                'stream': True,
                'messages': [{'role': 'user', 'content': 'hi'}],
            },
        )
        self.assertEqual(status, 200)
        payloads = parse_sse(raw)
        self.assertEqual(payloads[-1], '[DONE]')
        tail = payloads[-2]
        self.assertEqual(tail['choices'][0]['finish_reason'], 'stop')
        self.assertEqual(tail['choices'][0]['delta'], {})
        self.assertEqual(payloads[0]['choices'][0]['delta']['content'], 'hel')

    def test_stream_tail_finish_reason_length(self):
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].piece_finish = 'length'
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={
                'model': 'Q4_K_M',
                'stream': True,
                'messages': [{'role': 'user', 'content': 'hi'}],
            },
        )
        self.assertEqual(status, 200)
        tail = parse_sse(raw)[-2]
        self.assertEqual(tail['choices'][0]['finish_reason'], 'length')

    def test_non_stream_finish_reason_length(self):
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].finish = 'length'
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={'model': 'Q4_K_M', 'messages': [{'role': 'user', 'content': 'hi'}]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)['choices'][0]['finish_reason'], 'length')

    def test_lock_released_after_errors(self):
        # 404 与 503 路径都不得泄漏互斥锁
        asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={'model': 'nope', 'messages': []},
        )
        self.manager.swap_timeout_s = 0.05
        status, _ = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={'model': 'Q8_0', 'messages': [{'role': 'user', 'content': 'hi'}]},
        )
        self.assertEqual(status, 200)


# ------------------------------------------------------------------ 提示词分流
class PromptTest(unittest.TestCase):
    def test_instruct_uses_chatml(self):
        prompt = build_prompt(
            [
                {'role': 'system', 'content': 'be nice'},
                {'role': 'user', 'content': 'ping'},
            ],
            'Qwen2.5-3B-Instruct-Q4_K_M',
        )
        self.assertTrue(prompt.startswith('<|im_start|>system\nbe nice<|im_end|>\n'))
        self.assertIn('<|im_start|>user\nping<|im_end|>\n', prompt)
        self.assertTrue(prompt.endswith('<|im_start|>assistant\n'))
        self.assertIn('<|im_end|>', stop_sequences('Qwen2.5-3B-Instruct-Q4_K_M'))

    def test_base_checkpoint_falls_back(self):
        prompt = build_prompt([{'role': 'user', 'content': 'ping'}], 'Qwen2.5-3B')
        self.assertEqual(prompt, 'user: ping\nassistant:')
        self.assertIn('\nuser:', stop_sequences('Qwen2.5-3B'))


if __name__ == '__main__':
    unittest.main()
