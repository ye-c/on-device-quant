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
import gc
import importlib.util
import json
import re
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

    def test_lock_released_when_client_disconnects_during_stream(self):
        # 客户端在流式传输中途断连（http.disconnect）：互斥锁必须归还，否则后续全 503
        scope = {
            'type': 'http',
            'asgi': {'version': '3.0', 'spec_version': '2.3'},
            'http_version': '1.1',
            'method': 'POST',
            'scheme': 'http',
            'path': '/v1/chat/completions',
            'raw_path': b'/v1/chat/completions',
            'query_string': b'',
            'root_path': '',
            'headers': [(k.lower().encode(), v.encode()) for k, v in AUTH.items()],
            'client': ('127.0.0.1', 54321),
            'server': ('127.0.0.1', 18080),
        }
        body = json.dumps({
            'model': 'Q4_K_M',
            'stream': True,
            'messages': [{'role': 'user', 'content': 'hi'}],
        }).encode()
        queue = [{'type': 'http.request', 'body': body, 'more_body': False}]

        async def receive():
            if queue:
                return queue.pop(0)
            return {'type': 'http.disconnect'}

        async def send(message):
            pass

        asyncio.run(self.app(scope, receive, send))
        self.assertFalse(self.manager._lock.locked(), 'client disconnect leaked the lock')

        # 锁已归还：下一请求正常 200
        status, _ = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={'model': 'Q4_K_M', 'messages': [{'role': 'user', 'content': 'hi'}]},
        )
        self.assertEqual(status, 200)

    def test_lease_del_releases_lock_safety_net(self):
        # 验证 Lease.__del__ 作为最终兜底能在对象被回收时幂等释放锁
        lease = self.manager.acquire('Qwen2.5-3B-Instruct-Q4_K_M')
        self.assertTrue(self.manager._lock.locked())
        del lease
        gc.collect()
        self.assertFalse(self.manager._lock.locked(), 'Lease.__del__ failed to release lock')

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

    def test_non_stream_tool_calls_extracted(self):
        tool_reply = '<tool_call>\n{"name": "get_current_weather", "arguments": {"location": "Beijing"}}\n</tool_call>'
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].reply = tool_reply
        tools = [
            {
                'type': 'function',
                'function': {
                    'name': 'get_current_weather',
                    'description': '获取天气',
                    'parameters': {
                        'type': 'object',
                        'properties': {'location': {'type': 'string'}},
                    },
                },
            }
        ]
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={
                'model': 'Q4_K_M',
                'messages': [{'role': 'user', 'content': '北京天气'}],
                'tools': tools,
            },
        )
        self.assertEqual(status, 200)
        data = json.loads(raw)
        choice = data['choices'][0]
        self.assertEqual(choice['finish_reason'], 'tool_calls')
        self.assertIsNone(choice['message']['content'])
        self.assertIn('tool_calls', choice['message'])
        tcs = choice['message']['tool_calls']
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0]['index'], 0)
        self.assertTrue(re.match(r'^call_[0-9a-f]{8}$', tcs[0]['id']))
        self.assertEqual(tcs[0]['type'], 'function')
        self.assertEqual(tcs[0]['function']['name'], 'get_current_weather')
        self.assertEqual(json.loads(tcs[0]['function']['arguments']), {'location': 'Beijing'})

    def test_non_stream_tool_calls_with_preceding_text(self):
        tool_reply = '为您查询北京天气：\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Beijing"}}\n</tool_call>'
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].reply = tool_reply
        tools = [{'type': 'function', 'function': {'name': 'get_weather'}}]
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={
                'model': 'Q4_K_M',
                'messages': [{'role': 'user', 'content': 'hi'}],
                'tools': tools,
            },
        )
        self.assertEqual(status, 200)
        choice = json.loads(raw)['choices'][0]
        self.assertEqual(choice['finish_reason'], 'tool_calls')
        self.assertEqual(choice['message']['content'], '为您查询北京天气：')
        self.assertEqual(len(choice['message']['tool_calls']), 1)

    def test_non_stream_tool_calls_disabled_when_no_tools_or_choice_none(self):
        tool_reply = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Beijing"}}\n</tool_call>'
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].reply = tool_reply
        tools = [{'type': 'function', 'function': {'name': 'get_weather'}}]

        # 1. 未声明 tools -> 原样返回普通文本
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={'model': 'Q4_K_M', 'messages': [{'role': 'user', 'content': 'hi'}]},
        )
        self.assertEqual(status, 200)
        choice = json.loads(raw)['choices'][0]
        self.assertEqual(choice['finish_reason'], 'stop')
        self.assertEqual(choice['message']['content'], tool_reply)
        self.assertNotIn('tool_calls', choice['message'])

        # 2. tool_choice="none" -> 禁用解析
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={
                'model': 'Q4_K_M',
                'messages': [{'role': 'user', 'content': 'hi'}],
                'tools': tools,
                'tool_choice': 'none',
            },
        )
        self.assertEqual(status, 200)
        choice = json.loads(raw)['choices'][0]
        self.assertEqual(choice['finish_reason'], 'stop')
        self.assertEqual(choice['message']['content'], tool_reply)
        self.assertNotIn('tool_calls', choice['message'])

    def test_non_stream_malformed_tool_call_fallback(self):
        malformed = '<tool_call>\n{"name": "bad", "arguments": malformed\n</tool_call>'
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].reply = malformed
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={
                'model': 'Q4_K_M',
                'messages': [{'role': 'user', 'content': 'hi'}],
                'tools': [{'type': 'function', 'function': {'name': 'bad'}}],
            },
        )
        self.assertEqual(status, 200)
        choice = json.loads(raw)['choices'][0]
        self.assertEqual(choice['finish_reason'], 'stop')
        self.assertEqual(choice['message']['content'], malformed)
        self.assertNotIn('tool_calls', choice['message'])

    def test_non_stream_mixed_valid_and_invalid_tool_calls(self):
        mixed = 'head<tool_call>bad json</tool_call>mid<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>tail'
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].reply = mixed
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={
                'model': 'Q4_K_M',
                'messages': [{'role': 'user', 'content': 'hi'}],
                'tools': [{'type': 'function', 'function': {'name': 'f'}}],
            },
        )
        self.assertEqual(status, 200)
        choice = json.loads(raw)['choices'][0]
        self.assertEqual(choice['finish_reason'], 'tool_calls')
        self.assertEqual(choice['message']['content'], 'head<tool_call>bad json</tool_call>midtail')
        self.assertEqual(len(choice['message']['tool_calls']), 1)
        self.assertEqual(choice['message']['tool_calls'][0]['index'], 0)
        self.assertEqual(choice['message']['tool_calls'][0]['function']['name'], 'f')

    def test_stream_tool_calls_incremental_delta(self):
        pieces = [
            '好的，正在检索。\n<tool',
            '_call>\n{"name": "search", "arguments": {"query": "py',
            'thon", "limit": 10}}</tool_call>',
        ]
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].pieces = pieces
        tools = [{'type': 'function', 'function': {'name': 'search'}}]
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={
                'model': 'Q4_K_M',
                'stream': True,
                'messages': [{'role': 'user', 'content': 'hi'}],
                'tools': tools,
            },
        )
        self.assertEqual(status, 200)
        payloads = parse_sse(raw)
        self.assertEqual(payloads[-1], '[DONE]')
        tail = payloads[-2]
        self.assertEqual(tail['choices'][0]['finish_reason'], 'tool_calls')

        # 检查首包内容流出
        contents = [
            p['choices'][0]['delta'].get('content')
            for p in payloads[:-2]
            if p['choices'][0]['delta'].get('content')
        ]
        self.assertEqual(''.join(contents), '好的，正在检索。\n')

        # 收集 tool_calls delta
        tc_deltas = [
            p['choices'][0]['delta']['tool_calls'][0]
            for p in payloads[:-2]
            if 'tool_calls' in p['choices'][0]['delta']
        ]
        # 首个 tool_calls 块需含 name, id 与 index=0
        first_tc = tc_deltas[0]
        self.assertEqual(first_tc['index'], 0)
        self.assertEqual(first_tc['function']['name'], 'search')
        call_id = first_tc['id']
        self.assertTrue(re.match(r'^call_[0-9a-f]{8}$', call_id))

        # 收集 arguments 差量
        arg_diffs = [
            tc['function']['arguments']
            for tc in tc_deltas
            if 'arguments' in tc.get('function', {})
        ]
        full_args = ''.join(arg_diffs)
        self.assertEqual(json.loads(full_args), {'query': 'python', 'limit': 10})

    def test_stream_multiple_tool_calls(self):
        pieces = [
            '<tool_call>\n{"name": "f1", "arguments": {"a": 1}}</tool_call>\n',
            '<tool_call>\n{"name": "f2", "arguments": {"b": 2}}</tool_call>',
        ]
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].pieces = pieces
        tools = [
            {'type': 'function', 'function': {'name': 'f1'}},
            {'type': 'function', 'function': {'name': 'f2'}},
        ]
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={
                'model': 'Q4_K_M',
                'stream': True,
                'messages': [{'role': 'user', 'content': 'hi'}],
                'tools': tools,
            },
        )
        self.assertEqual(status, 200)
        payloads = parse_sse(raw)
        tail = payloads[-2]
        self.assertEqual(tail['choices'][0]['finish_reason'], 'tool_calls')

        indices = set()
        ids = {}
        args_by_idx = {0: [], 1: []}
        for p in payloads[:-2]:
            if 'tool_calls' in p['choices'][0]['delta']:
                tc = p['choices'][0]['delta']['tool_calls'][0]
                idx = tc['index']
                indices.add(idx)
                if 'id' in tc:
                    ids[idx] = tc['id']
                if 'arguments' in tc.get('function', {}):
                    args_by_idx[idx].append(tc['function']['arguments'])

        self.assertEqual(indices, {0, 1})
        self.assertNotEqual(ids[0], ids[1])
        self.assertTrue(re.match(r'^call_[0-9a-f]{8}$', ids[0]))
        self.assertTrue(re.match(r'^call_[0-9a-f]{8}$', ids[1]))
        self.assertEqual(json.loads(''.join(args_by_idx[0])), {'a': 1})
        self.assertEqual(json.loads(''.join(args_by_idx[1])), {'b': 2})

    def test_stream_tool_calls_disabled_without_tools(self):
        pieces = ['<tool_call>\n{"name": "f1"}\n</tool_call>']
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].pieces = pieces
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
        tail = payloads[-2]
        self.assertEqual(tail['choices'][0]['finish_reason'], 'stop')
        contents = [
            p['choices'][0]['delta'].get('content')
            for p in payloads[:-2]
            if p['choices'][0]['delta'].get('content')
        ]
        self.assertEqual(''.join(contents), pieces[0])

    def test_stream_tool_call_truncated_length(self):
        pieces = ['<tool_call>\n{"name": "search", "arguments": {"q": "unclosed']
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].pieces = pieces
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].piece_finish = 'length'
        tools = [{'type': 'function', 'function': {'name': 'search'}}]
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={
                'model': 'Q4_K_M',
                'stream': True,
                'messages': [{'role': 'user', 'content': 'hi'}],
                'tools': tools,
            },
        )
        self.assertEqual(status, 200)
        payloads = parse_sse(raw)
        tail = payloads[-2]
        self.assertEqual(tail['choices'][0]['finish_reason'], 'length')

    def test_stream_tool_call_unclosed_fallback_content(self):
        pieces = ['<tool_call>not a json']
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].pieces = pieces
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].piece_finish = 'stop'
        tools = [{'type': 'function', 'function': {'name': 'search'}}]
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={
                'model': 'Q4_K_M',
                'stream': True,
                'messages': [{'role': 'user', 'content': 'hi'}],
                'tools': tools,
            },
        )
        self.assertEqual(status, 200)
        payloads = parse_sse(raw)
        tail = payloads[-2]
        self.assertEqual(tail['choices'][0]['finish_reason'], 'stop')
        contents = [
            p['choices'][0]['delta'].get('content')
            for p in payloads[:-2]
            if p['choices'][0]['delta'].get('content')
        ]
        self.assertEqual(''.join(contents), '<tool_call>not a json')

    def test_stream_tool_call_illegal_close_fallback_stop(self):
        # R1: 闭合标签到达但括号未配平时判定为非法闭合，按 D3 冲刷缓冲原文为 delta.content 并置 finish_reason='stop'
        pieces = ['<tool_call>\n{"name": "f", "arguments": {"a": 1</tool_call>']
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].pieces = pieces
        self.instances['Qwen2.5-3B-Instruct-Q4_K_M'].piece_finish = 'stop'
        tools = [{'type': 'function', 'function': {'name': 'f'}}]
        status, raw = asgi_request(
            self.app,
            'POST',
            '/v1/chat/completions',
            headers=AUTH,
            payload={
                'model': 'Q4_K_M',
                'stream': True,
                'messages': [{'role': 'user', 'content': 'hi'}],
                'tools': tools,
            },
        )
        self.assertEqual(status, 200)
        payloads = parse_sse(raw)
        tail = payloads[-2]
        self.assertEqual(tail['choices'][0]['finish_reason'], 'stop')
        contents = [
            p['choices'][0]['delta'].get('content')
            for p in payloads[:-2]
            if p['choices'][0]['delta'].get('content')
        ]
        self.assertEqual(''.join(contents), '<tool_call>\n{"name": "f", "arguments": {"a": 1</tool_call>')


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

    def test_tools_prompt_injection(self):
        tools = [
            {
                'type': 'function',
                'function': {
                    'name': 'get_current_weather',
                    'description': '获取当地天气',
                    'parameters': {
                        'type': 'object',
                        'properties': {'location': {'type': 'string'}},
                    },
                },
            }
        ]
        # 1. 存在 system 消息时
        prompt_with_sys = build_prompt(
            [
                {'role': 'system', 'content': '你是一个专业助手'},
                {'role': 'user', 'content': '北京天气？'},
            ],
            'Qwen2.5-3B-Instruct-Q4_K_M',
            tools=tools,
        )
        self.assertIn('# Tools', prompt_with_sys)
        self.assertIn('<tools>\n', prompt_with_sys)
        self.assertIn('获取当地天气', prompt_with_sys)
        self.assertIn('<tool_call>', prompt_with_sys)
        self.assertIn('你是一个专业助手\n\n# Tools', prompt_with_sys)
        # 验证单收尾（杜绝双 <|im_end|>）
        sys_block = prompt_with_sys.split('<|im_start|>user')[0]
        self.assertEqual(sys_block.count('<|im_end|>'), 1)
        self.assertNotIn('<|im_end|><|im_end|>', prompt_with_sys)

        # 2. 不存在 system 消息时，回退默认助手语句
        prompt_no_sys = build_prompt(
            [{'role': 'user', 'content': '北京天气？'}],
            'Qwen2.5-3B-Instruct-Q4_K_M',
            tools=tools,
        )
        self.assertIn('You are Qwen, created by Alibaba Cloud. You are a helpful assistant.\n\n# Tools', prompt_no_sys)

    def test_tools_prompt_tool_choice_none(self):
        tools = [{'type': 'function', 'function': {'name': 'test'}}]
        prompt = build_prompt(
            [{'role': 'user', 'content': 'hi'}],
            'Qwen2.5-3B-Instruct-Q4_K_M',
            tools=tools,
            tool_choice='none',
        )
        self.assertNotIn('# Tools', prompt)
        self.assertNotIn('<tools>', prompt)

    def test_tools_prompt_base_model_no_tools(self):
        tools = [{'type': 'function', 'function': {'name': 'test'}}]
        prompt = build_prompt(
            [{'role': 'user', 'content': 'hi'}],
            'Qwen2.5-3B',
            tools=tools,
        )
        self.assertNotIn('# Tools', prompt)
        self.assertEqual(prompt, 'user: hi\nassistant:')

    def test_tools_prompt_history_tool_response_aggregation(self):
        messages = [
            {'role': 'user', 'content': '查两个地方天气'},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': '北京: 晴'},
            {'role': 'tool', 'tool_call_id': 'c2', 'content': '上海: 雨'},
        ]
        prompt = build_prompt(messages, 'Qwen2.5-3B-Instruct-Q4_K_M')
        expected = (
            '<|im_start|>user\n'
            '<tool_response>\n北京: 晴\n</tool_response>\n'
            '<tool_response>\n上海: 雨\n</tool_response>'
            '<|im_end|>\n'
        )
        self.assertIn(expected, prompt)

    def test_tools_prompt_history_assistant_tool_calls(self):
        # 1. 携带 content 与 tool_calls
        messages = [
            {'role': 'user', 'content': '查天气'},
            {
                'role': 'assistant',
                'content': '马上查询：',
                'tool_calls': [
                    {
                        'id': 'call_1',
                        'type': 'function',
                        'function': {'name': 'get_weather', 'arguments': '{"loc": "BJ"}'},
                    }
                ],
            },
        ]
        prompt = build_prompt(messages, 'Qwen2.5-3B-Instruct-Q4_K_M')
        expected = (
            '<|im_start|>assistant\n'
            '马上查询：\n'
            '<tool_call>\n{"name": "get_weather", "arguments": {"loc": "BJ"}}\n</tool_call>'
            '<|im_end|>\n'
        )
        self.assertIn(expected, prompt)

        # 2. content 为空，仅 tool_calls
        messages_no_content = [
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [
                    {
                        'id': 'call_1',
                        'type': 'function',
                        'function': {'name': 'get_weather', 'arguments': {'loc': 'SH'}},
                    }
                ],
            }
        ]
        prompt_nc = build_prompt(messages_no_content, 'Qwen2.5-3B-Instruct-Q4_K_M')
        expected_nc = (
            '<|im_start|>assistant\n'
            '<tool_call>\n{"name": "get_weather", "arguments": {"loc": "SH"}}\n</tool_call>'
            '<|im_end|>\n'
        )
        self.assertIn(expected_nc, prompt_nc)

    def test_tools_prompt_history_arguments_deserialization_and_fallback(self):
        # 容错：非法 JSON 字符串降级原样字符串，不崩溃
        messages = [
            {
                'role': 'assistant',
                'tool_calls': [
                    {
                        'function': {'name': 'broken', 'arguments': 'invalid json {'},
                    }
                ],
            }
        ]
        prompt = build_prompt(messages, 'Qwen2.5-3B-Instruct-Q4_K_M')
        self.assertIn('"arguments": "invalid json {"', prompt)


if __name__ == '__main__':
    unittest.main()
