"""MLX 硬件加速推理后端：模型加载 + 确定性贪婪流式生成。

采样参数显式传 ``sampler=make_sampler(temp=0.0)``（D4），不依赖版本默认值。
内存熔断由生成主循环检查 ``abort_event`` 后抛 :class:`OverloadAbort`（A3）。
"""

import time

from src.metrics.latency import LatencyTracker
from src.metrics.memory import OverloadAbort


class MLXRunner:
    """封装 MLX 框架的加载与推理接口。"""

    def __init__(self, model_path):
        self.model_path = str(model_path)
        self.model = None
        self.tokenizer = None
        self.load_seconds = None

    def load(self):
        """加载本地模型权重与分词器；返回自身便于链式调用。"""
        from mlx_lm import load

        started = time.perf_counter()
        self.model, self.tokenizer = load(self.model_path)
        self.load_seconds = round(time.perf_counter() - started, 3)
        return self

    def generate(self, prompt, max_tokens, tracker=None, abort_event=None):
        """流式贪婪生成，返回文本与分阶段度量。

        :param tracker: 外部 :class:`LatencyTracker`；缺省新建
        :param abort_event: MemoryTracker 的熔断事件，命中即中断生成
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError('模型未加载，请先调用 load()')

        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=0.0)  # D4：贪婪解码，确定性可复现
        tracker = tracker or LatencyTracker()

        pieces = []
        num_tokens = 0
        prompt_tokens = 0
        finish_reason = None

        tracker.record_start()
        for response in stream_generate(
            self.model,
            self.tokenizer,
            prompt,
            max_tokens=max_tokens,
            sampler=sampler,
        ):
            # 熔断检查在主循环：子线程只置位事件，异常必须在这里抛
            if abort_event is not None and abort_event.is_set():
                raise OverloadAbort('生成期间触发内存熔断，已主动中断（环境内存不足，非模型问题）')
            tracker.record_first_token()
            pieces.append(response.text)
            num_tokens += 1
            prompt_tokens = response.prompt_tokens
            finish_reason = response.finish_reason
        tracker.record_end(num_tokens)

        return {
            'text': ''.join(pieces),
            'generated_tokens': num_tokens,
            'prompt_tokens': prompt_tokens,
            'finish_reason': finish_reason,
            'sampler': {'temp': 0.0, 'top_p': 0.0, 'top_k': 0},
            'ttft_ms': tracker.ttft_ms,
            'decode_tokens_per_s': tracker.decode_tokens_per_s,
            'inference_seconds': tracker.total_s,
        }