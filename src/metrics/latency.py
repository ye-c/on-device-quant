"""延迟度量：TTFT（含 Prefill）与纯 Decode 吞吐（D3 口径）。

- TTFT = 首个 token 产出时刻 - 推理开始时刻（含完整 prefill 开销）
- Decode 吞吐 = (总生成 token 数 - 1) / (生成结束时刻 - 首个 token 时刻)
  分母严格剔除 prefill 与模型载入时间。
"""

import time


class LatencyTracker:
    """追踪 Time-To-First-Token (TTFT) 和后续 Decode 延迟。"""

    def __init__(self):
        self._start = None
        self._first_token = None
        self._end = None
        self.total_tokens = 0

    def record_start(self):
        """标记推理开始（prefill 起点）。"""
        self._start = time.perf_counter()

    def record_first_token(self):
        """锁定首 token 时刻；重复调用只认第一次。"""
        if self._first_token is None:
            self._first_token = time.perf_counter()

    def record_end(self, total_tokens):
        """标记生成结束并记录总生成 token 数。"""
        self._end = time.perf_counter()
        self.total_tokens = total_tokens

    @property
    def ttft_ms(self):
        """首 token 延迟，毫秒；未产出首 token 时返回 None。"""
        if self._start is None or self._first_token is None:
            return None
        return round((self._first_token - self._start) * 1000, 2)

    @property
    def total_s(self):
        """端到端推理耗时，秒。"""
        if self._start is None or self._end is None:
            return None
        return round(self._end - self._start, 4)

    @property
    def decode_tokens_per_s(self):
        """纯解码吞吐率 (tokens/s)；token 数不足 2 时无解码阶段可测。"""
        if self._first_token is None or self._end is None or self.total_tokens < 2:
            return None
        elapsed = self._end - self._first_token
        if elapsed <= 0:
            return None
        return round((self.total_tokens - 1) / elapsed, 2)