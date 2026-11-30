"""双口径内存监控：进程 RSS（psutil 轮询）+ 框架原生峰值显存（mlx.core）。

口径（A1，写死如下，报告中原样打印）::

    保守可用内存 = psutil.virtual_memory().available - SAFETY_RESERVE_BYTES(800MB)

依据：macOS 上 ``available`` 已剔除 wired + active，只计 free/inactive/speculative 等
可回收页；再预留 800MB 给同机其他进程与内核抖动，避免把余量吃到 0。已换出的 swap
页不占物理内存，故不在本式内重复扣减，swap 已用量单列为预检门槛（见下）。

熔断判据（spec §4 / D2）：运行期 swap 净增量 > 512MB 立即置位 ``abort_event``，
由生成主循环（``src/quant/mlx_runner.py``）检查后抛 :class:`OverloadAbort`——子线程
只置位、不抛异常（子线程异常冒泡不到主线程）。
"""

import threading
from dataclasses import asdict, dataclass
from typing import Optional

import psutil

SAMPLE_INTERVAL_S = 0.01  # 10ms 采样，远小于单步 decode 耗时可捕获突发分配

PREFLIGHT_MAX_SWAP_USED_BYTES = int(2.2 * 1024**3)
PREFLIGHT_MIN_CONSERVATIVE_AVAIL_BYTES = int(3.5 * 1024**3)
SAFETY_RESERVE_BYTES = 800 * 1024**2
RUNTIME_MAX_SWAP_DELTA_BYTES = 512 * 1024**2


PREFLIGHT_HINT = (
    '（若刚跑过一轮：macOS 会保留约 3GB 模型文件缓存，待其回收或关闭同机其他重任务后重跑；'
    '不得为此下调阈值）'
)


class OverloadAbort(MemoryError):
    """运行期内存熔断：由主循环检查 abort_event 后抛出，中断生成。"""


@dataclass
class MemoryStats:
    """一次测量周期的双口径内存汇总（单位均为 MB）。"""

    baseline_rss_mb: float
    peak_rss_mb: float
    rss_delta_mb: float
    peak_metal_mb: Optional[float]
    swap_used_base_mb: float
    swap_used_peak_mb: float
    swap_delta_mb: float
    conservative_avail_mb: float  # 预检时刻值（放行决策依据）
    conservative_avail_after_mb: float  # 退出时刻值（反映本次压力）

    def as_dict(self):
        return asdict(self)


def get_current_rss():
    """返回当前进程的 RSS (驻留集大小) 内存使用量，字节。"""
    return psutil.Process().memory_info().rss


def conservative_available_bytes():
    """保守可用内存：系统可回收页估计再扣 800MB 预留（口径见模块 docstring）。"""
    return max(0, psutil.virtual_memory().available - SAFETY_RESERVE_BYTES)


def _mlx_core():
    """惰性加载 mlx.core；未装后端时返回 None，框架口径指标留空。"""
    try:
        import mlx.core as mx
    except ImportError:
        return None
    return mx


class MemoryTracker:
    """上下文管理器：进入时预检 + 起采样线程，退出时汇总双口径峰值。

    用法::

        with MemoryTracker() as mem:
            ...
            if mem.abort_event.is_set(): ...
        print(mem.stats)
    """

    def __init__(self, interval=SAMPLE_INTERVAL_S):
        self.interval = interval
        self.abort_event = threading.Event()
        self.abort_reason = None
        self.stats = None
        self._stop_event = threading.Event()
        self._thread = None
        self._proc = psutil.Process()
        self.baseline_rss = 0
        self.peak_rss = 0
        self.swap_base = 0
        self.swap_peak = 0
        self.preflight_info = {}

    # -- 预检 ---------------------------------------------------------
    def preflight(self):
        """开跑前预检；不满足则抛 MemoryError，绝不降级硬跑。"""
        swap_used = psutil.swap_memory().used
        avail = conservative_available_bytes()
        if swap_used > PREFLIGHT_MAX_SWAP_USED_BYTES:
            raise MemoryError(
                f'Swap 已用 {swap_used / 1024**2:.0f}MB > 预检上限 '
                f'{PREFLIGHT_MAX_SWAP_USED_BYTES / 1024**2:.0f}MB' + PREFLIGHT_HINT
            )
        if avail < PREFLIGHT_MIN_CONSERVATIVE_AVAIL_BYTES:
            raise MemoryError(
                f'保守可用内存 {avail / 1024**2:.0f}MB < 预检下限 '
                f'{PREFLIGHT_MIN_CONSERVATIVE_AVAIL_BYTES / 1024**2:.0f}MB' + PREFLIGHT_HINT
            )
        return {
            'swap_used_mb': round(swap_used / 1024**2, 1),
            'conservative_avail_mb': round(avail / 1024**2, 1),
        }

    # -- 采样线程 -----------------------------------------------------
    def _monitor(self):
        while not self._stop_event.is_set():
            self.peak_rss = max(self.peak_rss, self._proc.memory_info().rss)
            swap_used = psutil.swap_memory().used
            self.swap_peak = max(self.swap_peak, swap_used)
            if swap_used - self.swap_base > RUNTIME_MAX_SWAP_DELTA_BYTES:
                if not self.abort_event.is_set():
                    self.abort_reason = (
                        f'运行期系统 Swap 净增 {(swap_used - self.swap_base) / 1024**2:.0f}MB '
                        f'> 熔断阈值 {RUNTIME_MAX_SWAP_DELTA_BYTES / 1024**2:.0f}MB（全系统口径）'
                    )
                    self.abort_event.set()
                self._stop_event.wait(self.interval)
                continue
            self._stop_event.wait(self.interval)

    # -- 上下文 -------------------------------------------------------
    def __enter__(self):
        self.preflight_info = self.preflight()
        self.baseline_rss = get_current_rss()
        self.peak_rss = self.baseline_rss
        self.swap_base = psutil.swap_memory().used
        self.swap_peak = self.swap_base
        mx = _mlx_core()
        if mx is not None:
            mx.reset_peak_memory()  # 框架峰值从进入点开始计，含权重载入
        self._thread = threading.Thread(target=self._monitor, name='mem-monitor', daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        mx = _mlx_core()
        peak_metal = None
        if mx is not None:
            peak_metal = round(mx.get_peak_memory() / 1024**2, 1)
        self.stats = MemoryStats(
            baseline_rss_mb=round(self.baseline_rss / 1024**2, 1),
            peak_rss_mb=round(self.peak_rss / 1024**2, 1),
            rss_delta_mb=round((self.peak_rss - self.baseline_rss) / 1024**2, 1),
            peak_metal_mb=peak_metal,
            swap_used_base_mb=round(self.swap_base / 1024**2, 1),
            swap_used_peak_mb=round(self.swap_peak / 1024**2, 1),
            swap_delta_mb=round((self.swap_peak - self.swap_base) / 1024**2, 1),
            conservative_avail_mb=self.preflight_info['conservative_avail_mb'],
            conservative_avail_after_mb=round(conservative_available_bytes() / 1024**2, 1),
        )
        return False