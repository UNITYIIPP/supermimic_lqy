"""Lightweight percentile profiler for the 50 Hz control loop."""

from __future__ import annotations

import time
import os
import threading
from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import datetime
from typing import Deque, Dict, Iterator

import numpy as np


_FILE_LOG_LOCK = threading.Lock()


def _normalize_log_file_path(path: str | None) -> str | None:
    if not path:
        return None
    expanded = os.path.expanduser(str(path))
    if os.path.isabs(expanded):
        return expanded
    return os.path.abspath(expanded)


class ControlLoopProfiler:
    """Accumulate per-segment timings and emit throttled percentile summaries.

    The profiler stores only a bounded window and does not log per tick. This keeps
    overhead low enough for control-loop diagnostics.
    """

    def __init__(
        self,
        enabled: bool = False,
        window_size: int = 500,
        log_interval_s: float = 5.0,
        target_period_ms: float = 20.0,
        log_file_path: str | None = None,
        deadline_metric_names=None,
    ) -> None:
        self.enabled = bool(enabled)
        self.window_size = int(max(10, window_size))
        self.log_interval_s = float(max(0.5, log_interval_s))
        self.target_period_ms = float(target_period_ms)
        self.log_file_path = _normalize_log_file_path(log_file_path)
        self.deadline_metric_names = set(deadline_metric_names or ("work_total",))
        self._timings: Dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )
        self._deadline_misses = 0
        self._last_log_t = time.perf_counter()

    @contextmanager
    def time(self, name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, (time.perf_counter() - t0) * 1000.0)

    def record(self, name: str, ms: float) -> None:
        if not self.enabled:
            return
        self._timings[name].append(float(ms))
        if name in self.deadline_metric_names and ms > self.target_period_ms:
            self._deadline_misses += 1
            self.write_log(
                "WARNING",
                "CONTROL_PROFILER",
                (
                    "[CONTROL_PROFILER_TIMEOUT] "
                    f"segment={name} elapsed_ms={float(ms):.3f} "
                    f"target_ms={self.target_period_ms:.3f}"
                ),
            )

    def maybe_log(self, logger) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        if now - self._last_log_t < self.log_interval_s:
            return
        self._last_log_t = now
        message = self.summary()
        logger.info(message)
        self.write_log("INFO", getattr(logger, "name", "CONTROL_PROFILER"), message)

    def log_warning(self, logger, message: str) -> None:
        logger.warning(message)
        self.write_log("WARNING", getattr(logger, "name", "CONTROL_PROFILER"), message)

    def write_log(self, level: str, logger_name: str, message: str) -> None:
        if not self.log_file_path:
            return
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        text = f"{ts} | {level} | {logger_name} | {message}\n"
        try:
            os.makedirs(os.path.dirname(self.log_file_path), exist_ok=True)
            with _FILE_LOG_LOCK:
                with open(self.log_file_path, "a", encoding="utf-8") as f:
                    f.write(text)
        except OSError:
            return

    def summary(self) -> str:
        lines = [
            "[CONTROL_PROFILER] segment mean p50 p95 p99 max std ms "
            f"deadline_misses={self._deadline_misses}"
        ]
        for name in sorted(self._timings.keys()):
            arr = np.asarray(self._timings[name], dtype=np.float64)
            if arr.size == 0:
                continue
            lines.append(
                f"[CONTROL_PROFILER] {name} "
                f"mean={arr.mean():.3f} "
                f"p50={np.percentile(arr, 50):.3f} "
                f"p95={np.percentile(arr, 95):.3f} "
                f"p99={np.percentile(arr, 99):.3f} "
                f"max={arr.max():.3f} "
                f"std={arr.std():.3f}"
            )
        self._deadline_misses = 0
        return "\n".join(lines)
