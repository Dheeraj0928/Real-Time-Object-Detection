"""FPS and latency tracking utilities."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass


@dataclass
class PerformanceMetrics:
    """Container for frame performance metrics."""

    fps: float = 0.0
    latency_ms: float = 0.0
    frame_count: int = 0


class FPSCounter:
    """Rolling FPS counter with latency tracking."""

    def __init__(self, window_size: int = 30) -> None:
        self._window_size = window_size
        self._frame_times: deque[float] = deque(maxlen=window_size)
        self._last_time = time.perf_counter()
        self._frame_count = 0
        self._latency_ms = 0.0

    def tick(self, inference_time_ms: float = 0.0) -> PerformanceMetrics:
        """Record a frame and return current metrics."""
        now = time.perf_counter()
        elapsed = now - self._last_time
        self._last_time = now
        self._frame_times.append(elapsed)
        self._frame_count += 1
        self._latency_ms = inference_time_ms

        if len(self._frame_times) > 0:
            avg_frame_time = sum(self._frame_times) / len(self._frame_times)
            fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0.0
        else:
            fps = 0.0

        return PerformanceMetrics(
            fps=round(fps, 1),
            latency_ms=round(self._latency_ms, 1),
            frame_count=self._frame_count,
        )

    def reset(self) -> None:
        """Reset counter state."""
        self._frame_times.clear()
        self._last_time = time.perf_counter()
        self._frame_count = 0
        self._latency_ms = 0.0
