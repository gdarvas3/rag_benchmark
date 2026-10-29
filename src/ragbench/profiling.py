"""Resource profiling helpers."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Self

import psutil


class MemorySampler:
    """Samples this process's RSS every ``interval`` seconds.

    ``peak_mb`` is process-wide, so it includes whatever earlier work left resident (models,
    indexes); ``growth_mb`` = peak - RSS at entry is what the measured block itself added.
    """

    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.start_mb = 0.0
        self.peak_mb = 0.0
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        self.peak_mb = max(self.peak_mb, self._proc.memory_info().rss / 2**20)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    @property
    def growth_mb(self) -> float:
        return max(0.0, self.peak_mb - self.start_mb)

    def __enter__(self) -> Self:
        self._sample()
        self.start_mb = self.peak_mb
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()
        self._sample()


def dir_size_bytes(path: Path) -> int:
    path = Path(path)
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
