"""Thread-safe queue used between image receivers and mission routing."""

from __future__ import annotations

from pathlib import Path
from queue import Queue


class ImageQueue:
    def __init__(self, maxsize: int = 0):
        self._queue: Queue[Path] = Queue(maxsize=maxsize)

    def put(self, path: Path, timeout: float | None = None) -> None:
        self._queue.put(path, timeout=timeout)

    def get(self, timeout: float | None = None) -> Path:
        return self._queue.get(timeout=timeout)

    def task_done(self) -> None:
        self._queue.task_done()

    def empty(self) -> bool:
        return self._queue.empty()

    def qsize(self) -> int:
        return self._queue.qsize()
