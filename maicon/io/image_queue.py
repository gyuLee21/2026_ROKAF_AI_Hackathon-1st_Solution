"""Small queue wrapper for future threaded receivers."""

from __future__ import annotations

from pathlib import Path
from queue import Queue


class ImageQueue:
    def __init__(self):
        self._queue: Queue[Path] = Queue()

    def put(self, path: Path) -> None:
        self._queue.put(path)

    def get(self, timeout: float | None = None) -> Path:
        return self._queue.get(timeout=timeout)

    def empty(self) -> bool:
        return self._queue.empty()

