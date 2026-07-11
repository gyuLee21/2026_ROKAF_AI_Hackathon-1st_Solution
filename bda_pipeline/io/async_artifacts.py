"""Background writer for non-scoring mission artifacts."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class _ArtifactTask:
    name: str
    callback: Callable[..., Any] | None
    args: tuple[Any, ...]
    stop: bool = False


class AsyncArtifactWriter:
    """Move file copies and image encoding off the image-processing path."""

    def __init__(self, logger: logging.Logger | None = None):
        self.logger = logger or logging.getLogger("bda_pipeline")
        self._queue: queue.Queue[_ArtifactTask] = queue.Queue()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="mission-artifact-writer", daemon=True)
        self._thread.start()

    def submit(self, name: str, callback: Callable[..., Any], *args: Any) -> None:
        if self._closed:
            raise RuntimeError("artifact writer is closed")
        self._queue.put(_ArtifactTask(name=name, callback=callback, args=args))

    def submit_copy(self, source: Path, destination: Path) -> None:
        def copy_file(src: Path, dst: Path) -> None:
            import shutil

            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        self.submit(f"copy:{source.name}", copy_file, source, destination)

    def flush(self, timeout_sec: float) -> bool:
        deadline = time.monotonic() + max(float(timeout_sec), 0.0)
        while time.monotonic() <= deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.01)
        self.logger.warning("artifact flush deadline reached pending=%s", self._queue.unfinished_tasks)
        return False

    def close(self, timeout_sec: float = 1.0) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(_ArtifactTask(name="stop", callback=None, args=(), stop=True))
        self._thread.join(timeout=max(float(timeout_sec), 0.0))

    def _run(self) -> None:
        while True:
            task = self._queue.get()
            try:
                if task.stop:
                    return
                assert task.callback is not None
                task.callback(*task.args)
            except Exception:
                self.logger.exception("artifact write failed task=%s", task.name)
            finally:
                self._queue.task_done()
