"""Priority background dispatcher for dashboard JSON uploads."""

from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from bda_pipeline.io.dashboard_client import DashboardClient


JSON_PRIORITY = {
    "crater_detect.json": 10,
    "crater_count.json": 11,
    "runway_status.json": 12,
    "facility_status.json": 20,
    "uxo_detect.json": 30,
    "uxo_count.json": 31,
    "report.json": 50,
}


@dataclass(order=True)
class _UploadTask:
    priority: int
    sequence: int
    filename: str = field(compare=False)
    content: bytes = field(compare=False)
    callback: Callable[[bool], None] | None = field(compare=False, default=None)
    stop: bool = field(compare=False, default=False)


class AsyncDashboardDispatcher:
    """Upload immutable JSON snapshots without blocking image inference."""

    def __init__(self, dashboard: DashboardClient, logger: logging.Logger | None = None):
        self.dashboard = dashboard
        self.logger = logger or logging.getLogger("bda_pipeline")
        self._queue: queue.PriorityQueue[_UploadTask] = queue.PriorityQueue()
        self._sequence = itertools.count()
        self._closed = False
        self._thread = threading.Thread(
            target=self._run,
            name="dashboard-json-sender",
            daemon=True,
        )
        self._thread.start()

    def submit(self, path: Path, callback: Callable[[bool], None] | None = None) -> None:
        if self._closed:
            raise RuntimeError("dashboard dispatcher is closed")
        task = _UploadTask(
            priority=JSON_PRIORITY.get(path.name, 40),
            sequence=next(self._sequence),
            filename=path.name,
            content=path.read_bytes(),
            callback=callback,
        )
        self._queue.put(task)
        self.logger.info("queued JSON upload name=%s queue_size=%s", path.name, self._queue.qsize())

    def flush(self, timeout_sec: float) -> bool:
        deadline = time.monotonic() + max(float(timeout_sec), 0.0)
        while time.monotonic() <= deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.02)
        self.logger.warning(
            "dashboard upload flush deadline reached pending=%s",
            self._queue.unfinished_tasks,
        )
        return False

    def close(self, wait_timeout_sec: float = 0.2) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(
            _UploadTask(
                priority=999,
                sequence=next(self._sequence),
                filename="",
                content=b"",
                stop=True,
            )
        )
        self._thread.join(timeout=max(float(wait_timeout_sec), 0.0))

    def _run(self) -> None:
        while True:
            task = self._queue.get()
            try:
                if task.stop:
                    return
                ok = self.dashboard.send_json_bytes(task.filename, task.content)
                if task.callback is not None:
                    task.callback(ok)
            except Exception:
                self.logger.exception("dashboard upload worker failed name=%s", task.filename)
                if task.callback is not None:
                    task.callback(False)
            finally:
                self._queue.task_done()
