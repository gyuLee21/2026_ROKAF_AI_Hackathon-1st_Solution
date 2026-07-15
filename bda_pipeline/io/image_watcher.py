"""Stable folder watching and FIFO dispatch for incoming mission images."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full
from typing import Callable

from bda_pipeline.io.image_queue import ImageQueue
from bda_pipeline.io.local_image_source import IMAGE_SUFFIXES
from bda_pipeline.core.logging_utils import log_operator


@dataclass(frozen=True)
class FileSnapshot:
    size: int
    mtime_ns: int


@dataclass
class ImageWatchStats:
    discovered: int = 0
    processed: int = 0
    failed: int = 0


class DirectoryImageWatcher:
    """Poll a folder and emit images only after their file metadata stabilizes."""

    def __init__(
        self,
        directory: Path,
        stable_polls: int = 2,
        ignore_existing_on_start: bool = False,
        logger: logging.Logger | None = None,
    ):
        if stable_polls < 1:
            raise ValueError("stable_polls must be at least 1")
        self.directory = directory
        self.stable_polls = stable_polls
        self.logger = logger or logging.getLogger("bda_pipeline")
        self.directory.mkdir(parents=True, exist_ok=True)
        self._observed: dict[Path, tuple[FileSnapshot, int]] = {}
        self._emitted: set[Path] = set()
        if ignore_existing_on_start:
            self._emitted.update(self._candidate_paths())

    def poll_ready(self) -> list[Path]:
        candidates = self._candidate_paths()
        candidate_set = set(candidates)
        for missing in set(self._observed) - candidate_set:
            self._observed.pop(missing, None)

        ready: list[Path] = []
        for path in candidates:
            if path in self._emitted:
                continue
            try:
                stat = path.stat()
            except OSError as exc:
                self.logger.warning("image stat failed path=%s error=%s", path, exc)
                continue
            if stat.st_size <= 0:
                continue
            snapshot = FileSnapshot(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
            previous = self._observed.get(path)
            stable_count = previous[1] + 1 if previous and previous[0] == snapshot else 1
            self._observed[path] = (snapshot, stable_count)
            if stable_count >= self.stable_polls:
                self._emitted.add(path)
                ready.append(path)

        return sorted(ready, key=self._sort_key)

    def _candidate_paths(self) -> list[Path]:
        try:
            paths = [
                path
                for path in self.directory.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_SUFFIXES
                and not path.name.startswith(".")
            ]
        except OSError as exc:
            self.logger.warning("image inbox scan failed path=%s error=%s", self.directory, exc)
            return []
        return sorted(paths, key=self._sort_key)

    @staticmethod
    def _sort_key(path: Path) -> tuple[int, str]:
        try:
            return path.stat().st_mtime_ns, path.name
        except OSError:
            return 0, path.name


class ImageWatchService:
    """Keep polling in a producer thread while routing images sequentially."""

    def __init__(
        self,
        watcher: DirectoryImageWatcher,
        poll_sec: float = 1.0,
        queue_size: int = 0,
        status_interval_sec: float = 10.0,
        logger: logging.Logger | None = None,
    ):
        if poll_sec <= 0:
            raise ValueError("poll_sec must be greater than 0")
        if queue_size < 0:
            raise ValueError("queue_size must not be negative")
        self.watcher = watcher
        self.poll_sec = poll_sec
        self.queue = ImageQueue(maxsize=queue_size)
        self.status_interval_sec = max(float(status_interval_sec), 0.0)
        self.logger = logger or logging.getLogger("bda_pipeline")

    def run(
        self,
        handler: Callable[[Path], None],
        max_images: int = 0,
        stop_event: threading.Event | None = None,
        idle_handler: Callable[[], None] | None = None,
    ) -> ImageWatchStats:
        stop = stop_event or threading.Event()
        stats = ImageWatchStats()
        last_status = time.monotonic()

        def produce() -> None:
            while not stop.is_set():
                for path in self.watcher.poll_ready():
                    while not stop.is_set():
                        try:
                            self.queue.put(path, timeout=min(self.poll_sec, 0.5))
                            stats.discovered += 1
                            self.logger.info("image queued path=%s queue_size=%s", path, self.queue.qsize())
                            log_operator(
                                self.logger,
                                "[QUEUE] image received | file=%s | waiting=%s",
                                path.name,
                                self.queue.qsize(),
                            )
                            break
                        except Full:
                            self.logger.warning("image queue full; waiting path=%s", path)
                stop.wait(self.poll_sec)

        producer = threading.Thread(target=produce, name="image-folder-watcher", daemon=True)
        producer.start()
        try:
            while not stop.is_set() and (max_images <= 0 or stats.processed + stats.failed < max_images):
                try:
                    path = self.queue.get(timeout=min(self.poll_sec, 0.5))
                except Empty:
                    if idle_handler is not None:
                        try:
                            idle_handler()
                        except Exception:
                            self.logger.exception("image watcher idle handler failed")
                    now = time.monotonic()
                    if self.status_interval_sec and now - last_status >= self.status_interval_sec:
                        self.logger.info(
                            "[LIVE] watching inbox=%s queue=%s discovered=%s processed=%s failed=%s",
                            self.watcher.directory,
                            self.queue.qsize(),
                            stats.discovered,
                            stats.processed,
                            stats.failed,
                        )
                        last_status = now
                    continue
                try:
                    handler(path)
                    stats.processed += 1
                except Exception:
                    stats.failed += 1
                    self.logger.exception("image routing failed path=%s", path)
                finally:
                    self.queue.task_done()
                    if idle_handler is not None:
                        try:
                            idle_handler()
                        except Exception:
                            self.logger.exception("image watcher idle handler failed")
        except KeyboardInterrupt:
            self.logger.info("image watcher interrupted")
        finally:
            stop.set()
            producer.join(timeout=max(1.0, self.poll_sec * 2))

        return stats
