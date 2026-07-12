"""Non-blocking, coalescing Gemini report generation."""

from __future__ import annotations

import copy
import logging
import threading
import time
from dataclasses import dataclass
from queue import Empty, Queue
from typing import Any

from bda_pipeline.reporting.report_service import MissionReportGenerator


@dataclass(frozen=True)
class ReportRequest:
    version: int
    summary: dict[str, Any]
    mission_code: str
    fallback: str


@dataclass(frozen=True)
class ReportResult:
    version: int
    report: str
    error: str | None = None


class AsyncReportCoordinator:
    """Keep one active Gemini call and only the newest pending snapshot."""

    def __init__(
        self,
        generator: MissionReportGenerator,
        logger: logging.Logger | None = None,
    ):
        self.generator = generator
        self.logger = logger or logging.getLogger("bda_pipeline")
        self._condition = threading.Condition()
        self._pending: ReportRequest | None = None
        self._active = False
        self._stopping = False
        self._results: Queue[ReportResult] = Queue()
        self._worker = threading.Thread(
            target=self._run,
            name="gemini-report-worker",
            daemon=True,
        )
        self._worker.start()

    def submit(
        self,
        version: int,
        summary: dict[str, Any],
        mission_code: str,
        fallback: str,
    ) -> None:
        request = ReportRequest(
            version=int(version),
            summary=copy.deepcopy(summary),
            mission_code=str(mission_code),
            fallback=str(fallback),
        )
        with self._condition:
            if self._stopping:
                raise RuntimeError("async report coordinator is closed")
            if self._pending is None or request.version >= self._pending.version:
                self._pending = request
            self._condition.notify_all()

    def poll_results(self) -> list[ReportResult]:
        results: list[ReportResult] = []
        while True:
            try:
                results.append(self._results.get_nowait())
            except Empty:
                return results

    def flush(self, timeout_sec: float) -> bool:
        deadline = time.monotonic() + max(float(timeout_sec), 0.0)
        with self._condition:
            while self._active or self._pending is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(timeout=remaining)
            return True

    def close(self, timeout_sec: float = 0.2) -> bool:
        with self._condition:
            self._stopping = True
            self._pending = None
            self._condition.notify_all()
        self._worker.join(timeout=max(float(timeout_sec), 0.0))
        return not self._worker.is_alive()

    def _run(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._stopping:
                    self._condition.wait()
                if self._stopping and self._pending is None:
                    return
                request = self._pending
                self._pending = None
                self._active = True
            assert request is not None
            error: str | None = None
            try:
                report = self.generator.generate_from_summary(
                    request.summary,
                    request.mission_code,
                    request.fallback,
                )
            except Exception as exc:  # fallback must survive unexpected client failures
                error = str(exc)
                report = request.fallback
                self.logger.exception("async Gemini report failed version=%s", request.version)
            self._results.put(ReportResult(request.version, report, error))
            with self._condition:
                self._active = False
                self._condition.notify_all()
