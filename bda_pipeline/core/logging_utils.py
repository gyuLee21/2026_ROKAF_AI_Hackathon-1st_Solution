"""Logging setup for CLI and run archives."""

from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any


OPERATOR_LOG_ATTRIBUTE = "operator_console"


class _ConciseConsoleFilter(logging.Filter):
    """Keep routine diagnostics in the file while showing actionable events."""

    def filter(self, record: logging.LogRecord) -> bool:
        return bool(getattr(record, OPERATOR_LOG_ATTRIBUTE, False)) or record.levelno >= logging.WARNING


class _SingleLineFormatter(logging.Formatter):
    """Avoid dumping tracebacks into the operator console."""

    def formatException(self, exc_info) -> str:  # noqa: N802 - logging API name
        return ""


def log_operator(logger: logging.Logger, message: str, *args: Any, level: int = logging.INFO) -> None:
    """Emit one operator-facing line and retain it in the detailed log."""
    logger.log(level, message, *args, extra={OPERATOR_LOG_ATTRIBUTE: True})


def log_flow(
    logger: logging.Logger,
    stage: str,
    status: str,
    *,
    image_id: str | None = None,
    started_at: str | None = None,
    elapsed_sec: float | None = None,
    **details: Any,
) -> None:
    """Emit one consistent, grep-friendly CLI line for a pipeline stage."""
    fields = [f"stage={stage}", f"status={status}"]
    if image_id:
        fields.append(f"image={image_id}")
    if started_at:
        fields.append(f"started_at={started_at}")
    if elapsed_sec is not None:
        fields.append(f"elapsed={float(elapsed_sec):.3f}s")
    fields.extend(
        f"{key}={value}"
        for key, value in details.items()
        if value is not None
    )
    logger.info("[FLOW] %s", " ".join(fields))


class FlowStage:
    """Log a stage start immediately, then finish/fail with wall and elapsed time."""

    def __init__(
        self,
        logger: logging.Logger,
        stage: str,
        *,
        image_id: str | None = None,
        **details: Any,
    ):
        self.logger = logger
        self.stage = stage
        self.image_id = image_id
        self.started_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
        self._started = time.perf_counter()
        self._finished = False
        log_flow(
            logger,
            stage,
            "start",
            image_id=image_id,
            started_at=self.started_at,
            **details,
        )

    def finish(self, status: str = "done", **details: Any) -> float:
        elapsed = time.perf_counter() - self._started
        if not self._finished:
            self._finished = True
            log_flow(
                self.logger,
                self.stage,
                status,
                image_id=self.image_id,
                started_at=self.started_at,
                elapsed_sec=elapsed,
                **details,
            )
        return elapsed

    def fail(self, error: BaseException | str, **details: Any) -> float:
        return self.finish("failed", error=str(error), **details)


def setup_logging(
    log_path: Path | None = None,
    debug: bool = False,
    concise_console: bool = False,
) -> logging.Logger:
    logger = logging.getLogger("bda_pipeline")
    logger.setLevel(logging.DEBUG if debug else logging.INFO)
    logger.propagate = False
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    stream = logging.StreamHandler()
    stream.setLevel(logging.DEBUG if debug else logging.INFO)
    if concise_console:
        stream.addFilter(_ConciseConsoleFilter())
        stream.setFormatter(_SingleLineFormatter("%(message)s"))
    else:
        stream.setFormatter(formatter)
    logger.addHandler(stream)

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger

