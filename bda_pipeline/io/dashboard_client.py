"""Dashboard JSON HTTP client."""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

import requests


class DashboardClient:
    def __init__(
        self,
        url: str,
        timeout_sec: int = 10,
        retry_count: int = 3,
        retry_sleep_sec: float = 1.0,
        dry_run: bool = False,
        sent_dir: Path | None = None,
        failed_dir: Path | None = None,
        logger: logging.Logger | None = None,
    ):
        self.url = url
        self.timeout_sec = timeout_sec
        self.retry_count = retry_count
        self.retry_sleep_sec = retry_sleep_sec
        self.dry_run = dry_run
        self.sent_dir = sent_dir
        self.failed_dir = failed_dir
        self.logger = logger or logging.getLogger("bda_pipeline")

    def _copy_result(self, path: Path, ok: bool) -> None:
        dst_dir = self.sent_dir if ok else self.failed_dir
        if dst_dir is None:
            return
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst_dir / path.name)

    def send_json_file(self, path: Path) -> bool:
        if self.dry_run:
            self.logger.info("[dry-run] would send %s to %s", path.name, self.url)
            self._copy_result(path, True)
            return True

        last_error: Exception | None = None
        for attempt in range(1, self.retry_count + 1):
            try:
                with path.open("rb") as f:
                    files = {"file": (path.name, f, "application/json")}
                    response = requests.post(
                        self.url,
                        files=files,
                        timeout=self.timeout_sec,
                    )
                response.raise_for_status()
                self.logger.info("sent %s: %s", path.name, response.status_code)
                self._copy_result(path, True)
                return True
            except Exception as exc:  # requests exposes several transport errors.
                last_error = exc
                self.logger.warning(
                    "send failed for %s attempt %s/%s: %s",
                    path.name,
                    attempt,
                    self.retry_count,
                    exc,
                )
                if attempt < self.retry_count:
                    time.sleep(self.retry_sleep_sec)

        self._copy_result(path, False)
        self.logger.error("failed to send %s: %s", path.name, last_error)
        return False

    def send_json_files(self, paths: list[Path]) -> dict[str, bool]:
        return {path.name: self.send_json_file(path) for path in paths}

