"""Dashboard JSON HTTP client."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import requests

from bda_pipeline.core.logging_utils import log_operator


def _dashboard_rejection_reason(response_text: str) -> str | None:
    try:
        payload = json.loads(response_text)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None

    saved = payload.get("saved")
    saved_payload = saved if isinstance(saved, dict) else {}
    if payload.get("ok") is False or payload.get("ignored") is True or saved_payload.get("ignored") is True:
        return str(
            payload.get("reason")
            or saved_payload.get("reason")
            or payload.get("message")
            or "dashboard rejected or ignored the payload"
        )
    return None


def resolve_dashboard_json_url(url_template: str, mission_code: str) -> str:
    """Resolve the official per-mission POST endpoint without changing the UI URL."""
    return str(url_template).replace("<MISSION_CODE>", mission_code).replace(
        "{mission_code}", mission_code
    )


class DashboardClient:
    def __init__(
        self,
        url: str,
        timeout_sec: int = 10,
        retry_count: int = 3,
        retry_sleep_sec: float = 1.0,
        multipart_field: str = "file",
        dry_run: bool = False,
        sent_dir: Path | None = None,
        failed_dir: Path | None = None,
        logger: logging.Logger | None = None,
    ):
        self.url = url
        self.timeout_sec = timeout_sec
        self.retry_count = retry_count
        self.retry_sleep_sec = retry_sleep_sec
        self.multipart_field = multipart_field
        self.dry_run = dry_run
        self.sent_dir = sent_dir
        self.failed_dir = failed_dir
        self.logger = logger or logging.getLogger("bda_pipeline")

    def _write_result(self, filename: str, content: bytes, ok: bool) -> None:
        dst_dir = self.sent_dir if ok else self.failed_dir
        if dst_dir is None:
            return
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / filename
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        tmp.write_bytes(content)
        os.replace(tmp, dst)

    def send_json_file(self, path: Path) -> bool:
        return self.send_json_bytes(path.name, path.read_bytes())

    def send_json_bytes(self, filename: str, content: bytes) -> bool:
        if self.dry_run:
            self.logger.info("[dry-run] would send %s to %s", filename, self.url)
            return True

        last_error: Exception | None = None
        for attempt in range(1, self.retry_count + 1):
            try:
                files = {self.multipart_field: (filename, content, "application/json")}
                response = requests.post(
                    self.url,
                    files=files,
                    timeout=self.timeout_sec,
                )
                response.raise_for_status()
                full_response_text = str(getattr(response, "text", ""))
                rejection_reason = _dashboard_rejection_reason(full_response_text)
                if rejection_reason is not None:
                    raise RuntimeError(f"dashboard ignored or rejected {filename}: {rejection_reason}")
                response_text = full_response_text[:500]
                self.logger.info(
                    "sent %s: status=%s response=%s",
                    filename,
                    response.status_code,
                    response_text,
                )
                log_operator(
                    self.logger,
                    "[SEND] %s accepted | HTTP %s",
                    filename,
                    response.status_code,
                )
                self._write_result(filename, content, True)
                return True
            except Exception as exc:  # requests exposes several transport errors.
                last_error = exc
                self.logger.info(
                    "send failed for %s attempt %s/%s: %s",
                    filename,
                    attempt,
                    self.retry_count,
                    exc,
                )
                if attempt < self.retry_count:
                    time.sleep(self.retry_sleep_sec)

        self._write_result(filename, content, False)
        self.logger.info("failed to send %s detail=%s", filename, last_error)
        self.logger.warning(
            "[SEND] %s failed after %s attempts; continuing",
            filename,
            self.retry_count,
        )
        return False

    def send_json_files(self, paths: list[Path]) -> dict[str, bool]:
        return {path.name: self.send_json_file(path) for path in paths}
