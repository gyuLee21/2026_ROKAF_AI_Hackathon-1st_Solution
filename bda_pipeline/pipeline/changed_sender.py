"""Write and send JSON files only when mission state changes."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path

from bda_pipeline.core.mission_state import MissionState
from bda_pipeline.io.dashboard_client import DashboardClient
from bda_pipeline.io.async_dashboard import AsyncDashboardDispatcher
from bda_pipeline.io.file_archive import RunArchive
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.reporting.json_builder import JSON_FILENAMES, MissionJsonBuilder
from bda_pipeline.reporting.schema_validator import SchemaValidator


class ChangedJsonSender:
    def __init__(
        self,
        state: MissionState,
        builder: MissionJsonBuilder,
        validator: SchemaValidator,
        dashboard: DashboardClient,
        outbox: Path,
        archive: RunArchive,
        skip_validation: bool = False,
        send_report_on_change: bool = False,
        async_send: bool = False,
        logger: logging.Logger | None = None,
    ):
        self.state = state
        self.builder = builder
        self.validator = validator
        self.dashboard = dashboard
        self.outbox = outbox
        self.archive = archive
        self.skip_validation = skip_validation
        self.send_report_on_change = send_report_on_change
        self.logger = logger or logging.getLogger("bda_pipeline")
        self.last_hashes: dict[str, str] = {}
        self.pending_filenames: set[str] = set()
        self.inflight_hashes: dict[str, str] = {}
        self._lock = threading.Lock()
        self.dispatcher = AsyncDashboardDispatcher(dashboard, self.logger) if async_send else None

    def send_start_once(self) -> list[Path]:
        return self._send_changed({"start.json"}, force=True, synchronous=True)

    def send_changed(self, filenames: set[str], force: bool = False) -> list[Path]:
        return self._send_changed(filenames, force=force, synchronous=False)

    def _send_changed(
        self,
        filenames: set[str],
        *,
        force: bool,
        synchronous: bool,
    ) -> list[Path]:
        with self._lock:
            if not filenames and not self.pending_filenames:
                return []
            targets = set(filenames) | self.pending_filenames
        if (
            self.send_report_on_change
            and self.state.low_alt_hazards_observed
            and any(name != "start.json" for name in targets)
        ):
            targets.add("report.json")
        payloads = self.builder.build_all(self.state.to_mission_result())
        written: list[Path] = []
        for name in JSON_FILENAMES:
            if name not in targets:
                continue
            payload = payloads[name]
            digest = self._payload_hash(payload)
            with self._lock:
                already_sent = self.last_hashes.get(name) == digest
                already_inflight = self.inflight_hashes.get(name) == digest
            if not force and (already_sent or already_inflight):
                self.logger.info("JSON unchanged/inflight; skip send %s", name)
                continue
            if not self.skip_validation:
                self.validator.validate_payload(name, payload)
            path = atomic_write_json(self.outbox / name, payload)
            self.archive.copy_json(path)
            if self.dispatcher is not None and not synchronous:
                with self._lock:
                    self.inflight_hashes[name] = digest
                    self.pending_filenames.discard(name)
                self.dispatcher.submit(
                    path,
                    callback=lambda ok, item=name, item_hash=digest: self._record_result(
                        item,
                        item_hash,
                        ok,
                    ),
                )
            else:
                self._record_result(name, digest, self.dashboard.send_json_file(path))
            written.append(path)
        if written:
            self.logger.info("changed JSON written/sent: %s", ", ".join(path.name for path in written))
        return written

    def retry_pending(self) -> list[Path]:
        return self.send_changed(set())

    def flush(self, timeout_sec: float) -> bool:
        if self.dispatcher is None:
            return True
        return self.dispatcher.flush(timeout_sec)

    def close(self) -> None:
        if self.dispatcher is not None:
            self.dispatcher.close()

    def upload_status(self, flushed: bool) -> dict[str, object]:
        with self._lock:
            return {
                "flushed": flushed,
                "pending_filenames": sorted(self.pending_filenames),
                "inflight_filenames": sorted(self.inflight_hashes),
            }

    def _record_result(self, name: str, digest: str, ok: bool) -> None:
        with self._lock:
            current_inflight = self.inflight_hashes.get(name)
            if current_inflight == digest:
                self.inflight_hashes.pop(name, None)
            if ok:
                self.last_hashes[name] = digest
                if current_inflight in {None, digest}:
                    self.pending_filenames.discard(name)
            elif current_inflight in {None, digest}:
                self.pending_filenames.add(name)
        if not ok:
            self.logger.warning("JSON remains pending after send failure: %s", name)

    def _payload_hash(self, payload: dict) -> str:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
