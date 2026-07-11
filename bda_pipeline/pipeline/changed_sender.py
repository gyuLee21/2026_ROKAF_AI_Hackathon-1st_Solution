"""Write and send JSON files only when mission state changes."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from bda_pipeline.core.mission_state import MissionState
from bda_pipeline.io.dashboard_client import DashboardClient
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

    def send_start_once(self) -> list[Path]:
        return self.send_changed({"start.json"}, force=True)

    def send_changed(self, filenames: set[str], force: bool = False) -> list[Path]:
        if not filenames and not self.pending_filenames:
            return []
        targets = set(filenames) | self.pending_filenames
        if self.send_report_on_change and any(name != "start.json" for name in targets):
            targets.add("report.json")
        payloads = self.builder.build_all(self.state.to_mission_result())
        written: list[Path] = []
        for name in JSON_FILENAMES:
            if name not in targets:
                continue
            payload = payloads[name]
            digest = self._payload_hash(payload)
            if not force and self.last_hashes.get(name) == digest:
                self.logger.info("JSON unchanged; skip send %s", name)
                continue
            if not self.skip_validation:
                self.validator.validate_payload(name, payload)
            path = atomic_write_json(self.outbox / name, payload)
            self.archive.copy_json(path)
            if self.dashboard.send_json_file(path):
                self.last_hashes[name] = digest
                self.pending_filenames.discard(name)
            else:
                self.pending_filenames.add(name)
                self.logger.warning("JSON remains pending after send failure: %s", name)
            written.append(path)
        if written:
            self.logger.info("changed JSON written/sent: %s", ", ".join(path.name for path in written))
        return written

    def retry_pending(self) -> list[Path]:
        return self.send_changed(set())

    def _payload_hash(self, payload: dict) -> str:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
