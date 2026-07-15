"""Run archive helpers."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from bda_pipeline.core.time_utils import timestamp_for_path
from bda_pipeline.io.json_store import atomic_write_json


class RunArchive:
    def __init__(self, runs_dir: Path, run_id: str | None = None):
        self.run_id = run_id or timestamp_for_path()
        self.root = runs_dir / self.run_id
        self.input_dir = self.root / "input"
        self.warped_dir = self.root / "warped"
        self.debug_dir = self.root / "debug"
        # Created lazily only for operational-model event runs. The explicit
        # dummy dry-run must not look like a real inference trace.
        self.trace_dir = self.root / "trace"
        self.json_dir = self.root / "json"
        self.logs_dir = self.root / "logs"
        for path in [
            self.input_dir,
            self.warped_dir,
            self.debug_dir,
            self.json_dir,
            self.logs_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)

    def copy_input(self, path: Path) -> Path:
        if not path.exists():
            return self.input_dir / path.name
        dst = self.input_dir / path.name
        shutil.copy2(path, dst)
        return dst

    def copy_json(self, path: Path) -> Path:
        dst = self.json_dir / path.name
        shutil.copy2(path, dst)
        return dst

    def save_json(self, name: str, data: dict[str, Any]) -> Path:
        return atomic_write_json(self.root / name, data)

