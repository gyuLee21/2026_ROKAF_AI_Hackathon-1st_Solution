"""JSON schema validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


class SchemaValidator:
    def __init__(self, schema_dir: Path):
        self.schema_dir = schema_dir

    def _schema_for(self, json_name: str) -> dict[str, Any]:
        schema_name = json_name.replace(".json", ".schema.json")
        schema_path = self.schema_dir / schema_name
        with schema_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def validate_payload(self, json_name: str, payload: dict[str, Any]) -> None:
        schema = self._schema_for(json_name)
        validator = Draft202012Validator(schema)
        errors = sorted(validator.iter_errors(payload), key=lambda e: list(e.path))
        if errors:
            first = errors[0]
            path = ".".join(str(p) for p in first.path) or "<root>"
            raise ValueError(f"{json_name} validation failed at {path}: {first.message}")

    def validate_file(self, path: Path) -> None:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        self.validate_payload(path.name, payload)

    def validate_files(self, paths: list[Path]) -> None:
        for path in paths:
            self.validate_file(path)

