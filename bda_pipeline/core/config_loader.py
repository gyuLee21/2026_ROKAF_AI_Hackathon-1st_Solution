"""Configuration loading utilities."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG = {
    "mission": {"mission_code": "TEST1234"},
    "server": {
        "dashboard_json_url": "http://58.229.150.23:5000/dashboard_json",
        "timeout_sec": 10,
        "retry_count": 3,
        "retry_sleep_sec": 1,
        "send_enabled": False,
    },
    "paths": {
        "local_inbox": "data/local_inbox",
        "ai_outbox": "data/ai_outbox",
        "sent": "data/sent",
        "failed": "data/failed",
        "archive": "data/archive",
        "runs": "runs",
    },
    "pipeline": {
        "source": "local",
        "dry_run": True,
        "max_images": 3,
        "process_latest_only": True,
        "save_debug_images": True,
        "dummy_if_model_missing": False,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_yaml(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        return {}
    with file_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(
    path: str | Path = "configs/mission.yaml",
    _seen: set[Path] | None = None,
) -> dict[str, Any]:
    file_path = Path(path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"mission config not found: {file_path}")
    seen = set(_seen or set())
    if file_path in seen:
        raise ValueError(f"cyclic mission config extends chain: {file_path}")
    seen.add(file_path)

    override = load_yaml(file_path)
    extends = override.pop("extends", None)
    if extends:
        base_path = Path(str(extends))
        if not base_path.is_absolute():
            base_path = file_path.parent / base_path
        base = load_config(base_path, seen)
    else:
        base = DEFAULT_CONFIG
    return _deep_merge(base, override)


def load_all_configs(config_path: str | Path = "configs/mission.yaml") -> dict[str, Any]:
    config = load_config(config_path)
    config_files = config.get("config_files", {})
    sources = {
        "field_map": config_files.get("field_map", "configs/field_map.yaml"),
        "class_map": config_files.get("class_map", "configs/class_map.yaml"),
        "model_paths": config_files.get("model_paths", "configs/model_paths.yaml"),
    }
    for key, source in sources.items():
        config[key] = _deep_merge(load_yaml(source), config.get(key, {}))
    return config


def ensure_directories(config: dict[str, Any]) -> None:
    for raw in config.get("paths", {}).values():
        Path(raw).mkdir(parents=True, exist_ok=True)
