"""Persist and load homography calibration results."""

from __future__ import annotations

from pathlib import Path

from bda_pipeline.core.models import HomographyResult
from bda_pipeline.io.json_store import atomic_write_json, read_json


def save_homography(path: Path, result: HomographyResult) -> Path:
    return atomic_write_json(path, result.to_dict())


def load_homography(path: Path) -> HomographyResult | None:
    if not path.exists():
        return None
    data = read_json(path)
    return HomographyResult(**data)

