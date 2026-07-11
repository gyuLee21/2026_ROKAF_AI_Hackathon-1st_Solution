"""Construct operational detectors from the shared mission configuration."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from bda_pipeline.detectors.facility_closeup_detector import FacilityCloseupDetector
from bda_pipeline.detectors.overview_damage_detector import OverviewDamageDetector
from bda_pipeline.detectors.sahi_uxo_detector import SahiUXODetector


def make_overview_damage_detector(config: dict[str, Any], logger: logging.Logger) -> OverviewDamageDetector:
    model_cfg = config.get("model_paths", {}).get("models", {}).get("overview_damage", {})
    return OverviewDamageDetector(
        Path(model_cfg.get("path", "models/overview_damage/best.pt")),
        int(model_cfg.get("imgsz", 1280)),
        float(model_cfg.get("conf", 0.25)),
        config.get("class_map", {}),
        device=str(model_cfg.get("device", "cuda")),
        dummy_if_missing=bool(config.get("pipeline", {}).get("dummy_if_model_missing", False)),
        logger=logger,
    )


def make_uxo_detector(config: dict[str, Any], logger: logging.Logger) -> SahiUXODetector:
    model_cfg = config.get("model_paths", {}).get("models", {}).get("uxo", {})
    return SahiUXODetector(
        model_path=Path(model_cfg.get("path", "models/uxo/best.pt")),
        class_map=config.get("class_map", {}),
        config=config.get("event_pipeline", {}).get("sahi_uxo", {}),
        dummy_if_missing=bool(config.get("pipeline", {}).get("dummy_if_model_missing", False)),
        logger=logger,
    )


def make_facility_closeup_detector(config: dict[str, Any], logger: logging.Logger) -> FacilityCloseupDetector:
    model_cfg = config.get("model_paths", {}).get("models", {}).get("facility_closeup", {})
    closeup_cfg = config.get("event_pipeline", {}).get("facility_closeup", {})
    return FacilityCloseupDetector(
        Path(model_cfg.get("path", "models/building_exterior/best.pt")),
        int(model_cfg.get("imgsz", 1024)),
        float(model_cfg.get("conf", 0.25)),
        config.get("class_map", {}),
        sahi_config=closeup_cfg.get("sahi", {}),
        dummy_if_missing=bool(config.get("pipeline", {}).get("dummy_if_model_missing", False)),
        logger=logger,
    )
