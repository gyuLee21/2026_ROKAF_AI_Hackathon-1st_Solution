"""Construct operational detectors from the shared mission configuration."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from bda_pipeline.detectors.facility_closeup_detector import (
    FacilityBuildingDetector,
    FacilityCloseupDetector,
    FacilityConditionClassifier,
)
from bda_pipeline.detectors.overview_damage_detector import OverviewDamageDetector
from bda_pipeline.detectors.sahi_uxo_detector import SahiUXODetector


def _merged_inference_config(model_cfg: dict[str, Any], strategy_cfg: dict[str, Any]) -> dict[str, Any]:
    """Keep slicing policy separate while model runtime values have one authority."""
    merged = dict(strategy_cfg)
    for key in ("imgsz", "conf", "device", "precision", "class_thresholds"):
        if key in model_cfg:
            merged[key] = model_cfg[key]
    return merged


def make_overview_damage_detector(config: dict[str, Any], logger: logging.Logger) -> OverviewDamageDetector:
    model_cfg = config.get("model_paths", {}).get("models", {}).get("overview_damage", {})
    return OverviewDamageDetector(
        Path(model_cfg.get("path", "models/overview_damage/best.pt")),
        int(model_cfg.get("imgsz", 1280)),
        float(model_cfg.get("conf", 0.25)),
        config.get("class_map", {}),
        device=str(model_cfg.get("device", "cuda")),
        precision=str(model_cfg.get("precision", "fp32")),
        class_thresholds=model_cfg.get("class_thresholds"),
        dummy_if_missing=bool(config.get("pipeline", {}).get("dummy_if_model_missing", False)),
        logger=logger,
    )


def make_uxo_detector(config: dict[str, Any], logger: logging.Logger) -> SahiUXODetector:
    model_cfg = config.get("model_paths", {}).get("models", {}).get("uxo", {})
    return SahiUXODetector(
        model_path=Path(model_cfg.get("path", "models/uxo/best.pt")),
        class_map=config.get("class_map", {}),
        config=_merged_inference_config(
            model_cfg,
            config.get("event_pipeline", {}).get("sahi_uxo", {}),
        ),
        dummy_if_missing=bool(config.get("pipeline", {}).get("dummy_if_model_missing", False)),
        logger=logger,
    )


def make_facility_building_detector(
    config: dict[str, Any],
    logger: logging.Logger,
) -> FacilityBuildingDetector:
    model_cfg = config.get("model_paths", {}).get("models", {}).get("facility_building", {})
    return FacilityBuildingDetector(
        model_path=Path(model_cfg.get("path", "models/facility_building/best.pt")),
        imgsz=int(model_cfg.get("imgsz", 640)),
        conf=float(model_cfg.get("conf", 0.25)),
        class_map=config.get("class_map", {}),
        device=str(model_cfg.get("device", "cuda")),
        precision=str(model_cfg.get("precision", "fp32")),
        class_thresholds=model_cfg.get("class_thresholds"),
        dummy_if_missing=bool(config.get("pipeline", {}).get("dummy_if_model_missing", False)),
        logger=logger,
    )


def make_facility_condition_classifier(
    config: dict[str, Any],
    logger: logging.Logger,
) -> FacilityConditionClassifier:
    model_cfg = config.get("model_paths", {}).get("models", {}).get("facility_condition", {})
    return FacilityConditionClassifier(
        model_path=Path(model_cfg.get("path", "models/facility_condition/best.pt")),
        imgsz=int(model_cfg.get("imgsz", 512)),
        min_confidence=float(model_cfg.get("min_confidence", 0.70)),
        class_map=config.get("class_map", {}),
        device=str(model_cfg.get("device", "cuda")),
        precision=str(model_cfg.get("precision", "fp32")),
        input_mode=str(model_cfg.get("input_mode", "square_pad")),
        pad_value=int(model_cfg.get("pad_value", 114)),
        dummy_if_missing=bool(config.get("pipeline", {}).get("dummy_if_model_missing", False)),
        logger=logger,
    )


def make_facility_closeup_detector(config: dict[str, Any], logger: logging.Logger) -> FacilityCloseupDetector:
    closeup_cfg = config.get("event_pipeline", {}).get("facility_closeup", {})
    return FacilityCloseupDetector(
        building_detector=make_facility_building_detector(config, logger),
        condition_classifier=make_facility_condition_classifier(config, logger),
        bbox_margin_ratio=float(closeup_cfg.get("bbox_margin_ratio", 0.10)),
        fallback_mode=str(closeup_cfg.get("fallback_mode", "center_crop")),
        fallback_center_crop_ratio=float(closeup_cfg.get("fallback_center_crop_ratio", 0.60)),
        logger=logger,
    )
