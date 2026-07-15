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
from bda_pipeline.detectors.overview_fire_classifier import OverviewFireClassifier
from bda_pipeline.detectors.overview_damage_classifier import OverviewDamageClassifier
from bda_pipeline.detectors.sahi_low_alt_hazards_detector import SahiLowAltHazardsDetector
from bda_pipeline.detectors.sahi_overview_hazards_detector import SahiOverviewHazardsDetector


def _merged_inference_config(model_cfg: dict[str, Any], strategy_cfg: dict[str, Any]) -> dict[str, Any]:
    """Keep slicing policy separate while model runtime values have one authority."""
    merged = dict(strategy_cfg)
    for key in ("imgsz", "conf", "device", "precision", "class_thresholds"):
        if key in model_cfg:
            merged[key] = model_cfg[key]
    return merged


def make_overview_fire_classifier(
    config: dict[str, Any],
    logger: logging.Logger,
) -> OverviewFireClassifier:
    model_cfg = config.get("model_paths", {}).get("models", {}).get("overview_fire", {})
    overview_cfg = config.get("event_pipeline", {}).get("overview_fire", {})
    raw_roi_size = overview_cfg.get("roi_size_cm", [80.0, 80.0])
    if not isinstance(raw_roi_size, (list, tuple)) or len(raw_roi_size) != 2:
        raise ValueError("event_pipeline.overview_fire.roi_size_cm must contain two values")
    return OverviewFireClassifier(
        model_path=Path(model_cfg.get("path", "models/overview_fire/best.pt")),
        imgsz=int(model_cfg.get("imgsz", 512)),
        class_map=config.get("class_map", {}),
        field_map=config.get("field_map", {}),
        scale_px_per_cm=float(config.get("event_pipeline", {}).get("map_scale_px_per_cm", 10)),
        class_thresholds=model_cfg.get(
            "class_thresholds", {"fire1": 0.60, "fire2": 0.60, "nonfire": 0.60}
        ),
        roi_size_cm=(float(raw_roi_size[0]), float(raw_roi_size[1])),
        roi_overrides=overview_cfg.get("roi_overrides", {}),
        input_mode=str(model_cfg.get("input_mode", "square_pad")),
        pad_value=int(model_cfg.get("pad_value", 114)),
        batch_size=int(overview_cfg.get("batch_size", 6)),
        device=str(model_cfg.get("device", "cuda")),
        precision=str(model_cfg.get("precision", "fp32")),
        dummy_if_missing=bool(config.get("pipeline", {}).get("dummy_if_model_missing", False)),
        logger=logger,
    )


def make_overview_damage_classifier(
    config: dict[str, Any],
    logger: logging.Logger,
) -> OverviewDamageClassifier:
    model_cfg = config.get("model_paths", {}).get("models", {}).get("overview_damage", {})
    damage_cfg = config.get("event_pipeline", {}).get("overview_damage", {})
    return OverviewDamageClassifier(
        model_path=Path(model_cfg.get("path", "models/overview_damage/best.pt")),
        imgsz=int(model_cfg.get("imgsz", 512)),
        class_map=config.get("class_map", {}),
        class_thresholds=model_cfg.get("class_thresholds", {"damage": 0.70, "normal": 0.70}),
        batch_size=int(damage_cfg.get("batch_size", 6)),
        device=str(model_cfg.get("device", "cuda")),
        precision=str(model_cfg.get("precision", "fp32")),
        pad_value=int(model_cfg.get("pad_value", 114)),
        dummy_if_missing=bool(config.get("pipeline", {}).get("dummy_if_model_missing", False)),
        logger=logger,
    )


def make_low_alt_hazards_detector(
    config: dict[str, Any],
    logger: logging.Logger,
) -> SahiLowAltHazardsDetector:
    model_cfg = config.get("model_paths", {}).get("models", {}).get("low_alt_hazards", {})
    return SahiLowAltHazardsDetector(
        model_path=Path(model_cfg.get("path", "models/low_alt_hazards/best.pt")),
        class_map=config.get("class_map", {}),
        config=_merged_inference_config(
            model_cfg,
            config.get("event_pipeline", {}).get("sahi_low_alt_hazards", {}),
        ),
        dummy_if_missing=bool(config.get("pipeline", {}).get("dummy_if_model_missing", False)),
        logger=logger,
    )


def make_overview_hazards_detector(
    config: dict[str, Any],
    logger: logging.Logger,
) -> SahiOverviewHazardsDetector:
    model_cfg = config.get("model_paths", {}).get("models", {}).get("overview_hazards", {})
    return SahiOverviewHazardsDetector(
        model_path=Path(model_cfg.get("path", "models/overview_hazards/best.pt")),
        class_map=config.get("class_map", {}),
        config=_merged_inference_config(
            model_cfg,
            config.get("event_pipeline", {}).get("sahi_overview_hazards", {}),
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
        diagnostic_conf=float(model_cfg.get("diagnostic_conf", model_cfg.get("conf", 0.25))),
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
        selection_policy=str(closeup_cfg.get("selection_policy", "center_nearest")),
        bbox_margin_ratio=float(closeup_cfg.get("bbox_margin_ratio", 0.0)),
        fallback_mode=str(closeup_cfg.get("fallback_mode", "center_crop")),
        fallback_center_crop_ratio=float(closeup_cfg.get("fallback_center_crop_ratio", 0.60)),
        logger=logger,
    )
