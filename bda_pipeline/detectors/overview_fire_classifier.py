"""Per-facility overview fire classification from deterministic BEV crops."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import OverviewFireResult, OverviewMap
from bda_pipeline.core.models import Detection
from bda_pipeline.detectors.image_classifier import YoloImageClassifier
from bda_pipeline.vision.facility_roi import FacilityRoiCropper


def _ordered_classes(class_map: dict[str, Any], task: str) -> dict[int, str]:
    values = class_map.get(task, {}).get("classes", {})
    return {int(key): str(value).strip().lower() for key, value in values.items()}


class OverviewFireClassifier:
    task_name = "overview_fire"

    def __init__(
        self,
        *,
        model_path: Path,
        imgsz: int,
        class_map: dict[str, Any],
        field_map: dict[str, Any],
        scale_px_per_cm: float,
        class_thresholds: dict[str, float],
        roi_size_cm: tuple[float, float] = (80.0, 80.0),
        roi_overrides: dict[str, list[float] | tuple[float, ...]] | None = None,
        input_mode: str = "square_pad",
        pad_value: int = 114,
        batch_size: int = 6,
        device: str = "cuda",
        precision: str = "fp32",
        dummy_if_missing: bool = False,
        logger: logging.Logger | None = None,
    ):
        self.logger = logger or logging.getLogger("bda_pipeline")
        self.batch_size = int(batch_size)
        if self.batch_size != 6:
            raise ValueError("overview fire runtime batch_size must be exactly 6")
        self.cropper = FacilityRoiCropper(
            field_map,
            scale_px_per_cm=scale_px_per_cm,
            roi_size_cm=roi_size_cm,
            roi_overrides=roi_overrides,
            input_mode=input_mode,
            pad_value=pad_value,
        )
        self.classifier = YoloImageClassifier(
            task_name=self.task_name,
            model_path=model_path,
            imgsz=imgsz,
            class_names=_ordered_classes(class_map, self.task_name),
            class_thresholds=class_thresholds,
            device=device,
            precision=precision,
            # The cropper has already applied the operational input policy.
            input_mode="raw",
            pad_value=pad_value,
            dummy_if_missing=dummy_if_missing,
            logger=self.logger,
        )

    def predict(
        self,
        bev_image: np.ndarray,
        image_name: str,
        map_state: OverviewMap,
    ) -> OverviewFireResult:
        crop_started = time.perf_counter()
        crops = self.cropper.extract(
            bev_image,
            source_overview_id=image_name,
            map_version=map_state.map_version,
        )
        crop_elapsed = time.perf_counter() - crop_started
        inference_started = time.perf_counter()
        predictions = self.classifier.predict_prepared_batch(
            [crop.image for crop in crops],
            [f"{image_name}::{crop.zone}" for crop in crops],
        )
        inference_elapsed = time.perf_counter() - inference_started
        if len(predictions) != len(crops):
            raise RuntimeError(
                f"overview fire classification count mismatch: "
                f"crops={len(crops)}, predictions={len(predictions)}"
            )
        detections: list[Detection] = []
        uncertain: list[str] = []
        for crop, prediction in zip(crops, predictions, strict=True):
            crop.classification = prediction
            if not prediction.accepted:
                uncertain.append(crop.zone)
                continue
            if prediction.label not in {"fire1", "fire2", "nonfire"}:
                raise RuntimeError(f"unsupported overview fire class: {prediction.label}")
            left, top, right, bottom = crop.bev_bbox_xyxy
            center_px = ((left + right) / 2.0, (top + bottom) / 2.0)
            world_x1, world_y1, world_x2, world_y2 = crop.world_bbox_cm
            center_world = ((world_x1 + world_x2) / 2.0, (world_y1 + world_y2) / 2.0)
            detections.append(
                Detection(
                    task="facility",
                    label="facility",
                    confidence=prediction.confidence,
                    bbox_xyxy=tuple(float(value) for value in crop.bev_bbox_xyxy),
                    center_px=center_px,
                    center_world=center_world,
                    zone=crop.zone,
                    size=None,
                    status="fire" if prediction.label in {"fire1", "fire2"} else "normal",
                    image_name=image_name,
                    metadata={
                        "source": "overview_fire_classification",
                        "crop_index": crop.crop_index,
                        "crop_bbox_bev": list(crop.bev_bbox_xyxy),
                        "classification_label": prediction.label,
                        "classification_probabilities": dict(prediction.probabilities),
                        "map_version": map_state.map_version,
                    },
                )
            )
        return OverviewFireResult(
            image_name=image_name,
            crops=crops,
            detections=detections,
            uncertain_zones=uncertain,
            timings={
                "overview_crop_sec": crop_elapsed,
                "overview_fire_batch_sec": inference_elapsed,
            },
        )

    def preload(self) -> None:
        self.classifier.preload()

    def warmup(self) -> None:
        self.classifier.warmup(batch_size=self.batch_size)
