"""Overview damage classification using crops produced by the fire pass."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from bda_pipeline.core.event_models import FacilityRoiCrop, OverviewDamageResult, OverviewMap
from bda_pipeline.core.models import Detection
from bda_pipeline.detectors.image_classifier import YoloImageClassifier
from bda_pipeline.detectors.overview_fire_classifier import _ordered_classes


class OverviewDamageClassifier:
    task_name = "overview_damage"

    def __init__(
        self,
        *,
        model_path: Path,
        imgsz: int,
        class_map: dict[str, Any],
        class_thresholds: dict[str, float],
        batch_size: int = 6,
        device: str = "cuda",
        precision: str = "fp32",
        pad_value: int = 114,
        dummy_if_missing: bool = False,
        logger: logging.Logger | None = None,
    ):
        self.logger = logger or logging.getLogger("bda_pipeline")
        self.batch_size = int(batch_size)
        if self.batch_size != 6:
            raise ValueError("overview damage runtime batch_size must be exactly 6")
        self.classifier = YoloImageClassifier(
            task_name=self.task_name,
            model_path=model_path,
            imgsz=imgsz,
            class_names=_ordered_classes(class_map, self.task_name),
            class_thresholds=class_thresholds,
            device=device,
            precision=precision,
            input_mode="raw",
            pad_value=pad_value,
            dummy_if_missing=dummy_if_missing,
            logger=self.logger,
        )

    def predict_crops(
        self,
        crops: list[FacilityRoiCrop],
        image_name: str,
        map_state: OverviewMap,
    ) -> OverviewDamageResult:
        if len(crops) != 6:
            raise ValueError(f"overview damage expects exactly 6 shared crops, got {len(crops)}")
        started = time.perf_counter()
        predictions = self.classifier.predict_prepared_batch(
            [crop.image for crop in crops],
            [f"{image_name}::{crop.zone}::damage" for crop in crops],
        )
        elapsed = time.perf_counter() - started
        if len(predictions) != len(crops):
            raise RuntimeError(
                f"overview damage classification count mismatch: crops={len(crops)}, "
                f"predictions={len(predictions)}"
            )
        by_zone = {}
        detections: list[Detection] = []
        uncertain: list[str] = []
        for crop, prediction in zip(crops, predictions, strict=True):
            by_zone[crop.zone] = prediction
            if not prediction.accepted:
                uncertain.append(crop.zone)
                continue
            if prediction.label not in {"damage", "normal"}:
                raise RuntimeError(f"unsupported overview damage class: {prediction.label}")
            left, top, right, bottom = crop.bev_bbox_xyxy
            world_x1, world_y1, world_x2, world_y2 = crop.world_bbox_cm
            detections.append(Detection(
                task="facility",
                label="facility",
                confidence=prediction.confidence,
                bbox_xyxy=tuple(float(value) for value in crop.bev_bbox_xyxy),
                center_px=((left + right) / 2.0, (top + bottom) / 2.0),
                center_world=((world_x1 + world_x2) / 2.0, (world_y1 + world_y2) / 2.0),
                zone=crop.zone,
                size=None,
                status="destroy" if prediction.label == "damage" else "normal",
                image_name=image_name,
                metadata={
                    "source": "overview_damage_classification",
                    "crop_index": crop.crop_index,
                    "crop_bbox_bev": list(crop.bev_bbox_xyxy),
                    "classification_label": prediction.label,
                    "classification_probabilities": dict(prediction.probabilities),
                    "map_version": map_state.map_version,
                },
            ))
        return OverviewDamageResult(
            image_name=image_name,
            predictions=by_zone,
            detections=detections,
            uncertain_zones=uncertain,
            timings={"overview_damage_batch_sec": elapsed},
        )

    def preload(self) -> None:
        self.classifier.preload()

    def warmup(self) -> None:
        self.classifier.warmup(batch_size=self.batch_size)
