"""Two-stage building detection and condition classification for close-ups."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import (
    FacilityCloseupResult,
    FacilityCloseupTarget,
    FacilityConditionPrediction,
    RawDetection,
)
from bda_pipeline.core.models import Detection
from bda_pipeline.detectors.base_detector import normalize_class_thresholds, passes_class_threshold
from bda_pipeline.detectors.facility_crop import (
    crop_image_by_bbox,
    expand_bbox_with_margin,
    make_center_crop_bbox,
    select_center_nearest_building_bbox,
)
from bda_pipeline.detectors.image_classifier import YoloImageClassifier
from bda_pipeline.detectors.ultralytics_runtime import ResidentUltralyticsModel


def _ordered_classes(class_map: dict[str, Any], task: str) -> dict[int, str]:
    values = class_map.get(task, {}).get("classes", {})
    return {int(key): str(value).lower() for key, value in values.items()}


class FacilityBuildingDetector:
    def __init__(
        self,
        *,
        model_path: Path,
        imgsz: int,
        conf: float,
        class_map: dict[str, Any],
        device: str = "cuda",
        precision: str = "fp32",
        class_thresholds: dict[str, float] | None = None,
        diagnostic_conf: float | None = None,
        dummy_if_missing: bool = False,
        logger: logging.Logger | None = None,
    ):
        self.task_name = "facility_building"
        self.conf = float(conf)
        self.class_names = _ordered_classes(class_map, self.task_name)
        self.class_thresholds = normalize_class_thresholds(class_thresholds)
        self.diagnostic_conf = float(self.conf if diagnostic_conf is None else diagnostic_conf)
        if not 0.0 <= self.diagnostic_conf <= 1.0:
            raise ValueError("facility building diagnostic_conf must be between zero and one")
        self.logger = logger or logging.getLogger("bda_pipeline")
        self.runtime = ResidentUltralyticsModel(
            task_name=self.task_name,
            model_path=model_path,
            class_names=self.class_names,
            imgsz=imgsz,
            device=device,
            precision=precision,
            dummy_if_missing=dummy_if_missing,
            logger=self.logger,
        )

    def predict_raw(self, image: np.ndarray, image_name: str) -> list[RawDetection]:
        accepted, _ = self.predict_with_diagnostics(image, image_name)
        return accepted

    def predict_with_diagnostics(
        self,
        image: np.ndarray,
        image_name: str,
    ) -> tuple[list[RawDetection], list[RawDetection]]:
        started = time.perf_counter()
        detections: list[RawDetection] = []
        inference_floor = min(self.conf, self.diagnostic_conf)
        for result in self.runtime.predict(image, conf=inference_floor):
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls[0])
                label = self.class_names.get(class_id, str(class_id)).lower()
                confidence = float(box.conf[0])
                if label != "building":
                    continue
                detections.append(
                    RawDetection(
                        label=label,
                        confidence=confidence,
                        bbox_xyxy=tuple(float(value) for value in box.xyxy[0].tolist()),
                        metadata={"mode": "full_frame", "task": self.task_name, "image_name": image_name},
                    )
                )
        accepted = [
            detection
            for detection in detections
            if passes_class_threshold(
                detection.label,
                detection.confidence,
                self.class_thresholds,
                self.conf,
            )
        ]
        self.logger.info(
            "facility building detections=%s diagnostic=%s time=%.3fs image=%s",
            len(accepted),
            len(detections),
            time.perf_counter() - started,
            image_name,
        )
        return accepted, detections

    def preload(self) -> None:
        self.runtime.preload()

    def warmup(self) -> None:
        self.runtime.warmup(conf=self.conf)


class FacilityConditionClassifier:
    def __init__(
        self,
        *,
        model_path: Path,
        imgsz: int,
        min_confidence: float,
        class_map: dict[str, Any],
        device: str = "cuda",
        precision: str = "fp32",
        input_mode: str = "square_pad",
        pad_value: int = 114,
        dummy_if_missing: bool = False,
        logger: logging.Logger | None = None,
    ):
        self.task_name = "facility_condition"
        self.class_names = _ordered_classes(class_map, self.task_name)
        self.min_confidence = float(min_confidence)
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("facility condition min_confidence must be between 0 and 1")
        self.logger = logger or logging.getLogger("bda_pipeline")
        self._classifier = YoloImageClassifier(
            task_name=self.task_name,
            model_path=model_path,
            imgsz=imgsz,
            class_names=self.class_names,
            class_thresholds={
                label: self.min_confidence for label in self.class_names.values()
            },
            device=device,
            precision=precision,
            input_mode=input_mode,
            pad_value=pad_value,
            dummy_if_missing=dummy_if_missing,
            logger=self.logger,
        )
        self.runtime = self._classifier.runtime
        self.input_mode = self._classifier.input_mode
        self.pad_value = self._classifier.pad_value

    def prepare_input(
        self,
        image: np.ndarray,
    ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        return self._classifier.prepare_input(image)

    def predict(self, image: np.ndarray, image_name: str) -> FacilityConditionPrediction | None:
        return self._classifier.predict(image, image_name)

    def predict_prepared(
        self,
        image: np.ndarray,
        image_name: str,
    ) -> FacilityConditionPrediction | None:
        return self._classifier.predict_prepared(image, image_name)

    def preload(self) -> None:
        self._classifier.preload()

    def warmup(self) -> None:
        self._classifier.warmup()


class FacilityCloseupDetector:
    def __init__(
        self,
        *,
        building_detector: FacilityBuildingDetector,
        condition_classifier: FacilityConditionClassifier,
        selection_policy: str = "center_nearest",
        bbox_margin_ratio: float = 0.0,
        fallback_mode: str = "center_crop",
        fallback_center_crop_ratio: float = 0.60,
        logger: logging.Logger | None = None,
    ):
        self.building_detector = building_detector
        self.condition_classifier = condition_classifier
        self.selection_policy = str(selection_policy).strip().lower()
        self.bbox_margin_ratio = float(bbox_margin_ratio)
        self.fallback_mode = str(fallback_mode).strip().lower()
        self.fallback_center_crop_ratio = float(fallback_center_crop_ratio)
        self.logger = logger or logging.getLogger("bda_pipeline")
        if self.selection_policy != "center_nearest":
            raise ValueError("facility selection_policy must be center_nearest")
        if self.bbox_margin_ratio < 0:
            raise ValueError("facility bbox_margin_ratio must be non-negative")
        if self.fallback_mode not in {"center_crop", "full_frame"}:
            raise ValueError("facility fallback_mode must be center_crop or full_frame")
        if not 0.0 < self.fallback_center_crop_ratio <= 1.0:
            raise ValueError("facility fallback_center_crop_ratio must be in (0, 1]")

    def predict(
        self,
        image: np.ndarray,
        image_name: str,
        target: FacilityCloseupTarget,
    ) -> FacilityCloseupResult:
        total_started = time.perf_counter()
        height, width = image.shape[:2]
        detection_started = time.perf_counter()
        if hasattr(self.building_detector, "predict_with_diagnostics"):
            candidates, diagnostic_candidates = self.building_detector.predict_with_diagnostics(
                image,
                image_name,
            )
        else:
            candidates = self.building_detector.predict_raw(image, image_name)
            diagnostic_candidates = list(candidates)
        detection_time = time.perf_counter() - detection_started
        selection = select_center_nearest_building_bbox(candidates, width, height)
        fallback_used = selection is None
        fallback_reason = "no_building_detection" if fallback_used else None
        if selection is None:
            selected_bbox = None
            crop_bbox = (
                (0.0, 0.0, float(width), float(height))
                if self.fallback_mode == "full_frame"
                else make_center_crop_bbox(width, height, self.fallback_center_crop_ratio)
            )
        else:
            _, selected_bbox = selection
            crop_bbox = expand_bbox_with_margin(
                selected_bbox,
                self.bbox_margin_ratio,
                width,
                height,
            )
        crop = crop_image_by_bbox(image, crop_bbox)
        classification_input, classification_padding = self.condition_classifier.prepare_input(crop)
        classification_started = time.perf_counter()
        classification = self.condition_classifier.predict_prepared(classification_input, image_name)
        classification_time = time.perf_counter() - classification_started
        final_detection = self._to_detection(
            image_name=image_name,
            target=target,
            selected_bbox=selected_bbox or crop_bbox,
            crop_bbox=crop_bbox,
            fallback_used=fallback_used,
            selection_policy=self.selection_policy,
            classification_padding=classification_padding,
            classification_input_shape=classification_input.shape[:2],
            classification=classification,
        )
        return FacilityCloseupResult(
            image_name=image_name,
            target=target,
            building_candidates=candidates,
            selected_bbox=selected_bbox,
            crop_bbox=crop_bbox,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            classification=classification,
            final_detection=final_detection,
            timings={
                "building_detection_sec": detection_time,
                "condition_classification_sec": classification_time,
                "total_sec": time.perf_counter() - total_started,
            },
            classification_padding=classification_padding,
            classification_crop=classification_input,
            building_diagnostic_candidates=diagnostic_candidates,
        )

    @staticmethod
    def _to_detection(
        *,
        image_name: str,
        target: FacilityCloseupTarget,
        selected_bbox: tuple[float, float, float, float],
        crop_bbox: tuple[float, float, float, float],
        fallback_used: bool,
        selection_policy: str,
        classification_padding: tuple[int, int, int, int],
        classification_input_shape: tuple[int, int],
        classification: FacilityConditionPrediction | None,
    ) -> Detection | None:
        if classification is None or not classification.accepted:
            return None
        x1, y1, x2, y2 = selected_bbox
        status = "destroy" if classification.label == "damage" else "normal"
        return Detection(
            task="facility",
            label="facility",
            confidence=classification.confidence,
            bbox_xyxy=selected_bbox,
            center_px=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            center_world=target.world_cm,
            zone=target.zone,
            size=None,
            status=status,
            image_name=image_name,
            metadata={
                "facility_id": target.zone,
                "source_image_id": target.source_image_id,
                "building_bbox": selected_bbox,
                "classification_crop_bbox": crop_bbox,
                "classification_padding_ltrb": classification_padding,
                "classification_input_shape_hw": classification_input_shape,
                "fallback_used": fallback_used,
                "building_selection_policy": selection_policy,
                "classification_label": classification.label,
                "classification_probabilities": classification.probabilities,
            },
        )

    def preload(self) -> None:
        self.building_detector.preload()
        self.condition_classifier.preload()

    def warmup(self) -> None:
        self.building_detector.warmup()
        self.condition_classifier.warmup()
