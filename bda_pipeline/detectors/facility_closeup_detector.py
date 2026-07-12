"""SAHI facility damage inference for the image after an FA position shot."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import FacilityCloseupTarget, RawDetection
from bda_pipeline.core.models import Detection
from bda_pipeline.detectors.base_detector import normalize_class_thresholds, passes_class_threshold
from bda_pipeline.detectors.sahi_inference import SahiInferenceEngine


class FacilityCloseupDetector:
    def __init__(
        self,
        model_path: Path,
        imgsz: int,
        conf: float,
        class_map: dict,
        sahi_config: dict[str, Any] | None = None,
        inference_mode: str = "full_frame",
        dummy_if_missing: bool = False,
        logger: logging.Logger | None = None,
    ):
        config = dict(sahi_config or {})
        config.setdefault("imgsz", imgsz)
        config.setdefault("conf", conf)
        normalized_mode = str(inference_mode).strip().lower()
        if normalized_mode not in {"full_frame", "sahi"}:
            raise ValueError("facility inference_mode must be 'full_frame' or 'sahi'")
        self.inference_mode = normalized_mode
        self.conf = float(conf)
        self.class_thresholds = normalize_class_thresholds(config.get("class_thresholds"))
        classes = class_map.get("facility_closeup", {}).get("classes", {0: "normal", 1: "damage"})
        self.engine = SahiInferenceEngine(
            task_name="facility_closeup",
            model_path=model_path,
            class_names={int(k): value for k, value in classes.items()},
            config=config,
            normalize_label=self._normalize_label,
            dummy_factory=self._dummy_predictions,
            dummy_if_missing=dummy_if_missing,
            logger=logger,
        )

    def predict(
        self,
        image: np.ndarray,
        image_name: str,
        target: FacilityCloseupTarget,
    ) -> list[Detection]:
        if self.inference_mode == "sahi":
            raw_detections = self.engine.predict_raw(image, image_name)
        else:
            raw_detections = self.engine.predict_full_frame_raw(image, image_name)
        accepted = [
            raw
            for raw in raw_detections
            if raw.label in {"normal", "damage"}
            and passes_class_threshold(
                raw.label,
                raw.confidence,
                self.class_thresholds,
                self.conf,
            )
        ]
        if len(accepted) != len(raw_detections):
            self.engine.logger.warning(
                "discarded %s facility detections with unsupported labels or low confidence",
                len(raw_detections) - len(accepted),
            )
        return [self._to_detection(raw, image_name, target) for raw in accepted]

    def preload(self) -> None:
        """Load the operational model before start.json begins the mission."""
        if self.engine._load_model() is None:
            raise RuntimeError("facility close-up model did not preload")

    def warmup(self) -> None:
        if self.inference_mode == "sahi":
            self.engine.warmup()
        else:
            self.engine.warmup_full_frame()

    @staticmethod
    def _to_detection(
        raw: RawDetection,
        image_name: str,
        target: FacilityCloseupTarget,
    ) -> Detection:
        x1, y1, x2, y2 = raw.bbox_xyxy
        status = "destroy" if raw.label == "damage" else "normal"
        return Detection(
            task="facility",
            label="facility",
            confidence=raw.confidence,
            bbox_xyxy=raw.bbox_xyxy,
            center_px=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            center_world=target.world_cm,
            zone=target.zone,
            size=None,
            status=status,
            image_name=image_name,
            metadata={**raw.metadata, "facility_id": target.zone, "source_image_id": target.source_image_id},
        )

    @staticmethod
    def _dummy_predictions(image: np.ndarray, image_name: str) -> list[RawDetection]:
        h, w = image.shape[:2]
        return [
            RawDetection(
                label="normal",
                confidence=0.50,
                bbox_xyxy=(0.0, 0.0, float(w), float(h)),
                metadata={"mode": "dummy", "image_name": image_name},
            )
        ]

    @staticmethod
    def _normalize_label(label: str) -> str:
        return label.lower()
