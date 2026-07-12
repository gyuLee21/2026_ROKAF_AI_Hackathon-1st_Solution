"""SAHI-style sliced UXO detector for geolocated low-altitude images."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import RawDetection
from bda_pipeline.detectors.base_detector import normalize_class_thresholds, passes_class_threshold
from bda_pipeline.detectors.sahi_inference import SahiInferenceEngine


class SahiUXODetector:
    def __init__(
        self,
        model_path: Path,
        class_map: dict,
        config: dict[str, Any],
        dummy_if_missing: bool = False,
        logger: logging.Logger | None = None,
    ):
        self.conf = float(config.get("conf", 0.20))
        self.class_thresholds = normalize_class_thresholds(config.get("class_thresholds"))
        self.engine = SahiInferenceEngine(
            task_name="uxo",
            model_path=model_path,
            class_names={int(k): v for k, v in class_map.get("uxo", {}).get("classes", {}).items()},
            config=config,
            normalize_label=self._normalize_label,
            dummy_factory=self._dummy_predictions,
            dummy_if_missing=dummy_if_missing,
            logger=logger,
        )

    def predict_raw(self, image: np.ndarray, image_name: str) -> list[RawDetection]:
        allowed = {"cluster", "dumb", "missile"}
        detections = self.engine.predict_raw(image, image_name)
        accepted = [
            det
            for det in detections
            if det.label in allowed
            and passes_class_threshold(
                det.label,
                det.confidence,
                self.class_thresholds,
                self.conf,
            )
        ]
        if len(accepted) != len(detections):
            self.engine.logger.warning(
                "discarded %s UXO detections with unsupported labels or low confidence",
                len(detections) - len(accepted),
            )
        return accepted

    def preload(self) -> None:
        """Load the operational model before start.json begins the mission."""
        if self.engine._load_model() is None:
            raise RuntimeError("UXO model did not preload")

    def warmup(self) -> None:
        self.engine.warmup()

    @staticmethod
    def _dummy_predictions(image: np.ndarray, image_name: str) -> list[RawDetection]:
        h, w = image.shape[:2]
        cx, cy = w * 0.65, h * 0.55
        return [
            RawDetection(
                label="missile",
                confidence=0.45,
                bbox_xyxy=(cx - 18.0, cy - 18.0, cx + 18.0, cy + 18.0),
                metadata={"mode": "dummy", "image_name": image_name},
            )
        ]

    @staticmethod
    def _normalize_label(label: str) -> str:
        return label.lower()
