"""One-pass SAHI detector for low-altitude UXO and crater classes."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import RawDetection
from bda_pipeline.detectors.base_detector import normalize_class_thresholds, passes_class_threshold
from bda_pipeline.detectors.sahi_inference import SahiInferenceEngine


UXO_LABELS = frozenset({"cluster", "dumb", "missile"})
CRATER_SIZE_BY_LABEL = {
    "crater_small": "small",
    "crater_medium": "medium",
    "crater_big": "big",
}
LOW_ALT_HAZARD_LABELS = UXO_LABELS | CRATER_SIZE_BY_LABEL.keys()


class SahiLowAltHazardsDetector:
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
            task_name="low_alt_hazards",
            model_path=model_path,
            class_names={
                int(key): value
                for key, value in class_map.get("low_alt_hazards", {}).get("classes", {}).items()
            },
            config=config,
            normalize_label=self._normalize_label,
            dummy_factory=self._dummy_predictions,
            dummy_if_missing=dummy_if_missing,
            logger=logger,
        )

    def predict_raw(self, image: np.ndarray, image_name: str) -> list[RawDetection]:
        accepted, _ = self.predict_with_diagnostics(image, image_name)
        return accepted

    def predict_with_diagnostics(
        self,
        image: np.ndarray,
        image_name: str,
    ) -> tuple[list[RawDetection], list[RawDetection]]:
        """Return final accepted detections and all diagnostic-floor detections."""
        detections = self.engine.predict_raw(image, image_name)
        accepted = [
            detection
            for detection in detections
            if detection.label in LOW_ALT_HAZARD_LABELS
            and passes_class_threshold(
                detection.label,
                detection.confidence,
                self.class_thresholds,
                self.conf,
            )
        ]
        if len(accepted) != len(detections):
            self.engine.logger.warning(
                "discarded %s low-altitude hazard detections with unsupported labels or low confidence",
                len(detections) - len(accepted),
            )
        return accepted, detections

    def preload(self) -> None:
        if self.engine._load_model() is None:
            raise RuntimeError("low-altitude hazards model did not preload")

    def warmup(self) -> None:
        self.engine.warmup()

    @staticmethod
    def _dummy_predictions(image: np.ndarray, image_name: str) -> list[RawDetection]:
        height, width = image.shape[:2]
        return [
            RawDetection(
                label="missile",
                confidence=0.45,
                bbox_xyxy=(width * 0.60, height * 0.48, width * 0.68, height * 0.58),
                metadata={"mode": "dummy", "image_name": image_name},
            ),
            RawDetection(
                label="crater_medium",
                confidence=0.51,
                bbox_xyxy=(width * 0.30, height * 0.35, width * 0.48, height * 0.55),
                metadata={"mode": "dummy", "image_name": image_name},
            ),
        ]

    @staticmethod
    def _normalize_label(label: str) -> str:
        return label.lower()
