"""SAHI detector for UXO and crater classes on a pinned overview BEV."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import RawDetection
from bda_pipeline.detectors.base_detector import normalize_class_thresholds, passes_class_threshold
from bda_pipeline.detectors.sahi_inference import SahiInferenceEngine
from bda_pipeline.detectors.sahi_low_alt_hazards_detector import LOW_ALT_HAZARD_LABELS


class SahiOverviewHazardsDetector:
    """Run the independent six-class overview model without affecting low-alt inference."""

    def __init__(
        self,
        model_path: Path,
        class_map: dict,
        config: dict[str, Any],
        dummy_if_missing: bool = False,
        logger: logging.Logger | None = None,
    ):
        self.conf = float(config.get("conf", 0.10))
        self.class_thresholds = normalize_class_thresholds(config.get("class_thresholds"))
        self.engine = SahiInferenceEngine(
            task_name="overview_hazards",
            model_path=model_path,
            class_names={
                int(key): value
                for key, value in class_map.get("overview_hazards", {}).get("classes", {}).items()
            },
            config=config,
            normalize_label=lambda label: label.lower(),
            dummy_factory=None,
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
                "discarded %s overview hazard detections with unsupported labels or low confidence",
                len(detections) - len(accepted),
            )
        return accepted, detections

    def preload(self) -> None:
        if self.engine._load_model() is None:
            raise RuntimeError("overview hazards model did not preload")

    def warmup(self) -> None:
        self.engine.warmup()
