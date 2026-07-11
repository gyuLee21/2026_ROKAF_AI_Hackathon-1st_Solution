"""SAHI-style sliced UXO detector for geolocated low-altitude images."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import RawDetection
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
        return self.engine.predict_raw(image, image_name)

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
        value = label.lower()
        if value == "misile":
            return "missile"
        return value if value in {"cluster", "dumb", "missile"} else "missile"
