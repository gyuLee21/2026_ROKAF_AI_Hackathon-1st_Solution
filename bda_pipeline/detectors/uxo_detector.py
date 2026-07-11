"""UXO detector."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bda_pipeline.core.models import Detection, HomographyResult
from bda_pipeline.detectors.base_detector import BaseDetector
from bda_pipeline.vision.zone_mapper import ZoneMapper


class UXODetector(BaseDetector):
    task_name = "uxo"

    def __init__(self, model_path: Path, imgsz: int, conf: float, class_map: dict, **kwargs):
        super().__init__(
            model_path,
            imgsz,
            conf,
            class_names={int(k): v for k, v in class_map.get("uxo", {}).get("classes", {}).items()},
            **kwargs,
        )

    def _dummy_predictions(
        self,
        image: np.ndarray,
        image_name: str,
        homography: HomographyResult,
        zone_mapper: ZoneMapper,
    ) -> list[Detection]:
        return [
            self._world_to_detection(
                (350.0, 280.0),
                image,
                image_name,
                homography,
                zone_mapper,
                label="missile",
                confidence=0.49,
            )
        ]

    def _postprocess(self, detections: list[Detection]) -> list[Detection]:
        allowed = {"cluster", "dumb", "missile"}
        accepted: list[Detection] = []
        for det in detections:
            det.label = det.label.lower()
            if det.label in allowed:
                accepted.append(det)
            else:
                self.logger.warning("discarding unsupported UXO class label=%s", det.label)
        return accepted
