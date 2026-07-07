"""Crater detector."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bda_pipeline.core.models import Detection, HomographyResult
from bda_pipeline.detectors.base_detector import BaseDetector
from bda_pipeline.vision.zone_mapper import ZoneMapper


class CraterDetector(BaseDetector):
    task_name = "crater"

    def __init__(self, model_path: Path, imgsz: int, conf: float, class_map: dict, **kwargs):
        super().__init__(
            model_path,
            imgsz,
            conf,
            class_names={int(k): v for k, v in class_map.get("crater", {}).get("classes", {}).items()},
            **kwargs,
        )
        self.size_config = class_map.get("crater", {}).get("size_by_area", {})

    def _dummy_predictions(
        self,
        image: np.ndarray,
        image_name: str,
        homography: HomographyResult,
        zone_mapper: ZoneMapper,
    ) -> list[Detection]:
        return [
            self._world_to_detection(
                (75.0, 200.0),
                image,
                image_name,
                homography,
                zone_mapper,
                label="crater",
                confidence=0.51,
                size="medium",
            )
        ]

    def _size_from_label_or_area(self, det: Detection) -> str:
        label = det.label.lower()
        for size in ("big", "medium", "small"):
            if size in label:
                return size
        x1, y1, x2, y2 = det.bbox_xyxy
        area = max((x2 - x1) * (y2 - y1), 0.0)
        if area <= float(self.size_config.get("small_max_area_cm2", 800)):
            return "small"
        if area <= float(self.size_config.get("medium_max_area_cm2", 1800)):
            return "medium"
        return "big"

    def _postprocess(self, detections: list[Detection]) -> list[Detection]:
        for det in detections:
            det.label = "crater"
            det.size = det.size or self._size_from_label_or_area(det)
        return detections

