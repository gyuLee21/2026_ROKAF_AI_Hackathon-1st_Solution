"""Single-class overview fire detector for the full bird's-eye-view map."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bda_pipeline.core.models import Detection, HomographyResult
from bda_pipeline.detectors.base_detector import BaseDetector
from bda_pipeline.vision.zone_mapper import ZoneMapper


class OverviewFireDetector(BaseDetector):
    task_name = "overview_fire"

    def __init__(self, model_path: Path, imgsz: int, conf: float, class_map: dict, **kwargs):
        fire_config = class_map.get("overview_fire", {})
        super().__init__(
            model_path,
            imgsz,
            conf,
            class_names={int(key): value for key, value in fire_config.get("classes", {}).items()},
            **kwargs,
        )

    def _map_yolo_detection(
        self,
        label: str,
        confidence: float,
        bbox: tuple[float, float, float, float],
        image_name: str,
        homography: HomographyResult,
        zone_mapper: ZoneMapper,
    ) -> Detection:
        detection = super()._map_yolo_detection(
            label,
            confidence,
            bbox,
            image_name,
            homography,
            zone_mapper,
        )
        detection.task = "facility"
        detection.label = "facility"
        detection.status = "fire"
        detection.metadata.update({"source": "overview_fire", "source_class": label.lower()})
        return detection

    def _dummy_predictions(
        self,
        image: np.ndarray,
        image_name: str,
        homography: HomographyResult,
        zone_mapper: ZoneMapper,
    ) -> list[Detection]:
        detection = self._world_to_detection(
            zone_mapper.zone_center("FA-01"),
            image,
            image_name,
            homography,
            zone_mapper,
            label="facility",
            confidence=0.51,
            status="fire",
            metadata={"mode": "dummy", "source": "overview_fire", "source_class": "fire"},
        )
        detection.task = "facility"
        return [detection]

    def _postprocess(self, detections: list[Detection]) -> list[Detection]:
        accepted: list[Detection] = []
        for detection in detections:
            if detection.status == "fire" and (detection.zone or "").startswith("FA-"):
                detection.metadata.setdefault("facility_id", detection.zone)
                accepted.append(detection)
        return accepted
