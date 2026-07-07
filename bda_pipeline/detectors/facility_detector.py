"""Facility status detector."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bda_pipeline.core.models import Detection, HomographyResult
from bda_pipeline.detectors.base_detector import BaseDetector
from bda_pipeline.vision.zone_mapper import ZoneMapper


class FacilityDetector(BaseDetector):
    task_name = "facility"

    def __init__(self, model_path: Path, imgsz: int, conf: float, class_map: dict, **kwargs):
        self.facility_config = class_map.get("facility", {})
        super().__init__(
            model_path,
            imgsz,
            conf,
            class_names={int(k): v for k, v in self.facility_config.get("classes", {}).items()},
            **kwargs,
        )

    def _dummy_predictions(
        self,
        image: np.ndarray,
        image_name: str,
        homography: HomographyResult,
        zone_mapper: ZoneMapper,
    ) -> list[Detection]:
        detections: list[Detection] = []
        for zone in sorted([z for z in zone_mapper.all_zones() if z.startswith("FA-")]):
            world = zone_mapper.zone_center(zone)
            detections.append(
                self._world_to_detection(
                    world,
                    image,
                    image_name,
                    homography,
                    zone_mapper,
                    label="facility",
                    confidence=0.50,
                    status=self.facility_config.get("default_missing_status", "normal"),
                    metadata={"mode": "dummy", "facility_id": zone},
                )
            )
        return detections

    def _postprocess(self, detections: list[Detection]) -> list[Detection]:
        allowed = {"normal", "destroy", "fire"}
        for det in detections:
            label = det.label.lower()
            det.status = det.status or (label if label in allowed else "normal")
            det.label = "facility"
            if det.zone and det.zone.startswith("FA-"):
                det.metadata.setdefault("facility_id", det.zone)
        return detections

