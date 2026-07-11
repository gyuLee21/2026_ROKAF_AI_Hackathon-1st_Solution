"""Crater detector."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bda_pipeline.core.models import Detection, HomographyResult
from bda_pipeline.detectors.base_detector import BaseDetector
from bda_pipeline.detectors.crater_sizing import crater_size_from_world_area, world_bbox_geometry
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
        geometry = world_bbox_geometry(bbox, homography)
        if geometry is not None:
            world_area, polygon = geometry
            detection.metadata["bbox_world_area_cm2"] = world_area
            detection.metadata["bbox_world_polygon_cm"] = polygon
        return detection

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

    def _size_from_world_area(self, det: Detection) -> str:
        area = det.metadata.get("bbox_world_area_cm2")
        return crater_size_from_world_area(float(area) if area is not None else None, self.size_config)

    def _postprocess(self, detections: list[Detection]) -> list[Detection]:
        for det in detections:
            det.size = det.size or self._size_from_world_area(det)
            det.label = "crater"
        return detections
