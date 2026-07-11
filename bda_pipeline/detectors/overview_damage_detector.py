"""Four-class overview YOLO for crater sizes and facility fire on a full BEV."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bda_pipeline.core.models import Detection, HomographyResult
from bda_pipeline.detectors.base_detector import BaseDetector
from bda_pipeline.detectors.crater_sizing import crater_size_from_world_area, world_bbox_geometry
from bda_pipeline.vision.zone_mapper import ZoneMapper


class OverviewDamageDetector(BaseDetector):
    task_name = "overview_damage"

    def __init__(self, model_path: Path, imgsz: int, conf: float, class_map: dict, **kwargs):
        self.damage_config = class_map.get("overview_damage", {})
        self.size_config = class_map.get("crater", {}).get("size_by_area", {})
        self.crater_sizes = {
            str(label).lower(): str(size)
            for label, size in self.damage_config.get("crater_sizes", {}).items()
        }
        super().__init__(
            model_path,
            imgsz,
            conf,
            class_names={int(key): value for key, value in self.damage_config.get("classes", {}).items()},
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
        normalized = label.lower()
        if normalized == "fire":
            detection.task = "facility"
            detection.label = "facility"
            detection.status = "fire"
            detection.metadata["source"] = "overview_damage"
            return detection

        detection.task = "crater"
        geometry = world_bbox_geometry(bbox, homography)
        world_area = None
        if geometry is not None:
            world_area, polygon = geometry
            detection.metadata["bbox_world_area_cm2"] = world_area
            detection.metadata["bbox_world_polygon_cm"] = polygon
        detection.label = "crater"
        detection.size = self.crater_sizes.get(normalized)
        detection.metadata["source"] = "overview_damage"
        detection.metadata["source_class"] = normalized
        detection.metadata["size_source"] = "model_class"
        geometry_size = crater_size_from_world_area(world_area, self.size_config)
        detection.metadata["bbox_geometry_size_estimate"] = geometry_size
        detection.metadata["size_geometry_agrees"] = detection.size == geometry_size
        return detection

    def _dummy_predictions(
        self,
        image: np.ndarray,
        image_name: str,
        homography: HomographyResult,
        zone_mapper: ZoneMapper,
    ) -> list[Detection]:
        detection = self._world_to_detection(
            (75.0, 200.0),
            image,
            image_name,
            homography,
            zone_mapper,
            label="crater",
            confidence=0.51,
            size="medium",
            metadata={"mode": "dummy", "source": "overview_damage"},
        )
        detection.task = "crater"
        return [detection]

    def _postprocess(self, detections: list[Detection]) -> list[Detection]:
        accepted: list[Detection] = []
        for detection in detections:
            zone = detection.zone or ""
            if (
                detection.task == "crater"
                and detection.size in {"small", "medium", "big"}
                and zone.startswith(("RW-", "TW-"))
            ):
                accepted.append(detection)
            elif detection.task == "facility" and zone.startswith("FA-"):
                detection.metadata.setdefault("facility_id", zone)
                accepted.append(detection)
        return accepted
