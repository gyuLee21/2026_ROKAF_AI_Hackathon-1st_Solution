"""Facility close-up (oblique) damage detector.

Unlike the overview `FacilityDetector`, this does not identify which
building a shot belongs to by appearance (rejected: 일반건물1/2 look
identical) and does not compute its own zone via homography (oblique shots
break the ground-plane assumption). It only judges damage/no-damage and
resolves its zone from `MissionState.last_known_position`, which the event
pipeline updates from the last successful nadir registration.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.mission_state import MissionState
from bda_pipeline.core.models import Detection
from bda_pipeline.detectors.base_detector import BaseDetector
from bda_pipeline.vision.zone_mapper import ZoneMapper


class FacilityCloseupDetector(BaseDetector):
    task_name = "facility"

    def __init__(
        self,
        model_path: Path,
        imgsz: int,
        conf: float,
        class_map: dict,
        max_position_age_sec: float = 5.0,
        **kwargs,
    ):
        self.facility_closeup_config = class_map.get("facility_closeup", {})
        self.max_position_age_sec = float(max_position_age_sec)
        super().__init__(
            model_path,
            imgsz,
            conf,
            class_names={
                int(k): v
                for k, v in self.facility_closeup_config.get(
                    "classes", {0: "normal", 1: "damage"}
                ).items()
            },
            **kwargs,
        )

    def predict(  # type: ignore[override]
        self,
        image: np.ndarray,
        image_name: str,
        mission_state: MissionState,
        zone_mapper: ZoneMapper,
    ) -> list[Detection]:
        started = time.perf_counter()
        model = self._load_model()
        if model is None:
            detections = self._dummy_predictions(image, image_name, mission_state, zone_mapper)
        else:
            raw = model.predict(image, imgsz=self.imgsz, conf=self.conf, verbose=False)
            detections = []
            for result in raw:
                boxes = getattr(result, "boxes", None)
                if boxes is None:
                    continue
                for box in boxes:
                    xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    detections.append(
                        self._make_detection(
                            self._label_from_class(class_id),
                            confidence,
                            xyxy,  # type: ignore[arg-type]
                            image_name,
                            mission_state,
                            zone_mapper,
                        )
                    )
        elapsed = time.perf_counter() - started
        self.logger.info("%s_closeup detections=%s time=%.3fs", self.task_name, len(detections), elapsed)
        return self._postprocess(detections)

    def _resolve_zone(self, mission_state: MissionState, zone_mapper: ZoneMapper) -> str | None:
        world = mission_state.recent_known_position(self.max_position_age_sec)
        if world is None:
            self.logger.info(
                "facility_closeup: no zone resolved, last_known_position missing or stale "
                "(max_age_sec=%.1f)",
                self.max_position_age_sec,
            )
            return None
        zone = zone_mapper.point_to_zone(*world, allow_nearest=True)
        if zone is None or not zone.startswith("FA-"):
            self.logger.info(
                "facility_closeup: resolved position (%.1f, %.1f) is not in an FA- zone (zone=%s)",
                world[0],
                world[1],
                zone,
            )
            return None
        return zone

    def _make_detection(
        self,
        label: str,
        confidence: float,
        bbox: tuple[float, float, float, float],
        image_name: str,
        mission_state: MissionState,
        zone_mapper: ZoneMapper,
    ) -> Detection:
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        zone = self._resolve_zone(mission_state, zone_mapper)
        world = mission_state.recent_known_position(self.max_position_age_sec)
        return Detection(
            task=self.task_name,  # type: ignore[arg-type]
            label=label,
            confidence=float(confidence),
            bbox_xyxy=bbox,
            center_px=(float(cx), float(cy)),
            center_world=world,
            zone=zone,
            size=None,
            status=None,
            image_name=image_name,
            metadata={"mode": "yolo", "source": "facility_closeup"},
        )

    def _dummy_predictions(
        self,
        image: np.ndarray,
        image_name: str,
        mission_state: MissionState,
        zone_mapper: ZoneMapper,
    ) -> list[Detection]:
        zone = self._resolve_zone(mission_state, zone_mapper)
        if zone is None:
            return []
        world = mission_state.recent_known_position(self.max_position_age_sec)
        h, w = image.shape[:2]
        return [
            Detection(
                task=self.task_name,  # type: ignore[arg-type]
                label="normal",
                confidence=0.50,
                bbox_xyxy=(0.0, 0.0, float(w), float(h)),
                center_px=(w / 2.0, h / 2.0),
                center_world=world,
                zone=zone,
                size=None,
                status="normal",
                image_name=image_name,
                metadata={"mode": "dummy", "facility_id": zone, "source": "facility_closeup"},
            )
        ]

    def _postprocess(self, detections: list[Detection]) -> list[Detection]:
        label_to_status = {"normal": "normal", "damage": "destroy"}
        for det in detections:
            label = det.label.lower()
            det.status = det.status or label_to_status.get(label, "normal")
            det.label = "facility"
            if det.zone and det.zone.startswith("FA-"):
                det.metadata.setdefault("facility_id", det.zone)
        return detections
