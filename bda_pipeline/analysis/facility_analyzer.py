"""Facility status analysis."""

from __future__ import annotations

from bda_pipeline.core.models import Detection
from bda_pipeline.vision.zone_mapper import ZoneMapper


class FacilityAnalyzer:
    def __init__(self, zone_mapper: ZoneMapper, class_map: dict):
        self.zone_mapper = zone_mapper
        self.priority = class_map.get("facility", {}).get(
            "status_priority",
            {"fire": 3, "destroy": 2, "normal": 1},
        )
        self.default_status = class_map.get("facility", {}).get("default_missing_status", "normal")

    def summarize(self, detections: list[Detection]) -> list[dict[str, str]]:
        statuses = {
            zone: self.default_status
            for zone in sorted([z for z in self.zone_mapper.all_zones() if z.startswith("FA-")])
        }
        for det in detections:
            zone = det.zone or det.metadata.get("facility_id")
            status = det.status or "normal"
            if not zone or zone not in statuses:
                continue
            if self.priority.get(status, 0) > self.priority.get(statuses[zone], 0):
                statuses[zone] = status
        return [{"zone": zone, "status": status} for zone, status in sorted(statuses.items())]

