"""Runway availability analysis."""

from __future__ import annotations

from bda_pipeline.core.models import Detection
from bda_pipeline.vision.zone_mapper import ZoneMapper


class RunwayAnalyzer:
    def __init__(self, zone_mapper: ZoneMapper):
        self.zone_mapper = zone_mapper

    def available_length_cm(self, craters: list[Detection]) -> int:
        runway_zones = sorted([z for z in self.zone_mapper.all_zones() if z.startswith("RW-")])
        damaged = {det.zone for det in craters if det.zone and det.zone.startswith("RW-")}
        best_run = 0
        current = 0
        for zone in runway_zones:
            if zone in damaged:
                current = 0
            else:
                current += 1
                best_run = max(best_run, current)
        if not runway_zones:
            return 0
        first_center = self.zone_mapper.zone_center(runway_zones[0])
        second_center = self.zone_mapper.zone_center(runway_zones[1]) if len(runway_zones) > 1 else first_center
        segment_cm = abs(second_center[0] - first_center[0]) if len(runway_zones) > 1 else 50.0
        return int(round(best_run * segment_cm))

