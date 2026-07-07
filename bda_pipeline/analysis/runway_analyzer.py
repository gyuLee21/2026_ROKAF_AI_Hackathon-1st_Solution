"""Runway availability analysis."""

from __future__ import annotations

from bda_pipeline.core.models import Detection
from bda_pipeline.vision.zone_mapper import ZoneMapper


class RunwayAnalyzer:
    def __init__(self, zone_mapper: ZoneMapper):
        self.zone_mapper = zone_mapper

    def available_length_m(self, craters: list[Detection]) -> int:
        """Return the longest continuous usable runway length in real meters."""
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
        field_cfg = self.zone_mapper.field_map.get("field", {})
        real_width_m = float(field_cfg.get("real_width_m", 3000))
        segment_m = real_width_m / len(runway_zones)
        return int(round(best_run * segment_m))
