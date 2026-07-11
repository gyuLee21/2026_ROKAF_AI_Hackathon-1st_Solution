"""Map field coordinates to competition zone names."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any


Point = tuple[float, float]
Polygon = list[Point]


def _point_in_polygon(x: float, y: float, polygon: Polygon) -> bool:
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        on_edge = (
            min(yi, yj) <= y <= max(yi, yj)
            and min(xi, xj) <= x <= max(xi, xj)
            and abs((yj - yi) * (x - xi) - (xj - xi) * (y - yi)) < 1e-9
        )
        if on_edge:
            return True
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


class ZoneMapper:
    def __init__(self, field_map: dict[str, Any], nearest_zone_max_distance_cm: float | None = None):
        self.field_map = field_map
        self.nearest_zone_max_distance_cm = nearest_zone_max_distance_cm
        self.zones: dict[str, dict[str, Polygon]] = {}
        for group, zones in field_map.get("zones", {}).items():
            self.zones[group] = {
                name: [(float(x), float(y)) for x, y in points]
                for name, points in zones.items()
            }

    def point_to_zone(self, x_cm: float, y_cm: float, *, allow_nearest: bool = False) -> str | None:
        for group in self.zones:
            for name, polygon in self.zones[group].items():
                if _point_in_polygon(x_cm, y_cm, polygon):
                    return name
        return self._nearest_zone_fallback(x_cm, y_cm) if allow_nearest else None

    def _nearest_zone_fallback(self, x_cm: float, y_cm: float) -> str | None:
        if not self.nearest_zone_max_distance_cm:
            return None
        nearest_name = None
        nearest_dist = None
        for name in self.all_zones():
            cx, cy = self.zone_center(name)
            dist = math.hypot(x_cm - cx, y_cm - cy)
            if nearest_dist is None or dist < nearest_dist:
                nearest_dist = dist
                nearest_name = name
        if nearest_name is not None and nearest_dist <= self.nearest_zone_max_distance_cm:
            return nearest_name
        return None

    def point_to_zone_group(self, x_cm: float, y_cm: float) -> str | None:
        for group, zones in self.zones.items():
            for polygon in zones.values():
                if _point_in_polygon(x_cm, y_cm, polygon):
                    return group
        return None

    def zone_center(self, zone_name: str) -> tuple[float, float]:
        for zones in self.zones.values():
            if zone_name in zones:
                polygon = zones[zone_name]
                return (
                    sum(p[0] for p in polygon) / len(polygon),
                    sum(p[1] for p in polygon) / len(polygon),
                )
        raise KeyError(f"unknown zone: {zone_name}")

    def all_zones(self) -> list[str]:
        names: list[str] = []
        for zones in self.zones.values():
            names.extend(zones.keys())
        return names

    def zones_by_prefix(self, prefix: str) -> Iterable[str]:
        return [name for name in self.all_zones() if name.startswith(prefix)]

