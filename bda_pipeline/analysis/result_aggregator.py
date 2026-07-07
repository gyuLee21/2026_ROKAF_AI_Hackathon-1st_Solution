"""Aggregate detections from multiple images."""

from __future__ import annotations

from bda_pipeline.core.models import Detection, MissionResult


def _distance(a: tuple[float, float] | None, b: tuple[float, float] | None) -> float:
    if a is None or b is None:
        return 1e9
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


class ResultAggregator:
    def __init__(self, merge_distance_cm: float = 25.0):
        self.merge_distance_cm = merge_distance_cm

    def _merge_spatial(self, detections: list[Detection]) -> list[Detection]:
        merged: list[Detection] = []
        for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
            duplicate = any(
                det.task == cur.task
                and det.label == cur.label
                and det.zone == cur.zone
                and _distance(det.center_world, cur.center_world) <= self.merge_distance_cm
                for cur in merged
            )
            if not duplicate:
                merged.append(det)
        return merged

    def build_result(
        self,
        mission_code: str,
        craters: list[Detection],
        facilities: list[Detection],
        uxos: list[Detection],
        warnings: list[str] | None = None,
    ) -> MissionResult:
        return MissionResult(
            mission_code=mission_code,
            craters=self._merge_spatial(craters),
            facilities=self._merge_spatial(facilities),
            uxos=self._merge_spatial(uxos),
            warnings=warnings or [],
        )

