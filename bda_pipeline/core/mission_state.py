"""Mutable mission state for event-driven image processing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from bda_pipeline.analysis.runway_analyzer import RunwayAnalyzer
from bda_pipeline.core.event_models import CandidateCrop, OverviewMap, UxoCluster, UxoObservation
from bda_pipeline.core.models import Detection, MissionResult
from bda_pipeline.vision.zone_mapper import ZoneMapper


UXO_CHANGED_JSONS = {"uxo_detect.json", "uxo_count.json"}
CRATER_CHANGED_JSONS = {"crater_detect.json", "crater_count.json", "runway_status.json"}
FACILITY_CHANGED_JSONS = {"facility_status.json"}


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _det_key(det: Detection) -> tuple:
    return (
        det.task,
        det.label,
        det.zone,
        det.size,
        det.status,
        tuple(round(v, 2) for v in (det.center_world or (0.0, 0.0))),
    )


@dataclass
class MissionState:
    mission_code: str
    zone_mapper: ZoneMapper
    class_map: dict
    uxo_merge_distance_cm: float = 30.0
    map_state: OverviewMap | None = None
    candidate_crops: list[CandidateCrop] = field(default_factory=list)
    pending_low_alt: list[Path] = field(default_factory=list)
    craters: list[Detection] = field(default_factory=list)
    facilities: list[Detection] = field(default_factory=list)
    uxo_clusters: list[UxoCluster] = field(default_factory=list)
    runway_available_length_m: int | float | None = None
    report_text: str | None = None
    warnings: list[str] = field(default_factory=list)

    def has_valid_map(self) -> bool:
        return self.map_state is not None and bool(self.candidate_crops)

    @property
    def map_version(self) -> int:
        return self.map_state.map_version if self.map_state else 0

    def update_map(self, map_state: OverviewMap, candidate_crops: list[CandidateCrop]) -> None:
        self.map_state = map_state
        self.candidate_crops = candidate_crops

    def add_pending_low_alt(self, path: Path) -> None:
        if path not in self.pending_low_alt:
            self.pending_low_alt.append(path)

    def pop_pending_low_alt(self) -> list[Path]:
        pending = list(self.pending_low_alt)
        self.pending_low_alt.clear()
        return pending

    def update_overview_detections(
        self,
        craters: list[Detection],
        facilities: list[Detection],
    ) -> set[str]:
        changed: set[str] = set()
        old_craters = {_det_key(det) for det in self.craters}
        old_facilities = {_det_key(det) for det in self.facilities}

        self.craters = craters
        self.facilities = facilities
        self.runway_available_length_m = RunwayAnalyzer(self.zone_mapper).available_length_m(self.craters)

        if {_det_key(det) for det in self.craters} != old_craters:
            changed |= CRATER_CHANGED_JSONS
        if {_det_key(det) for det in self.facilities} != old_facilities:
            changed |= FACILITY_CHANGED_JSONS
        return changed

    def update_uxos(self, observations: list[UxoObservation]) -> set[str]:
        changed = False
        for obs in observations:
            cluster = self._find_matching_uxo_cluster(obs)
            if cluster is None:
                cluster_id = f"UXO-{len(self.uxo_clusters) + 1:03d}"
                cluster = UxoCluster(
                    cluster_id=cluster_id,
                    zone=obs.zone,
                    uxo_type=obs.uxo_type,
                    confidence=obs.confidence,
                    center_world_cm=obs.center_world_cm,
                    best_observation=obs,
                    observations=[obs],
                    source_images=[obs.source_image],
                )
                self.uxo_clusters.append(cluster)
                changed = True
                continue

            before = (
                cluster.zone,
                cluster.uxo_type,
                round(cluster.confidence, 4),
                tuple(round(v, 2) for v in cluster.center_world_cm),
            )
            cluster.observations.append(obs)
            if obs.source_image not in cluster.source_images:
                cluster.source_images.append(obs.source_image)
            if self._is_better_uxo_observation(obs, cluster.best_observation):
                cluster.best_observation = obs
                cluster.confidence = obs.confidence
                cluster.uxo_type = obs.uxo_type
                cluster.zone = obs.zone
                cluster.center_world_cm = obs.center_world_cm
            after = (
                cluster.zone,
                cluster.uxo_type,
                round(cluster.confidence, 4),
                tuple(round(v, 2) for v in cluster.center_world_cm),
            )
            changed = changed or before != after
        return set(UXO_CHANGED_JSONS) if changed else set()

    def _find_matching_uxo_cluster(self, obs: UxoObservation) -> UxoCluster | None:
        for cluster in self.uxo_clusters:
            if cluster.zone != obs.zone:
                continue
            if _distance(cluster.center_world_cm, obs.center_world_cm) <= self.uxo_merge_distance_cm:
                return cluster
        return None

    def _is_better_uxo_observation(self, obs: UxoObservation, current: UxoObservation) -> bool:
        obs_score = (obs.inlier_count, obs.confidence, -float(obs.reprojection_error or 999.0))
        cur_score = (current.inlier_count, current.confidence, -float(current.reprojection_error or 999.0))
        return obs_score > cur_score

    def to_mission_result(self) -> MissionResult:
        uxos = [self._cluster_to_detection(cluster) for cluster in self.uxo_clusters]
        return MissionResult(
            mission_code=self.mission_code,
            craters=list(self.craters),
            facilities=list(self.facilities),
            uxos=uxos,
            runway_available_length_m=self.runway_available_length_m,
            report_text=self.report_text,
            warnings=list(self.warnings),
        )

    def _cluster_to_detection(self, cluster: UxoCluster) -> Detection:
        obs = cluster.best_observation
        return Detection(
            task="uxo",
            label=cluster.uxo_type,
            confidence=cluster.confidence,
            bbox_xyxy=obs.bbox_xyxy,
            center_px=obs.center_low_xy,
            center_world=cluster.center_world_cm,
            zone=cluster.zone,
            size=None,
            status=None,
            image_name=obs.source_image,
            metadata={
                "cluster_id": cluster.cluster_id,
                "source_images": list(cluster.source_images),
                "map_version": obs.map_version,
                "best_crop_id": obs.best_crop_id,
                "inlier_count": obs.inlier_count,
                "inlier_ratio": obs.inlier_ratio,
                "reprojection_error": obs.reprojection_error,
            },
        )
