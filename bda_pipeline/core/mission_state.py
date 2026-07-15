"""Mutable mission state for event-driven image processing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from bda_pipeline.analysis.crater_analyzer import CraterAnalyzer
from bda_pipeline.analysis.runway_analyzer import RunwayAnalyzer
from bda_pipeline.core.event_models import (
    FacilityCloseupTarget,
    OverviewMap,
    UxoCluster,
    UxoObservation,
)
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
    uxo_one_per_zone: bool = True
    map_state: OverviewMap | None = None
    pending_low_alt: list[Path] = field(default_factory=list)
    low_alt_hazards_observed: bool = False
    craters: list[Detection] = field(default_factory=list)
    facilities: list[Detection] = field(default_factory=list)
    uxo_clusters: list[UxoCluster] = field(default_factory=list)
    runway_available_length_m: int | float | None = None
    report_text: str | None = None
    warnings: list[str] = field(default_factory=list)
    pending_facility_closeup: FacilityCloseupTarget | None = None

    def has_valid_map(self) -> bool:
        return self.map_state is not None

    @property
    def map_version(self) -> int:
        return self.map_state.map_version if self.map_state else 0

    def update_map(self, map_state: OverviewMap) -> None:
        self.map_state = map_state

    def add_pending_low_alt(self, path: Path) -> None:
        if path not in self.pending_low_alt:
            self.pending_low_alt.append(path)

    def pop_pending_low_alt(self) -> list[Path]:
        pending = list(self.pending_low_alt)
        self.pending_low_alt.clear()
        return pending

    def arm_facility_closeup(
        self,
        zone: str,
        world_cm: tuple[float, float],
        source_image_id: str,
    ) -> FacilityCloseupTarget:
        if not zone.startswith("FA-"):
            raise ValueError(f"facility close-up target must be an FA zone: {zone}")
        target = FacilityCloseupTarget(
            zone=zone,
            world_cm=(float(world_cm[0]), float(world_cm[1])),
            source_image_id=source_image_id,
            map_version=self.map_version,
        )
        self.pending_facility_closeup = target
        return target

    def consume_facility_closeup(self) -> FacilityCloseupTarget | None:
        target = self.pending_facility_closeup
        self.pending_facility_closeup = None
        return target

    def _facility_status_priority(self) -> dict[str, int]:
        """rules-summary.md: 파손과 화재가 동시 발생한 시설물은 화재로 최종 판정."""
        return self.class_map.get("facility", {}).get(
            "status_priority", {"fire": 3, "destroy": 2, "normal": 1}
        )

    def apply_facility_closeup(self, zone: str, status: str) -> set[str]:
        """Merge a facility close-up damage observation into an FA-xx zone's status.

        Reuses the existing fire > destroy > normal priority: a lower-priority
        status never downgrades an already-worse recorded status.
        """
        priority = self._facility_status_priority()
        existing = next((det for det in self.facilities if det.zone == zone), None)
        if existing is None:
            self.facilities.append(
                Detection(
                    task="facility",
                    label="facility",
                    confidence=0.5,
                    bbox_xyxy=(0.0, 0.0, 0.0, 0.0),
                    center_px=(0.0, 0.0),
                    center_world=self.zone_mapper.zone_center(zone),
                    zone=zone,
                    size=None,
                    status=status,
                    image_name="",
                    metadata={"source": "facility_closeup"},
                )
            )
            return set(FACILITY_CHANGED_JSONS)
        current_rank = priority.get(existing.status or "normal", 1)
        new_rank = priority.get(status, 1)
        if new_rank <= current_rank:
            return set()
        existing.status = status
        existing.metadata["source"] = "facility_closeup"
        return set(FACILITY_CHANGED_JSONS)

    def _merge_facility_classifications(self, new_facilities: list[Detection]) -> list[Detection]:
        """Merge a fresh overview facility pass into existing per-zone state by priority.

        Overview (top-down) can't see side damage or fire, so a later overview
        pass reporting "normal" for a zone must not erase a higher-priority
        status (destroy/fire) already recorded for that zone by facility_closeup
        or an earlier overview pass — same fire > destroy > normal rule as
        apply_facility_closeup, just applied on the overview-refresh path.
        """
        priority = self._facility_status_priority()
        merged: dict[str, Detection] = {det.zone: det for det in self.facilities if det.zone}
        for det in new_facilities:
            if not det.zone:
                continue
            existing = merged.get(det.zone)
            if existing is None:
                merged[det.zone] = det
                continue
            existing_rank = priority.get(existing.status or "normal", 1)
            new_rank = priority.get(det.status or "normal", 1)
            merged[det.zone] = det if new_rank >= existing_rank else existing
        unzoned = [det for det in new_facilities if not det.zone]
        return list(merged.values()) + unzoned

    def update_overview_classifications(self, facilities: list[Detection]) -> set[str]:
        """Merge accepted top-view fire and damage classifications by priority."""
        old_facilities = {_det_key(detection) for detection in self.facilities}
        self.facilities = self._merge_facility_classifications(facilities)
        if {_det_key(detection) for detection in self.facilities} != old_facilities:
            return set(FACILITY_CHANGED_JSONS)
        return set()

    def update_overview_fire_classifications(self, facilities: list[Detection]) -> set[str]:
        """Backward-compatible alias for callers that only provide fire results."""
        return self.update_overview_classifications(facilities)

    def begin_hazards_observation(self) -> set[str]:
        """Publish zero-result baselines after a valid overview or low-alt hazard pass."""
        if self.low_alt_hazards_observed:
            return set()
        self.low_alt_hazards_observed = True
        self.runway_available_length_m = RunwayAnalyzer(self.zone_mapper).available_length_m(self.craters)
        return set(CRATER_CHANGED_JSONS | UXO_CHANGED_JSONS)

    def begin_low_alt_hazards_observation(self) -> set[str]:
        """Backward-compatible alias for the original low-alt-only lifecycle."""
        return self.begin_hazards_observation()

    @staticmethod
    def _crater_observation_score(detection: Detection) -> tuple[int, float, float]:
        metadata = detection.metadata
        inliers = int(metadata.get("inlier_count", 0))
        reprojection_error = metadata.get("reprojection_error")
        error_score = -float(reprojection_error if reprojection_error is not None else 999.0)
        return inliers, float(detection.confidence), error_score

    def update_craters(self, detections: list[Detection]) -> set[str]:
        """Monotonically merge geolocated overview and low-altitude crater observations."""
        old_craters = {_det_key(detection) for detection in self.craters}
        old_runway = self.runway_available_length_m
        merged: dict[str, Detection] = {
            detection.zone: detection
            for detection in self.craters
            if detection.zone and detection.zone.startswith(("RW-", "TW-"))
        }
        for detection in detections:
            zone = detection.zone or ""
            if not zone.startswith(("RW-", "TW-")) or detection.size not in {"small", "medium", "big"}:
                continue
            current = merged.get(zone)
            if current is None or self._crater_observation_score(detection) > self._crater_observation_score(current):
                merged[zone] = detection

        selected = sorted(
            merged.values(),
            key=self._crater_observation_score,
            reverse=True,
        )[: CraterAnalyzer.max_detections]
        self.craters = sorted(selected, key=lambda detection: detection.zone or "")
        self.runway_available_length_m = RunwayAnalyzer(self.zone_mapper).available_length_m(self.craters)

        if {_det_key(detection) for detection in self.craters} != old_craters:
            return set(CRATER_CHANGED_JSONS)
        if self.runway_available_length_m != old_runway:
            return set(CRATER_CHANGED_JSONS)
        return set()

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
            if self.uxo_one_per_zone:
                return cluster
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
                "registration_source": obs.registration_source,
                "inlier_count": obs.inlier_count,
                "inlier_ratio": obs.inlier_ratio,
                "reprojection_error": obs.reprojection_error,
            },
        )
