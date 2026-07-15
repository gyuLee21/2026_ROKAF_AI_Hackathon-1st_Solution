"""Data models for image-by-image event processing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ImageRecord:
    image_id: str
    image_name: str
    path: Path | None
    timestamp: str


@dataclass
class OverviewMap:
    map_version: int
    source_image_id: str
    bev_image_path: Path | None
    width_px: int
    height_px: int
    scale_px_per_cm: float
    h_overview_to_world_cm: list[list[float]]
    h_overview_to_bev_px: list[list[float]]
    aruco_ids: list[int]
    sharpness: float | None = None
    reprojection_error: float | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["bev_image_path"] = str(self.bev_image_path) if self.bev_image_path else None
        return data


@dataclass
class GlobalMapFeatures:
    map_version: int
    keypoints: Any
    descriptors: Any
    feature_count: int


@dataclass
class GeoMatchResult:
    ok: bool
    image_id: str
    registration_source: str | None = None
    h_low_to_world_cm: list[list[float]] | None = None
    h_low_to_bev_px: list[list[float]] | None = None
    inlier_count: int = 0
    inlier_ratio: float = 0.0
    reprojection_error: float | None = None
    footprint_ok: bool = False
    reason: str | None = None
    debug: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FacilityCloseupTarget:
    zone: str
    world_cm: tuple[float, float]
    source_image_id: str
    map_version: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RawDetection:
    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClassificationPrediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    accepted: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Existing close-up callers use the older domain-specific name. Both overview
# fire and close-up condition classification now share the same result contract.
FacilityConditionPrediction = ClassificationPrediction


@dataclass
class FacilityRoiCrop:
    zone: str
    crop_index: int
    world_bbox_cm: tuple[float, float, float, float]
    bev_bbox_xyxy: tuple[int, int, int, int]
    padding_ltrb: tuple[int, int, int, int]
    image: Any = field(repr=False, compare=False)
    source_overview_id: str | None = None
    map_version: int | None = None
    classification: ClassificationPrediction | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone": self.zone,
            "crop_index": self.crop_index,
            "world_bbox_cm": self.world_bbox_cm,
            "bev_bbox_xyxy": self.bev_bbox_xyxy,
            "padding_ltrb": self.padding_ltrb,
            "source_overview_id": self.source_overview_id,
            "map_version": self.map_version,
            "classification": self.classification.to_dict() if self.classification else None,
        }


@dataclass
class OverviewFireResult:
    image_name: str
    crops: list[FacilityRoiCrop]
    detections: list[Any]
    uncertain_zones: list[str]
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return len(self.crops) == 6 and not self.uncertain_zones

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_name": self.image_name,
            "complete": self.complete,
            "uncertain_zones": list(self.uncertain_zones),
            "crops": [crop.to_dict() for crop in self.crops],
            "detections": [item.to_dict() for item in self.detections],
            "timings": dict(self.timings),
        }


@dataclass
class OverviewDamageResult:
    image_name: str
    predictions: dict[str, ClassificationPrediction]
    detections: list[Any]
    uncertain_zones: list[str]
    timings: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_name": self.image_name,
            "predictions": {
                zone: prediction.to_dict() for zone, prediction in self.predictions.items()
            },
            "detections": [item.to_dict() for item in self.detections],
            "uncertain_zones": list(self.uncertain_zones),
            "timings": dict(self.timings),
        }


@dataclass
class FacilityCloseupResult:
    image_name: str
    target: FacilityCloseupTarget
    building_candidates: list[RawDetection]
    selected_bbox: tuple[float, float, float, float] | None
    crop_bbox: tuple[float, float, float, float]
    fallback_used: bool
    fallback_reason: str | None
    classification: ClassificationPrediction | None
    final_detection: Any | None
    timings: dict[str, float] = field(default_factory=dict)
    classification_padding: tuple[int, int, int, int] = (0, 0, 0, 0)
    classification_crop: Any | None = field(default=None, repr=False, compare=False)
    building_diagnostic_candidates: list[RawDetection] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_name": self.image_name,
            "target": self.target.to_dict(),
            "building_candidates": [candidate.to_dict() for candidate in self.building_candidates],
            "building_diagnostic_candidates": [
                candidate.to_dict() for candidate in self.building_diagnostic_candidates
            ],
            "selected_bbox": self.selected_bbox,
            "crop_bbox": self.crop_bbox,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "classification": self.classification.to_dict() if self.classification else None,
            "final_detection": self.final_detection.to_dict() if self.final_detection else None,
            "timings": dict(self.timings),
            "classification_padding_ltrb": self.classification_padding,
        }


@dataclass
class UxoObservation:
    uxo_type: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    center_low_xy: tuple[float, float]
    center_world_cm: tuple[float, float]
    zone: str
    source_image: str
    map_version: int
    registration_source: str | None
    inlier_count: int
    inlier_ratio: float
    reprojection_error: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UxoCluster:
    cluster_id: str
    zone: str
    uxo_type: str
    confidence: float
    center_world_cm: tuple[float, float]
    best_observation: UxoObservation
    observations: list[UxoObservation] = field(default_factory=list)
    source_images: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
