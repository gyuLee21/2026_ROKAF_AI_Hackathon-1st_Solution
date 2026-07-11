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
class CandidateCrop:
    crop_id: str
    x0_px: int
    y0_px: int
    width_px: int
    height_px: int
    zones: list[str]
    image_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["image_path"] = str(self.image_path) if self.image_path else None
        return data


@dataclass
class CachedCandidateCrop:
    crop: CandidateCrop
    image: Any
    keypoints: Any = None
    descriptors: Any = None

    @property
    def feature_count(self) -> int:
        return len(self.keypoints or [])


@dataclass
class GeoMatchResult:
    ok: bool
    image_id: str
    registration_source: str | None = None
    best_crop_id: str | None = None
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
