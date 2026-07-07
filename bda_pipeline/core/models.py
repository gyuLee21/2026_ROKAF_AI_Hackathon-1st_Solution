"""Shared data models for detections and mission results."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


TaskName = Literal["crater", "facility", "uxo"]


@dataclass
class Detection:
    task: TaskName
    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    center_px: tuple[float, float]
    center_world: tuple[float, float] | None
    zone: str | None
    size: str | None
    status: str | None
    image_name: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ArucoMarker:
    marker_id: int
    corners_px: list[tuple[float, float]]
    center_px: tuple[float, float]


@dataclass
class HomographyResult:
    matrix: list[list[float]]
    inverse_matrix: list[list[float]]
    used_marker_ids: list[int]
    reprojection_error: float | None
    source_image_shape: tuple[int, int] | None
    timestamp: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MissionResult:
    mission_code: str
    craters: list[Detection] = field(default_factory=list)
    facilities: list[Detection] = field(default_factory=list)
    uxos: list[Detection] = field(default_factory=list)
    runway_available_length_m: int | float | None = None
    report_text: str | None = None
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
