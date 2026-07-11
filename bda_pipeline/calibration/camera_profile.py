"""Camera profile persistence for lens undistortion."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class CameraProfile:
    name: str
    image_width: int
    image_height: int
    camera_matrix: list[list[float]]
    distortion_coeffs: list[float]
    reprojection_error: float | None = None
    board_type: str | None = None
    board_width: int | None = None
    board_height: int | None = None
    square_size_mm: float | None = None
    source_image_count: int | None = None
    calibrated_at: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"camera": asdict(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraProfile":
        payload = data.get("camera", data)
        return cls(
            name=str(payload["name"]),
            image_width=int(payload["image_width"]),
            image_height=int(payload["image_height"]),
            camera_matrix=[[float(v) for v in row] for row in payload["camera_matrix"]],
            distortion_coeffs=[float(v) for v in payload["distortion_coeffs"]],
            reprojection_error=(
                float(payload["reprojection_error"]) if payload.get("reprojection_error") is not None else None
            ),
            board_type=payload.get("board_type"),
            board_width=int(payload["board_width"]) if payload.get("board_width") is not None else None,
            board_height=int(payload["board_height"]) if payload.get("board_height") is not None else None,
            square_size_mm=float(payload["square_size_mm"]) if payload.get("square_size_mm") is not None else None,
            source_image_count=(
                int(payload["source_image_count"]) if payload.get("source_image_count") is not None else None
            ),
            calibrated_at=payload.get("calibrated_at"),
            metadata=dict(payload.get("metadata", {})),
        )

    def validate_image_shape(self, image_shape: tuple[int, ...]) -> list[str]:
        height = int(image_shape[0])
        width = int(image_shape[1])
        warnings: list[str] = []
        if width != self.image_width or height != self.image_height:
            warnings.append(
                f"camera profile image size {self.image_width}x{self.image_height} "
                f"does not match input {width}x{height}"
            )
        return warnings


def load_camera_profile(path: str | Path) -> CameraProfile:
    profile_path = Path(path)
    with profile_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return CameraProfile.from_dict(data)


def save_camera_profile(profile: CameraProfile, path: str | Path) -> Path:
    profile_path = Path(path)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    with profile_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(profile.to_dict(), f, allow_unicode=True, sort_keys=False)
    return profile_path


def camera_profile_exists(path: str | Path) -> bool:
    return Path(path).is_file()

