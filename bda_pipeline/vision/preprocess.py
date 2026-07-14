"""Image loading and synthetic dry-run image generation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.calibration.camera_profile import CameraProfile, load_camera_profile
from bda_pipeline.core.exceptions import ImageLoadError


def load_image(path: Path) -> np.ndarray:
    try:
        import cv2
    except Exception as exc:
        raise ImageLoadError(f"OpenCV is required to load mission image: {path}: {exc}") from exc

    path = Path(path)
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except (OSError, ValueError):
        image = None
    if image is None:
        raise ImageLoadError(f"failed to read mission image: {path}")
    return image


def create_synthetic_field_image(width: int = 1000, height: int = 800) -> np.ndarray:
    image = np.full((height, width, 3), 230, dtype=np.uint8)
    runway_y1, runway_y2 = int(height * 0.40), int(height * 0.60)
    image[runway_y1:runway_y2, :, :] = 80
    image[int(height * 0.20) : runway_y1, :, :] = 120
    image[runway_y2 : int(height * 0.80), :, :] = 120
    return image


def save_image(path: Path, image: np.ndarray) -> bool:
    try:
        import cv2

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix or ".png"
        ok, encoded = cv2.imencode(suffix, image)
        if not ok:
            return False
        encoded.tofile(path)
        return True
    except Exception:
        return False


def undistort_if_configured(
    image: np.ndarray,
    config: dict[str, Any],
    logger: logging.Logger | None = None,
) -> np.ndarray:
    logger = logger or logging.getLogger("bda_pipeline")
    if not config.get("undistort_enabled", False):
        return image
    camera_profile = config.get("camera_profile")
    if not camera_profile:
        message = "undistort enabled but camera_profile is not configured"
        if config.get("required", False):
            raise RuntimeError(message)
        logger.warning("%s; using raw image", message)
        return image
    try:
        from bda_pipeline.calibration.undistort import undistort_with_profile_path

        return undistort_with_profile_path(
            image,
            Path(camera_profile),
            logger=logger,
            strict=bool(config.get("required", False)),
        )
    except Exception as exc:
        if config.get("required", False):
            raise RuntimeError(f"required undistort preprocessing failed: {exc}") from exc
        logger.warning("undistort preprocessing failed; using raw image: %s", exc)
        return image


class ImagePreprocessor:
    """Load calibration once and reuse OpenCV remap tables for fixed camera images."""

    def __init__(self, config: dict[str, Any], logger: logging.Logger | None = None):
        self.config = config
        self.logger = logger or logging.getLogger("bda_pipeline")
        self.enabled = bool(config.get("undistort_enabled", False))
        self.required = bool(config.get("required", False))
        self.profile: CameraProfile | None = None
        self._maps: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        if not self.enabled:
            return
        profile_path = config.get("camera_profile")
        if not profile_path:
            if self.required:
                raise RuntimeError("undistort enabled but camera_profile is not configured")
            self.logger.warning("undistort enabled without camera profile; raw images will be used")
            self.enabled = False
            return
        try:
            self.profile = load_camera_profile(Path(profile_path))
        except Exception as exc:
            if self.required:
                raise RuntimeError(f"camera profile load failed: {exc}") from exc
            self.logger.warning("camera profile load failed; raw images will be used: %s", exc)
            self.enabled = False

    @property
    def cached_map_count(self) -> int:
        return len(self._maps)

    def process(self, image: np.ndarray) -> np.ndarray:
        if not self.enabled or self.profile is None:
            return image
        warnings = self.profile.validate_image_shape(tuple(image.shape))
        if self.required and warnings:
            raise RuntimeError("; ".join(warnings))
        for warning in warnings:
            self.logger.warning(warning)
        height, width = image.shape[:2]
        key = (width, height)
        maps = self._maps.get(key)
        if maps is None:
            maps = self._build_maps(width, height)
            self._maps[key] = maps
            self.logger.info("camera undistort remap cached resolution=%sx%s", width, height)
        import cv2

        return cv2.remap(image, maps[0], maps[1], interpolation=cv2.INTER_LINEAR)

    def _build_maps(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        import cv2

        assert self.profile is not None
        camera_matrix = np.asarray(self.profile.camera_matrix, dtype=np.float64)
        distortion = np.asarray(self.profile.distortion_coeffs, dtype=np.float64)
        return cv2.initUndistortRectifyMap(
            camera_matrix,
            distortion,
            None,
            camera_matrix,
            (width, height),
            cv2.CV_32FC1,
        )
