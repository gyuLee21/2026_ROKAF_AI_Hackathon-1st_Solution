"""Image loading and synthetic dry-run image generation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.exceptions import ImageLoadError


def load_image(path: Path) -> np.ndarray:
    try:
        import cv2
    except Exception as exc:
        raise ImageLoadError(f"OpenCV is required to load mission image: {path}: {exc}") from exc

    image = cv2.imread(str(path))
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

        path.parent.mkdir(parents=True, exist_ok=True)
        return bool(cv2.imwrite(str(path), image))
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
