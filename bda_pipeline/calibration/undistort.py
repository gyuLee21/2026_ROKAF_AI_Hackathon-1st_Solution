"""Apply stored camera profiles to images."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from bda_pipeline.calibration.camera_profile import CameraProfile, load_camera_profile
from bda_pipeline.vision.preprocess import load_image, save_image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def undistort_image(
    image: np.ndarray,
    profile: CameraProfile,
    logger: logging.Logger | None = None,
    strict: bool = False,
) -> np.ndarray:
    logger = logger or logging.getLogger("bda_pipeline")
    shape_warnings = profile.validate_image_shape(tuple(image.shape))
    if strict and shape_warnings:
        raise RuntimeError("; ".join(shape_warnings))
    for warning in shape_warnings:
        logger.warning(warning)
    try:
        import cv2

        camera_matrix = np.array(profile.camera_matrix, dtype=float)
        distortion_coeffs = np.array(profile.distortion_coeffs, dtype=float)
        return cv2.undistort(image, camera_matrix, distortion_coeffs)
    except Exception as exc:
        if strict:
            raise RuntimeError(f"undistort failed: {exc}") from exc
        logger.warning("undistort failed; using raw image: %s", exc)
        return image


def undistort_with_profile_path(
    image: np.ndarray,
    profile_path: str | Path,
    logger: logging.Logger | None = None,
    strict: bool = False,
) -> np.ndarray:
    logger = logger or logging.getLogger("bda_pipeline")
    try:
        profile = load_camera_profile(profile_path)
    except Exception as exc:
        if strict:
            raise RuntimeError(f"camera profile load failed: {exc}") from exc
        logger.warning("camera profile load failed; using raw image: %s", exc)
        return image
    return undistort_image(image, profile, logger=logger, strict=strict)


def iter_image_files(input_dir: Path, recursive: bool = False) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    return sorted(
        path
        for path in input_dir.glob(pattern)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def undistort_image_folder(
    input_dir: Path,
    output_dir: Path,
    profile: CameraProfile,
    recursive: bool = False,
    overwrite: bool = False,
    logger: logging.Logger | None = None,
) -> list[Path]:
    logger = logger or logging.getLogger("bda_pipeline")
    written: list[Path] = []
    for src in iter_image_files(input_dir, recursive=recursive):
        relative = src.relative_to(input_dir)
        dst = output_dir / relative
        if dst.exists() and not overwrite:
            logger.info("skip existing undistorted image %s", dst)
            continue
        image = load_image(src)
        undistorted = undistort_image(image, profile, logger=logger)
        if save_image(dst, undistorted):
            written.append(dst)
    return written
