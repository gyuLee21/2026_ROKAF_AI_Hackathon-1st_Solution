"""Checkerboard camera calibration for DJI Neo2 and similar cameras."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from bda_pipeline.calibration.camera_profile import CameraProfile
from bda_pipeline.core.time_utils import iso_timestamp
from bda_pipeline.vision.preprocess import save_image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


class CameraCalibrationError(RuntimeError):
    """Raised when calibration cannot be completed from the provided images."""


def find_calibration_images(images_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def calibrate_checkerboard_camera(
    image_paths: list[Path],
    camera_name: str,
    board_width: int,
    board_height: int,
    square_size_mm: float,
    min_images: int = 15,
    debug_dir: Path | None = None,
    logger: logging.Logger | None = None,
) -> CameraProfile:
    logger = logger or logging.getLogger("bda_pipeline")
    if not image_paths:
        raise CameraCalibrationError("no calibration images found")

    try:
        import cv2
    except Exception as exc:
        raise CameraCalibrationError(f"OpenCV is required for camera calibration: {exc}") from exc

    pattern_size = (int(board_width), int(board_height))
    objp = np.zeros((board_width * board_height, 3), np.float32)
    objp[:, :2] = np.mgrid[0:board_width, 0:board_height].T.reshape(-1, 2)
    objp *= float(square_size_mm)

    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None
    used_images: list[str] = []
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    for path in image_paths:
        image = cv2.imread(str(path))
        if image is None:
            logger.warning("skip unreadable calibration image: %s", path)
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        current_size = (int(gray.shape[1]), int(gray.shape[0]))
        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            logger.warning("skip image with mismatched size %s expected=%s path=%s", current_size, image_size, path)
            continue

        ok, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if not ok:
            logger.warning("checkerboard corners not found: %s", path.name)
            continue
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        object_points.append(objp.copy())
        image_points.append(refined)
        used_images.append(path.name)

        if debug_dir is not None:
            debug_image = image.copy()
            cv2.drawChessboardCorners(debug_image, pattern_size, refined, ok)
            save_image(debug_dir / f"{path.stem}_corners{path.suffix}", debug_image)

    if image_size is None:
        raise CameraCalibrationError("no readable calibration images found")
    if len(object_points) < min_images:
        raise CameraCalibrationError(
            f"not enough valid calibration images: {len(object_points)} found, {min_images} required"
        )

    rms, camera_matrix, distortion_coeffs, _rvecs, _tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )
    reprojection_error = _mean_reprojection_error(
        object_points,
        image_points,
        _rvecs,
        _tvecs,
        camera_matrix,
        distortion_coeffs,
    )
    return CameraProfile(
        name=camera_name,
        image_width=image_size[0],
        image_height=image_size[1],
        camera_matrix=camera_matrix.astype(float).tolist(),
        distortion_coeffs=distortion_coeffs.reshape(-1).astype(float).tolist(),
        reprojection_error=float(reprojection_error if reprojection_error is not None else rms),
        board_type="checkerboard",
        board_width=int(board_width),
        board_height=int(board_height),
        square_size_mm=float(square_size_mm),
        source_image_count=len(object_points),
        calibrated_at=iso_timestamp(),
        metadata={"used_images": used_images, "opencv_rms": float(rms)},
    )


def _mean_reprojection_error(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    rvecs,
    tvecs,
    camera_matrix,
    distortion_coeffs,
) -> float | None:
    try:
        import cv2

        total_error = 0.0
        total_points = 0
        for objp, imgp, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
            projected, _ = cv2.projectPoints(objp, rvec, tvec, camera_matrix, distortion_coeffs)
            error = cv2.norm(imgp, projected, cv2.NORM_L2)
            total_error += error * error
            total_points += len(objp)
        if total_points == 0:
            return None
        return float(np.sqrt(total_error / total_points))
    except Exception:
        return None
