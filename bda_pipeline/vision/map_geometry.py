"""Homography and map-coordinate helpers."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def world_to_bev_matrix(scale_px_per_cm: float) -> np.ndarray:
    return np.array(
        [
            [float(scale_px_per_cm), 0.0, 0.0],
            [0.0, float(scale_px_per_cm), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def matrix_to_list(matrix: np.ndarray) -> list[list[float]]:
    return matrix.astype(float).tolist()


def transform_point(matrix: list[list[float]] | np.ndarray, point: tuple[float, float]) -> tuple[float, float]:
    h = np.array(matrix, dtype=float)
    vec = h @ np.array([point[0], point[1], 1.0], dtype=float)
    denom = vec[2] if abs(vec[2]) > 1e-12 else 1.0
    return float(vec[0] / denom), float(vec[1] / denom)


def transform_polygon(
    matrix: list[list[float]] | np.ndarray,
    polygon: Iterable[tuple[float, float]],
) -> list[tuple[float, float]]:
    return [transform_point(matrix, point) for point in polygon]


def invert_homography(matrix: list[list[float]] | np.ndarray) -> np.ndarray:
    return np.linalg.inv(np.array(matrix, dtype=float))


def mean_reprojection_error(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    matrix: np.ndarray,
    inlier_mask: np.ndarray | None = None,
) -> float | None:
    if src_pts.size == 0 or dst_pts.size == 0:
        return None
    points = src_pts.reshape(-1, 1, 2).astype(np.float32)
    try:
        import cv2

        projected = cv2.perspectiveTransform(points, matrix).reshape(-1, 2)
    except Exception:
        projected = np.array([transform_point(matrix, tuple(p)) for p in src_pts.reshape(-1, 2)])
    dst = dst_pts.reshape(-1, 2)
    errors = np.linalg.norm(projected - dst, axis=1)
    if inlier_mask is not None:
        mask = inlier_mask.reshape(-1).astype(bool)
        errors = errors[mask]
    if errors.size == 0:
        return None
    return float(np.mean(errors))


def projected_footprint_ok(
    matrix: list[list[float]] | np.ndarray,
    image_shape: tuple[int, int] | tuple[int, int, int],
    map_width_px: int,
    map_height_px: int,
    margin_px: float,
) -> bool:
    h, w = int(image_shape[0]), int(image_shape[1])
    corners = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
    projected = transform_polygon(matrix, corners)
    if any(not (math.isfinite(x) and math.isfinite(y)) for x, y in projected):
        return False
    xs = [p[0] for p in projected]
    ys = [p[1] for p in projected]
    return (
        min(xs) >= -margin_px
        and min(ys) >= -margin_px
        and max(xs) <= map_width_px + margin_px
        and max(ys) <= map_height_px + margin_px
    )


def inlier_coverage_ratio(
    src_pts: np.ndarray,
    inlier_mask: np.ndarray | None,
    image_shape: tuple[int, int] | tuple[int, int, int],
) -> float | None:
    """Fraction of the image area spanned by the inlier keypoints' bounding box.

    Low values mean inliers are clumped into a corner/edge/strip of the frame
    (e.g. a sliver of runway visible at the bottom of an oblique close-up shot)
    rather than spread across the frame, which is what a genuine nadir match
    against the ground plane looks like.
    """
    h, w = int(image_shape[0]), int(image_shape[1])
    if h <= 0 or w <= 0:
        return None
    pts = src_pts.reshape(-1, 2)
    if inlier_mask is not None:
        pts = pts[inlier_mask.reshape(-1).astype(bool)]
    if pts.size == 0:
        return 0.0
    width_ratio = (pts[:, 0].max() - pts[:, 0].min()) / w
    height_ratio = (pts[:, 1].max() - pts[:, 1].min()) / h
    return float(width_ratio * height_ratio)


def sharpness_laplacian(image: np.ndarray) -> float | None:
    try:
        import cv2

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except Exception:
        return None
