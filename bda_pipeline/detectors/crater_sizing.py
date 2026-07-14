"""Physical crater size helpers used by low-altitude hazard detection."""

from __future__ import annotations

import numpy as np

from bda_pipeline.core.models import HomographyResult


def world_bbox_geometry(
    bbox: tuple[float, float, float, float],
    homography: HomographyResult,
) -> tuple[float, list[list[float]]] | None:
    return world_bbox_geometry_from_matrix(bbox, homography.matrix)


def world_bbox_geometry_from_matrix(
    bbox: tuple[float, float, float, float],
    matrix: list[list[float]],
) -> tuple[float, list[list[float]]] | None:
    """Project a pixel bbox into world coordinates and return area and polygon."""
    x1, y1, x2, y2 = bbox
    corners = np.array(
        [[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]],
        dtype=float,
    )
    projected = (np.array(matrix, dtype=float) @ corners.T).T
    if not bool((np.abs(projected[:, 2]) > 1e-12).all()):
        return None
    polygon = projected[:, :2] / projected[:, 2:3]
    xs, ys = polygon[:, 0], polygon[:, 1]
    area = 0.5 * abs(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))
    return area, polygon.astype(float).tolist()


def crater_size_from_world_area(
    world_area_cm2: float | None,
    size_config: dict,
) -> str:
    if world_area_cm2 is None:
        return "medium"
    if world_area_cm2 <= float(size_config.get("small_max_bbox_area_cm2", 170)):
        return "small"
    if world_area_cm2 <= float(size_config.get("medium_max_bbox_area_cm2", 300)):
        return "medium"
    return "big"
