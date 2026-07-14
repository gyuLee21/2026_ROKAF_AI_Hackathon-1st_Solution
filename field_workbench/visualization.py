"""워크벤치 전용 시각화 함수.

입력 경로: 직접 받지 않고 이미 메모리에 읽은 원본/BEV 사진과 좌표를 받는다.
출력 경로: 호출 명령이 지정한 ``runs/field_workbench/...`` 아래 JPEG 파일이다.
확인 목적: ArUco ID, 전체 map 구역, 저고도 footprint와 탐지 좌표를 표시한다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np

from bda_pipeline.core.models import ArucoMarker
from bda_pipeline.vision.preprocess import save_image


def annotate_aruco(
    image: np.ndarray,
    markers: list[ArucoMarker],
    expected_ids: Iterable[int],
) -> np.ndarray:
    import cv2

    canvas = image.copy()
    expected = {int(value) for value in expected_ids}
    seen = {marker.marker_id for marker in markers}
    for marker in markers:
        points = np.asarray(marker.corners_px, dtype=np.int32).reshape((-1, 1, 2))
        color = (0, 220, 0) if marker.marker_id in expected else (0, 0, 255)
        cv2.polylines(canvas, [points], True, color, 4)
        center = tuple(int(value) for value in marker.center_px)
        cv2.circle(canvas, center, 7, color, -1)
        cv2.putText(
            canvas,
            f"ArUco {marker.marker_id}",
            (center[0] + 8, center[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )
    missing = sorted(expected - seen)
    status = f"detected={sorted(seen)} missing={missing}"
    cv2.rectangle(canvas, (0, 0), (min(canvas.shape[1], 900), 45), (255, 255, 255), -1)
    cv2.putText(canvas, status, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
    return canvas


def overlay_zones(
    bev: np.ndarray,
    field_map: dict[str, Any],
    scale_px_per_cm: float,
) -> np.ndarray:
    import cv2

    canvas = bev.copy()
    colors = {"runway": (0, 255, 255), "taxiway_a": (255, 180, 0), "taxiway_b": (255, 180, 0), "facility": (0, 120, 255)}
    for group, zones in field_map.get("zones", {}).items():
        color = colors.get(str(group), (255, 255, 255))
        for name, polygon in zones.items():
            points = np.asarray(
                [(round(float(x) * scale_px_per_cm), round(float(y) * scale_px_per_cm)) for x, y in polygon],
                dtype=np.int32,
            ).reshape((-1, 1, 2))
            cv2.polylines(canvas, [points], True, color, 3)
            center = np.mean(points.reshape(-1, 2), axis=0).astype(int)
            cv2.putText(
                canvas,
                str(name),
                (int(center[0]) - 25, int(center[1])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
    return canvas


def overlay_facility_rois(bev: np.ndarray, crops: Iterable[Any]) -> np.ndarray:
    """Draw the exact FA crop rectangles used by the operational classifier."""
    import cv2

    canvas = bev.copy()
    for crop in crops:
        left, top, right, bottom = crop.bev_bbox_xyxy
        cv2.rectangle(canvas, (left, top), (right - 1, bottom - 1), (255, 0, 255), 5)
        label = f"{crop.zone} classifier crop"
        text_y = max(32, min(canvas.shape[0] - 10, top + 34))
        cv2.putText(canvas, label, (left + 10, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(canvas, label, (left + 10, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return canvas


def labeled_image_grid(
    items: Iterable[tuple[str, np.ndarray]],
    *,
    columns: int = 3,
    cell_size: int = 420,
) -> np.ndarray:
    """Build a compact contact sheet for equally sized classifier inputs."""
    import cv2

    entries = list(items)
    if not entries:
        raise ValueError("labeled image grid requires at least one image")
    if columns <= 0 or cell_size <= 0:
        raise ValueError("labeled image grid dimensions must be positive")
    cells: list[np.ndarray] = []
    for label, image in entries:
        cell = cv2.resize(image, (cell_size, cell_size), interpolation=cv2.INTER_AREA)
        cv2.rectangle(cell, (0, 0), (cell_size, 48), (255, 255, 255), -1)
        cv2.putText(cell, label, (14, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2)
        cells.append(cell)
    blank = np.full_like(cells[0], 114)
    while len(cells) % columns:
        cells.append(blank.copy())
    rows = [np.hstack(cells[index : index + columns]) for index in range(0, len(cells), columns)]
    return np.vstack(rows)


def side_by_side(left: np.ndarray, right: np.ndarray, left_label: str, right_label: str) -> np.ndarray:
    import cv2

    target_height = min(max(left.shape[0], right.shape[0]), 1400)

    def resize(image: np.ndarray) -> np.ndarray:
        scale = target_height / image.shape[0]
        return cv2.resize(image, (max(1, round(image.shape[1] * scale)), target_height))

    left_view, right_view = resize(left), resize(right)
    for view, label in ((left_view, left_label), (right_view, right_label)):
        cv2.rectangle(view, (0, 0), (min(view.shape[1], 500), 48), (255, 255, 255), -1)
        cv2.putText(view, label, (12, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return np.hstack([left_view, right_view])


def draw_low_projection(
    bev: np.ndarray,
    h_low_to_bev: list[list[float]],
    low_shape: tuple[int, ...],
    center_label: str,
) -> np.ndarray:
    import cv2

    canvas = bev.copy()
    h, w = low_shape[:2]
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, np.asarray(h_low_to_bev, dtype=np.float64)).astype(int)
    cv2.polylines(canvas, [projected], True, (255, 0, 255), 5)
    center = np.float32([[[w / 2.0, h / 2.0]]])
    projected_center = cv2.perspectiveTransform(center, np.asarray(h_low_to_bev, dtype=np.float64))[0, 0]
    point = tuple(int(value) for value in projected_center)
    cv2.circle(canvas, point, 12, (0, 0, 255), -1)
    cv2.putText(canvas, center_label, (point[0] + 12, point[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 3)
    return canvas


def save(path: Path, image: np.ndarray) -> Path:
    if not save_image(path, image):
        raise RuntimeError(f"failed to save visualization: {path}")
    return path
