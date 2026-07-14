"""Pure crop-selection helpers for facility close-up inference."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from bda_pipeline.core.event_models import RawDetection


BBox = tuple[float, float, float, float]


def clip_bbox_to_image(bbox: BBox, image_width: int, image_height: int) -> BBox | None:
    """Clip an xyxy box and reject boxes with no visible area."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    x1, y1, x2, y2 = (float(value) for value in bbox)
    clipped = (
        max(0.0, min(x1, float(image_width))),
        max(0.0, min(y1, float(image_height))),
        max(0.0, min(x2, float(image_width))),
        max(0.0, min(y2, float(image_height))),
    )
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        return None
    return clipped


def bbox_area(bbox: BBox) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def select_largest_building_bbox(
    detections: Iterable[RawDetection],
    image_width: int,
    image_height: int,
) -> tuple[RawDetection, BBox] | None:
    """Select the largest visible building, then confidence, then input order."""
    candidates: list[tuple[float, float, int, RawDetection, BBox]] = []
    for index, detection in enumerate(detections):
        clipped = clip_bbox_to_image(detection.bbox_xyxy, image_width, image_height)
        if clipped is None:
            continue
        candidates.append(
            (
                bbox_area(clipped),
                float(detection.confidence),
                -index,
                detection,
                clipped,
            )
        )
    if not candidates:
        return None
    _, _, _, selected, clipped_bbox = max(candidates, key=lambda item: item[:3])
    return selected, clipped_bbox


def select_center_nearest_building_bbox(
    detections: Iterable[RawDetection],
    image_width: int,
    image_height: int,
) -> tuple[RawDetection, BBox] | None:
    """Select the building occupying, or nearest to, the image center.

    Distance to the visible bbox is the primary key, so every bbox containing
    the image center outranks one that does not. Bbox-center distance then
    resolves overlapping candidates, followed by confidence, visible area and
    detector order for deterministic ties.
    """
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    image_center_x = float(image_width) / 2.0
    image_center_y = float(image_height) / 2.0
    candidates: list[
        tuple[float, float, float, float, int, RawDetection, BBox]
    ] = []
    for index, detection in enumerate(detections):
        clipped = clip_bbox_to_image(detection.bbox_xyxy, image_width, image_height)
        if clipped is None:
            continue
        x1, y1, x2, y2 = clipped
        nearest_x = min(max(image_center_x, x1), x2)
        nearest_y = min(max(image_center_y, y1), y2)
        bbox_distance_squared = (nearest_x - image_center_x) ** 2 + (
            nearest_y - image_center_y
        ) ** 2
        bbox_center_x = (x1 + x2) / 2.0
        bbox_center_y = (y1 + y2) / 2.0
        center_distance_squared = (bbox_center_x - image_center_x) ** 2 + (
            bbox_center_y - image_center_y
        ) ** 2
        candidates.append(
            (
                bbox_distance_squared,
                center_distance_squared,
                -float(detection.confidence),
                -bbox_area(clipped),
                index,
                detection,
                clipped,
            )
        )
    if not candidates:
        return None
    *_, selected, clipped_bbox = min(candidates, key=lambda item: item[:5])
    return selected, clipped_bbox


def select_building_bboxes_for_condition_dataset(
    detections: Iterable[RawDetection],
    image_width: int,
    image_height: int,
    *,
    additional_confidence: float = 0.95,
    max_count: int = 2,
) -> list[tuple[RawDetection, BBox]]:
    """Select the largest box plus at most one distinct high-confidence box.

    The largest visible box is always first, regardless of confidence. Remaining
    boxes must meet ``additional_confidence`` and are ranked by confidence, then
    visible area, then original detector order. This policy is intentionally for
    condition-dataset preparation; mission inference still maps one close-up to
    one facility using the single center-nearest box.
    """
    if not 0.0 <= additional_confidence <= 1.0:
        raise ValueError("additional_confidence must be in [0, 1]")
    if max_count <= 0:
        raise ValueError("max_count must be positive")

    candidates: list[tuple[int, RawDetection, BBox, float]] = []
    for index, detection in enumerate(detections):
        clipped = clip_bbox_to_image(detection.bbox_xyxy, image_width, image_height)
        if clipped is None:
            continue
        candidates.append((index, detection, clipped, bbox_area(clipped)))
    if not candidates:
        return []

    primary = max(
        candidates,
        key=lambda item: (item[3], float(item[1].confidence), -item[0]),
    )
    selected = [primary]
    if max_count > 1:
        additional = [
            item
            for item in candidates
            if item is not primary
            and float(item[1].confidence) >= additional_confidence
        ]
        additional.sort(
            key=lambda item: (float(item[1].confidence), item[3], -item[0]),
            reverse=True,
        )
        selected.extend(additional[: max_count - 1])
    return [(detection, clipped) for _, detection, clipped, _ in selected]


def expand_bbox_with_margin(
    bbox: BBox,
    margin_ratio: float,
    image_width: int,
    image_height: int,
) -> BBox:
    """Expand each side by a fraction of the selected box width and height."""
    if margin_ratio < 0:
        raise ValueError("margin_ratio must be non-negative")
    clipped = clip_bbox_to_image(bbox, image_width, image_height)
    if clipped is None:
        raise ValueError("bbox has no visible area")
    x1, y1, x2, y2 = clipped
    margin_x = (x2 - x1) * float(margin_ratio)
    margin_y = (y2 - y1) * float(margin_ratio)
    expanded = clip_bbox_to_image(
        (x1 - margin_x, y1 - margin_y, x2 + margin_x, y2 + margin_y),
        image_width,
        image_height,
    )
    if expanded is None:  # pragma: no cover - guarded by the valid clipped box above
        raise ValueError("expanded bbox has no visible area")
    return expanded


def make_center_crop_bbox(image_width: int, image_height: int, crop_ratio: float) -> BBox:
    if not 0.0 < crop_ratio <= 1.0:
        raise ValueError("crop_ratio must be in (0, 1]")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    crop_width = float(image_width) * crop_ratio
    crop_height = float(image_height) * crop_ratio
    x1 = (float(image_width) - crop_width) / 2.0
    y1 = (float(image_height) - crop_height) / 2.0
    return (x1, y1, x1 + crop_width, y1 + crop_height)


def crop_image_by_bbox(image: np.ndarray, bbox: BBox) -> np.ndarray:
    if image.ndim < 2 or image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("image must have positive height and width")
    clipped = clip_bbox_to_image(bbox, image.shape[1], image.shape[0])
    if clipped is None:
        raise ValueError("bbox has no visible area")
    x1, y1, x2, y2 = clipped
    left = max(0, int(np.floor(x1)))
    top = max(0, int(np.floor(y1)))
    right = min(image.shape[1], int(np.ceil(x2)))
    bottom = min(image.shape[0], int(np.ceil(y2)))
    if right <= left or bottom <= top:
        raise ValueError("bbox produced an empty integer crop")
    return image[top:bottom, left:right].copy()


def pad_image_to_square(
    image: np.ndarray,
    pad_value: int = 114,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Center an image on a square canvas without resizing or distortion.

    The returned padding is ``(left, top, right, bottom)``. Keeping this helper
    independent from Ultralytics makes the same input contract reusable by
    dataset preparation, standalone checks, and mission inference.
    """
    if image.ndim not in {2, 3} or image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("image must have positive height and width")
    if not 0 <= int(pad_value) <= 255:
        raise ValueError("pad_value must be between 0 and 255")

    height, width = image.shape[:2]
    side = max(height, width)
    pad_left = (side - width) // 2
    pad_right = side - width - pad_left
    pad_top = (side - height) // 2
    pad_bottom = side - height - pad_top
    if image.ndim == 2:
        square = np.full((side, side), int(pad_value), dtype=image.dtype)
    else:
        square = np.full(
            (side, side, image.shape[2]),
            int(pad_value),
            dtype=image.dtype,
        )
    square[pad_top : pad_top + height, pad_left : pad_left + width] = image
    return square, (pad_left, pad_top, pad_right, pad_bottom)
