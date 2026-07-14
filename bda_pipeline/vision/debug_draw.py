"""Debug drawing helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bda_pipeline.core.event_models import (
    FacilityCloseupResult,
    OverviewDamageResult,
    OverviewFireResult,
)
from bda_pipeline.core.models import Detection, HomographyResult
from bda_pipeline.vision.preprocess import save_image


def draw_detections(image: np.ndarray, detections: list[Detection], out_path: Path) -> None:
    try:
        import cv2
    except Exception:
        return
    canvas = image.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox_xyxy]
        label = f"{det.task}:{det.zone or '?'}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(canvas, label, (x1, max(y1 - 5, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    save_image(out_path, canvas)


def draw_homography_debug(image: np.ndarray, result: HomographyResult, out_path: Path) -> None:
    save_image(out_path, image)


def draw_overview_fire_classifications(
    image: np.ndarray,
    result: OverviewFireResult,
    out_path: Path,
) -> None:
    """Draw deterministic facility ROIs and their classification probabilities."""
    try:
        import cv2
    except Exception:
        return
    canvas = image.copy()
    for crop in result.crops:
        left, top, right, bottom = crop.bev_bbox_xyxy
        prediction = crop.classification
        accepted = bool(prediction and prediction.accepted)
        color = (0, 255, 0) if accepted else (0, 165, 255)
        if prediction and prediction.accepted and prediction.label in {"fire1", "fire2"}:
            color = (0, 0, 255)
        cv2.rectangle(canvas, (left, top), (right - 1, bottom - 1), color, 4)
        if prediction is None:
            text = f"{crop.zone} no-result"
        else:
            fire1_probability = prediction.probabilities.get("fire1", 0.0)
            fire2_probability = prediction.probabilities.get("fire2", 0.0)
            nonfire_probability = prediction.probabilities.get("nonfire", 0.0)
            text = (
                f"{crop.zone} {prediction.label} {prediction.confidence:.2f} "
                f"F1={fire1_probability:.2f} F2={fire2_probability:.2f} "
                f"N={nonfire_probability:.2f} "
                f"accepted={prediction.accepted}"
            )
        text_y = max(25, min(canvas.shape[0] - 8, top + 28))
        cv2.putText(canvas, text, (left + 8, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4)
        cv2.putText(canvas, text, (left + 8, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    save_image(out_path, canvas)


def draw_overview_damage_classifications(
    image: np.ndarray,
    fire_result: OverviewFireResult,
    damage_result: OverviewDamageResult,
    out_path: Path,
) -> None:
    """Draw damage results over the same facility ROIs used by fire."""
    try:
        import cv2
    except Exception:
        return
    canvas = image.copy()
    for crop in fire_result.crops:
        prediction = damage_result.predictions.get(crop.zone)
        left, top, right, bottom = crop.bev_bbox_xyxy
        color = (0, 165, 255)
        if prediction and prediction.accepted:
            color = (0, 0, 255) if prediction.label == "damage" else (0, 255, 0)
        cv2.rectangle(canvas, (left, top), (right - 1, bottom - 1), color, 4)
        if prediction is None:
            text = f"{crop.zone} no-result"
        else:
            text = (
                f"{crop.zone} {prediction.label} {prediction.confidence:.2f} "
                f"D={prediction.probabilities.get('damage', 0.0):.2f} "
                f"N={prediction.probabilities.get('normal', 0.0):.2f} "
                f"accepted={prediction.accepted}"
            )
        text_y = max(25, min(canvas.shape[0] - 8, top + 28))
        cv2.putText(canvas, text, (left + 8, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4)
        cv2.putText(canvas, text, (left + 8, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    save_image(out_path, canvas)


def draw_facility_closeup_selection(
    image: np.ndarray,
    result: FacilityCloseupResult,
    out_path: Path,
) -> None:
    """Draw every building candidate plus the selected and expanded boxes."""
    try:
        import cv2
    except Exception:
        return
    canvas = image.copy()
    image_center = (canvas.shape[1] // 2, canvas.shape[0] // 2)
    cv2.drawMarker(
        canvas,
        image_center,
        (255, 0, 255),
        markerType=cv2.MARKER_CROSS,
        markerSize=40,
        thickness=4,
    )
    cv2.putText(
        canvas,
        "image center",
        (image_center[0] + 12, image_center[1] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 0, 255),
        2,
    )
    for candidate in result.building_candidates:
        x1, y1, x2, y2 = (int(round(value)) for value in candidate.bbox_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            canvas,
            f"building {candidate.confidence:.2f}",
            (x1, max(y1 - 6, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
        )
    if result.selected_bbox is not None:
        x1, y1, x2, y2 = (int(round(value)) for value in result.selected_bbox)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 4)
        cv2.putText(
            canvas,
            "selected center-nearest",
            (x1, min(canvas.shape[0] - 5, y2 + 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            2,
        )
    crop_x1, crop_y1, crop_x2, crop_y2 = (
        int(round(value)) for value in result.crop_bbox
    )
    cv2.rectangle(canvas, (crop_x1, crop_y1), (crop_x2, crop_y2), (255, 255, 0), 3)
    if result.classification is not None:
        status_text = (
            f"{result.classification.label} {result.classification.confidence:.2f} "
            f"accepted={result.classification.accepted}"
        )
        cv2.putText(
            canvas,
            status_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            3,
        )
        cv2.putText(
            canvas,
            status_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            1,
        )
    save_image(out_path, canvas)
