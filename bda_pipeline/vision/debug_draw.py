"""Debug drawing helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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


def draw_aruco_trace(image: np.ndarray, markers: list[Any], out_path: Path) -> None:
    """Draw every detected expected ArUco marker and the selected reference point."""
    try:
        import cv2
    except Exception:
        return
    canvas = image.copy()
    for marker in markers:
        points = np.asarray(marker.corners_px, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [points], True, (0, 255, 255), 4)
        center = tuple(int(round(value)) for value in marker.center_px)
        cv2.drawMarker(canvas, center, (255, 0, 255), cv2.MARKER_CROSS, 30, 3)
        cv2.putText(
            canvas,
            f"ArUco {marker.marker_id}",
            (center[0] + 10, max(center[1] - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            4,
        )
        cv2.putText(
            canvas,
            f"ArUco {marker.marker_id}",
            (center[0] + 10, max(center[1] - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
    save_image(out_path, canvas)


def draw_low_alt_trace(
    image: np.ndarray,
    records: list[dict[str, Any]],
    header: str,
    out_path: Path,
) -> None:
    """Draw diagnostic-floor detections and explain every acceptance decision."""
    try:
        import cv2
    except Exception:
        return
    canvas = image.copy()
    cv2.putText(canvas, header, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (0, 0, 0), 5)
    cv2.putText(canvas, header, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2)
    for index, record in enumerate(records):
        x1, y1, x2, y2 = (int(round(v)) for v in record["bbox_xyxy"])
        decision = str(record.get("decision", "detected"))
        if decision == "mapped":
            color = (0, 0, 255) if str(record.get("label", "")).startswith("crater_") else (0, 255, 0)
        elif decision == "below_threshold":
            color = (0, 165, 255)
        else:
            color = (160, 160, 160)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        text = (
            f"{record.get('label')} {float(record.get('confidence', 0.0)):.3f} "
            f"{record.get('zone') or '?'} {decision}"
        )
        font_scale = 0.52
        thickness = 2
        text_size, baseline = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            thickness,
        )
        text_y = max(y1 - 8 - (index % 4) * (text_size[1] + 8), text_size[1] + 8)
        text_x = min(max(x1, 0), max(canvas.shape[1] - text_size[0] - 6, 0))
        cv2.rectangle(
            canvas,
            (text_x - 3, text_y - text_size[1] - 4),
            (text_x + text_size[0] + 3, text_y + baseline + 3),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            canvas,
            text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness,
        )
    save_image(out_path, canvas)


def draw_mission_map_trace(
    bev_image: np.ndarray,
    zone_mapper: Any,
    state: Any,
    out_path: Path,
    geo: Any | None = None,
    source_image_shape: tuple[int, int] | None = None,
    title: str = "",
) -> None:
    """Draw zone geometry, current-image footprint, and accumulated mission state."""
    try:
        import cv2
    except Exception:
        return
    canvas = bev_image.copy()
    map_state = getattr(state, "map_state", None)
    scale = float(getattr(map_state, "scale_px_per_cm", 1.0) or 1.0)
    zone_colors = {
        "RW-": (255, 180, 0),
        "TW-": (255, 255, 0),
        "FA-": (255, 0, 255),
    }
    for zones in zone_mapper.zones.values():
        for zone, polygon in zones.items():
            points = np.asarray(
                [[int(round(x * scale)), int(round(y * scale))] for x, y in polygon],
                dtype=np.int32,
            ).reshape((-1, 1, 2))
            color = next((value for prefix, value in zone_colors.items() if zone.startswith(prefix)), (200, 200, 200))
            cv2.polylines(canvas, [points], True, color, 3)
            cx, cy = zone_mapper.zone_center(zone)
            cv2.putText(
                canvas,
                zone,
                (int(cx * scale) - 35, int(cy * scale)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                color,
                2,
            )

    if geo is not None and getattr(geo, "h_low_to_bev_px", None) is not None and source_image_shape:
        h, w = source_image_shape
        corners = np.asarray([[[0, 0], [w, 0], [w, h], [0, h]]], dtype=np.float32)
        matrix = np.asarray(geo.h_low_to_bev_px, dtype=np.float64)
        footprint = cv2.perspectiveTransform(corners, matrix)[0].astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [footprint], True, (255, 255, 255), 6)
        cv2.putText(
            canvas,
            "current image footprint",
            tuple(int(v) for v in footprint[0, 0]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            3,
        )

    for crater in getattr(state, "craters", []):
        if crater.center_world is None:
            continue
        px = tuple(int(round(value * scale)) for value in crater.center_world)
        cv2.circle(canvas, px, 26, (0, 0, 255), -1)
        cv2.putText(canvas, f"crater {crater.size} {crater.zone}", (px[0] + 30, px[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (0, 0, 255), 3)
    for cluster in getattr(state, "uxo_clusters", []):
        px = tuple(int(round(value * scale)) for value in cluster.center_world_cm)
        cv2.drawMarker(canvas, px, (0, 255, 0), cv2.MARKER_TILTED_CROSS, 42, 6)
        cv2.putText(canvas, f"{cluster.uxo_type} {cluster.zone}", (px[0] + 28, px[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (0, 255, 0), 3)
    for facility in getattr(state, "facilities", []):
        if not facility.zone:
            continue
        cx, cy = zone_mapper.zone_center(facility.zone)
        px = (int(round(cx * scale)), int(round(cy * scale)))
        color = (0, 0, 255) if facility.status in {"fire", "destroy"} else (0, 255, 0)
        cv2.circle(canvas, px, 22, color, -1)
        cv2.putText(canvas, f"{facility.zone} {facility.status}", (px[0] + 26, px[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.66, color, 3)

    header = title or "mission map state"
    summary = (
        f"{header} | crater={len(getattr(state, 'craters', []))} "
        f"uxo={len(getattr(state, 'uxo_clusters', []))} "
        f"runway={getattr(state, 'runway_available_length_m', None)}m"
    )
    cv2.putText(canvas, summary, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 6)
    cv2.putText(canvas, summary, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 3)
    save_image(out_path, canvas)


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
    displayed_candidates = (
        result.building_diagnostic_candidates
        if result.building_diagnostic_candidates
        else result.building_candidates
    )
    accepted_keys = {
        (candidate.bbox_xyxy, round(float(candidate.confidence), 6))
        for candidate in result.building_candidates
    }
    for candidate in displayed_candidates:
        x1, y1, x2, y2 = (int(round(value)) for value in candidate.bbox_xyxy)
        accepted = (candidate.bbox_xyxy, round(float(candidate.confidence), 6)) in accepted_keys
        candidate_color = (0, 255, 255) if accepted else (0, 165, 255)
        decision = "accepted" if accepted else "below-threshold"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), candidate_color, 2)
        cv2.putText(
            canvas,
            f"building {candidate.confidence:.3f} {decision}",
            (x1, max(y1 - 6, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            candidate_color,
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
