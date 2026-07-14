"""ArUco marker based homography estimation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.models import ArucoMarker, HomographyResult
from bda_pipeline.core.time_utils import iso_timestamp
from bda_pipeline.vision.homography_store import load_homography


ARUCO_DICTS = {
    "DICT_4X4_50": "DICT_4X4_50",
    "DICT_4X4_100": "DICT_4X4_100",
    "DICT_5X5_50": "DICT_5X5_50",
}


def _marker_area(marker: ArucoMarker) -> float:
    import cv2

    return abs(float(cv2.contourArea(np.asarray(marker.corners_px, dtype=np.float32))))


def _marker_from_corners(marker_corners: np.ndarray, marker_id: int) -> ArucoMarker:
    points = [(float(x), float(y)) for x, y in marker_corners.reshape(-1, 2)]
    center = (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )
    return ArucoMarker(marker_id=marker_id, corners_px=points, center_px=center)


def detect_expected_markers(
    image: np.ndarray,
    estimator: "ArucoHomographyEstimator",
    expected_ids: list[int],
    *,
    minimum_expected: int,
    retry_if_detected_at_least: int = 2,
) -> list[ArucoMarker]:
    """Detect expected markers, retrying glare-prone top views only."""
    expected = {int(value) for value in expected_ids}
    required = int(minimum_expected)
    if required < 1 or required > len(expected):
        raise ValueError("minimum_expected must be within the expected marker count")
    selected = {
        marker.marker_id: marker
        for marker in estimator.detect_markers(image)
        if marker.marker_id in expected
    }
    if len(selected) >= required or len(selected) < retry_if_detected_at_least:
        return [selected[marker_id] for marker_id in sorted(selected)]

    import cv2

    aruco = cv2.aruco
    dictionary_attr = getattr(aruco, ARUCO_DICTS.get(estimator.dictionary_name, "DICT_4X4_50"))
    dictionary = aruco.getPredefinedDictionary(dictionary_attr)
    parameters = aruco.DetectorParameters()
    parameters.adaptiveThreshWinSizeMin = 3
    parameters.adaptiveThreshWinSizeMax = 53
    parameters.adaptiveThreshWinSizeStep = 10
    parameters.minMarkerPerimeterRate = 0.005
    parameters.maxMarkerPerimeterRate = 4.0
    parameters.polygonalApproxAccuracyRate = 0.08
    parameters.minCornerDistanceRate = 0.01
    parameters.errorCorrectionRate = 0.9
    parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detector = (
        aruco.ArucoDetector(dictionary, parameters)
        if hasattr(aruco, "ArucoDetector")
        else None
    )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    variants = (
        gray,
        cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray),
        cv2.convertScaleAbs(gray, alpha=1.7, beta=-55),
    )
    for variant in variants:
        if detector is not None:
            corners, ids, _ = detector.detectMarkers(variant)
        else:
            corners, ids, _ = aruco.detectMarkers(variant, dictionary, parameters=parameters)
        if ids is None:
            continue
        for marker_corners, raw_id in zip(corners, ids.flatten(), strict=True):
            marker_id = int(raw_id)
            if marker_id not in expected:
                continue
            candidate = _marker_from_corners(marker_corners, marker_id)
            current = selected.get(marker_id)
            if current is None or _marker_area(candidate) > _marker_area(current):
                selected[marker_id] = candidate
        if len(selected) >= required:
            break
    return [selected[marker_id] for marker_id in sorted(selected)]


def marker_reference_points(
    markers: list[ArucoMarker],
    *,
    use_marker_corners: bool,
) -> np.ndarray:
    """Return marker centers or the corner facing away from the marker group.

    The competition markers sit inside the four map corners.  When corner mode
    is enabled, the map boundary is therefore the outermost corner of each
    marker, not its center.  The outward direction is derived geometrically
    from all detected marker centers so camera rotation does not change which
    corner is selected.
    """
    if not markers:
        return np.empty((0, 2), dtype=np.float32)
    centers = np.asarray([marker.center_px for marker in markers], dtype=np.float32)
    if not use_marker_corners:
        return centers
    group_center = centers.mean(axis=0)
    selected: list[np.ndarray] = []
    for marker, center in zip(markers, centers, strict=True):
        corners = np.asarray(marker.corners_px, dtype=np.float32)
        if corners.shape != (4, 2):
            raise ValueError(
                f"ArUco marker {marker.marker_id} must contain exactly four corners"
            )
        outward = center - group_center
        if float(np.linalg.norm(outward)) <= 1e-6:
            raise ValueError(
                f"cannot determine outer corner for ArUco marker {marker.marker_id}"
            )
        scores = (corners - center) @ outward
        selected.append(corners[int(np.argmax(scores))])
    return np.asarray(selected, dtype=np.float32)


def _identity_result(
    image_shape: tuple[int, int] | None,
    field_width_cm: float,
    field_height_cm: float,
    warning: str,
) -> HomographyResult:
    h, w = image_shape or (400, 500)
    matrix = [
        [field_width_cm / max(float(w), 1.0), 0.0, 0.0],
        [0.0, field_height_cm / max(float(h), 1.0), 0.0],
        [0.0, 0.0, 1.0],
    ]
    inverse = [
        [max(float(w), 1.0) / field_width_cm, 0.0, 0.0],
        [0.0, max(float(h), 1.0) / field_height_cm, 0.0],
        [0.0, 0.0, 1.0],
    ]
    return HomographyResult(
        matrix=matrix,
        inverse_matrix=inverse,
        used_marker_ids=[],
        reprojection_error=None,
        source_image_shape=image_shape,
        timestamp=iso_timestamp(),
        warnings=[warning],
    )


class ArucoHomographyEstimator:
    def __init__(
        self,
        field_map: dict[str, Any],
        dictionary_name: str = "DICT_4X4_50",
        min_markers: int = 4,
        cache_file: Path | None = None,
        allow_manual_fallback: bool = True,
        use_marker_corners: bool = False,
        logger: logging.Logger | None = None,
    ):
        self.field_map = field_map
        self.dictionary_name = dictionary_name
        self.min_markers = min_markers
        self.cache_file = cache_file
        self.allow_manual_fallback = allow_manual_fallback
        self.use_marker_corners = bool(use_marker_corners)
        self.logger = logger or logging.getLogger("bda_pipeline")
        field = field_map.get("field", {})
        self.field_width_cm = float(field.get("width_cm", 500))
        self.field_height_cm = float(field.get("height_cm", 400))
        self.result: HomographyResult | None = None

    def detect_markers(self, image: np.ndarray) -> list[ArucoMarker]:
        try:
            import cv2
        except Exception:
            self.logger.warning("OpenCV is not available; ArUco detection skipped.")
            return []

        aruco = getattr(cv2, "aruco", None)
        if aruco is None:
            self.logger.warning("cv2.aruco is not available; ArUco detection skipped.")
            return []

        dict_attr = getattr(aruco, ARUCO_DICTS.get(self.dictionary_name, "DICT_4X4_50"))
        dictionary = aruco.getPredefinedDictionary(dict_attr)
        if hasattr(aruco, "ArucoDetector"):
            detector = aruco.ArucoDetector(dictionary, aruco.DetectorParameters())
            corners, ids, _ = detector.detectMarkers(image)
        else:
            corners, ids, _ = aruco.detectMarkers(image, dictionary)
        if ids is None:
            return []

        markers: list[ArucoMarker] = []
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            pts = [(float(x), float(y)) for x, y in marker_corners.reshape(-1, 2)]
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            markers.append(ArucoMarker(int(marker_id), pts, (cx, cy)))
        return markers

    def estimate(self, image: np.ndarray) -> HomographyResult:
        markers = self.detect_markers(image)
        world_points = {
            int(k): (float(v[0]), float(v[1]))
            for k, v in self.field_map.get("aruco_world_points", {}).items()
        }
        pairs = [(m, world_points[m.marker_id]) for m in markers if m.marker_id in world_points]

        if len(pairs) >= self.min_markers:
            try:
                import cv2

                src = marker_reference_points(
                    [marker for marker, _ in pairs],
                    use_marker_corners=self.use_marker_corners,
                )
                dst = np.array([pt for _, pt in pairs], dtype=np.float32)
                matrix, _ = cv2.findHomography(src, dst, method=0)
                inverse = np.linalg.inv(matrix)
                projected = cv2.perspectiveTransform(src.reshape(-1, 1, 2), matrix).reshape(-1, 2)
                error = float(np.mean(np.linalg.norm(projected - dst, axis=1)))
                self.result = HomographyResult(
                    matrix=matrix.astype(float).tolist(),
                    inverse_matrix=inverse.astype(float).tolist(),
                    used_marker_ids=[m.marker_id for m, _ in pairs],
                    reprojection_error=error,
                    source_image_shape=tuple(image.shape[:2]),
                    timestamp=iso_timestamp(),
                    warnings=[],
                )
                return self.result
            except Exception as exc:
                self.logger.warning("homography calculation failed: %s", exc)

        if self.cache_file is not None:
            cached = load_homography(self.cache_file)
            if cached is not None:
                cached.warnings.append("using cached homography")
                self.result = cached
                return cached

        warning = "using image-size fallback homography; calibrate on-site"
        self.result = _identity_result(
            tuple(image.shape[:2]) if image is not None else None,
            self.field_width_cm,
            self.field_height_cm,
            warning,
        )
        return self.result

    def _transform(self, point: tuple[float, float], matrix: list[list[float]]) -> tuple[float, float]:
        vec = np.array([point[0], point[1], 1.0], dtype=float)
        out = np.array(matrix, dtype=float) @ vec
        denom = out[2] if abs(out[2]) > 1e-12 else 1.0
        return float(out[0] / denom), float(out[1] / denom)

    def image_to_world(self, point_px: tuple[float, float]) -> tuple[float, float]:
        if self.result is None:
            raise RuntimeError("homography has not been estimated")
        return self._transform(point_px, self.result.matrix)

    def world_to_image(self, point_world: tuple[float, float]) -> tuple[float, float]:
        if self.result is None:
            raise RuntimeError("homography has not been estimated")
        return self._transform(point_world, self.result.inverse_matrix)

    def warp_topview(
        self,
        image: np.ndarray,
        width_cm: int,
        height_cm: int,
        scale: int = 4,
    ) -> np.ndarray:
        try:
            import cv2
        except Exception:
            return image
        if self.result is None:
            return image
        size = (int(width_cm * scale), int(height_cm * scale))
        matrix = np.array(self.result.matrix, dtype=float)
        return cv2.warpPerspective(image, matrix, size)

