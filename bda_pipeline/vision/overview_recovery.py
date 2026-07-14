"""Recover a later top-view observation against the authoritative overview BEV."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import GeoMatchResult, OverviewMap
from bda_pipeline.core.models import ArucoMarker, HomographyResult
from bda_pipeline.core.time_utils import iso_timestamp
from bda_pipeline.vision.low_alt_registration import LowAltRegistrar
from bda_pipeline.vision.map_geometry import invert_homography, matrix_to_list
from bda_pipeline.vision.overview_map import has_expected_markers


def recovery_enabled(config: dict[str, Any]) -> bool:
    overview = config.get("event_pipeline", {}).get("overview", {})
    return bool(overview.get("sift_recovery_enabled", True))


def recovery_min_expected_markers(config: dict[str, Any]) -> int:
    overview = config.get("event_pipeline", {}).get("overview", {})
    return int(overview.get("sift_recovery_min_expected_markers", 3))


def is_recoverable_overview(
    markers: list[ArucoMarker],
    expected_ids: list[int],
    config: dict[str, Any],
) -> bool:
    return recovery_enabled(config) and has_expected_markers(
        markers,
        expected_ids,
        recovery_min_expected_markers(config),
    )


def make_overview_recovery_registrar(
    config: dict[str, Any],
    logger: logging.Logger | None = None,
) -> LowAltRegistrar:
    event = config.get("event_pipeline", {})
    registration = dict(event.get("registration", {}))
    registration.update(event.get("overview", {}).get("sift_recovery_registration", {}))
    return LowAltRegistrar(registration, logger=logger)


def recover_overview_bev(
    image_id: str,
    image: np.ndarray,
    map_features,
    map_state: OverviewMap,
    registrar: LowAltRegistrar,
) -> tuple[GeoMatchResult, np.ndarray | None]:
    match = registrar.estimate(image_id, image, map_features, map_state)
    if not match.ok or match.h_low_to_bev_px is None:
        return match, None
    import cv2

    bev = cv2.warpPerspective(
        image,
        np.asarray(match.h_low_to_bev_px, dtype=np.float64),
        (map_state.width_px, map_state.height_px),
    )
    return match, bev


def homography_from_recovery(
    match: GeoMatchResult,
    markers: list[ArucoMarker],
    source_image_shape: tuple[int, int],
) -> HomographyResult:
    if not match.ok or match.h_low_to_world_cm is None:
        raise ValueError("successful overview recovery with world homography is required")
    matrix = np.asarray(match.h_low_to_world_cm, dtype=np.float64)
    return HomographyResult(
        matrix=matrix_to_list(matrix),
        inverse_matrix=matrix_to_list(invert_homography(matrix)),
        used_marker_ids=sorted(marker.marker_id for marker in markers),
        reprojection_error=match.reprojection_error,
        source_image_shape=source_image_shape,
        timestamp=iso_timestamp(),
        warnings=["overview BEV recovered by SIFT against the reference map"],
    )
