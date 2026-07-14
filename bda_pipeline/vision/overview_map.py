"""Overview image handling and BEV map creation."""

from __future__ import annotations

import logging
from pathlib import Path
from collections.abc import Callable
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import OverviewMap
from bda_pipeline.core.models import ArucoMarker, HomographyResult
from bda_pipeline.core.time_utils import iso_timestamp
from bda_pipeline.vision.aruco_homography import marker_reference_points
from bda_pipeline.vision.map_geometry import (
    invert_homography,
    matrix_to_list,
    mean_reprojection_error,
    sharpness_laplacian,
    world_to_bev_matrix,
)


def marker_ids(markers: list[ArucoMarker]) -> set[int]:
    return {marker.marker_id for marker in markers}


def has_expected_markers(markers: list[ArucoMarker], expected_ids: list[int], min_expected: int = 4) -> bool:
    expected = set(int(v) for v in expected_ids)
    seen = marker_ids(markers)
    return len(seen & expected) >= min_expected


def homography_result_from_overview(
    overview: OverviewMap,
    source_image_shape: tuple[int, int] | None,
) -> HomographyResult:
    inverse = invert_homography(overview.h_overview_to_world_cm)
    return HomographyResult(
        matrix=overview.h_overview_to_world_cm,
        inverse_matrix=matrix_to_list(inverse),
        used_marker_ids=overview.aruco_ids,
        reprojection_error=overview.reprojection_error,
        source_image_shape=source_image_shape,
        timestamp=iso_timestamp(),
        warnings=list(overview.warnings),
    )


def homography_result_from_bev(overview: OverviewMap) -> HomographyResult:
    scale = float(overview.scale_px_per_cm)
    matrix = np.array(
        [[1.0 / scale, 0.0, 0.0], [0.0, 1.0 / scale, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    inverse = world_to_bev_matrix(scale)
    return HomographyResult(
        matrix=matrix_to_list(matrix),
        inverse_matrix=matrix_to_list(inverse),
        used_marker_ids=list(overview.aruco_ids),
        reprojection_error=overview.reprojection_error,
        source_image_shape=(overview.height_px, overview.width_px),
        timestamp=iso_timestamp(),
        warnings=list(overview.warnings),
    )


class OverviewMapBuilder:
    def __init__(
        self,
        field_map: dict[str, Any],
        scale_px_per_cm: float,
        expected_aruco_ids: list[int],
        min_expected_markers: int = 4,
        use_marker_corners: bool = False,
        image_writer: Callable[[Path, np.ndarray], None] | None = None,
        logger: logging.Logger | None = None,
    ):
        self.field_map = field_map
        self.scale_px_per_cm = float(scale_px_per_cm)
        self.expected_aruco_ids = [int(v) for v in expected_aruco_ids]
        self.min_expected_markers = int(min_expected_markers)
        self.use_marker_corners = bool(use_marker_corners)
        self.image_writer = image_writer
        self.logger = logger or logging.getLogger("bda_pipeline")
        field = field_map.get("field", {})
        self.field_width_cm = float(field.get("width_cm", 500))
        self.field_height_cm = float(field.get("height_cm", 400))

    def is_overview(self, markers: list[ArucoMarker]) -> bool:
        return has_expected_markers(markers, self.expected_aruco_ids, self.min_expected_markers)

    def estimate_observation_homography(
        self,
        markers: list[ArucoMarker],
        source_image_shape: tuple[int, int] | None,
    ) -> HomographyResult | None:
        estimated = self._estimate_world_homography(markers)
        if estimated is None:
            return None
        matrix, used_ids, reprojection_error = estimated
        return HomographyResult(
            matrix=matrix_to_list(matrix),
            inverse_matrix=matrix_to_list(invert_homography(matrix)),
            used_marker_ids=used_ids,
            reprojection_error=reprojection_error,
            source_image_shape=source_image_shape,
            timestamp=iso_timestamp(),
            warnings=[],
        )

    def warp_observation_to_bev(
        self,
        image: np.ndarray,
        image_to_world: HomographyResult,
    ) -> np.ndarray | None:
        try:
            import cv2

            image_to_bev = world_to_bev_matrix(self.scale_px_per_cm) @ np.array(
                image_to_world.matrix,
                dtype=float,
            )
            size = (
                int(round(self.field_width_cm * self.scale_px_per_cm)),
                int(round(self.field_height_cm * self.scale_px_per_cm)),
            )
            return cv2.warpPerspective(image, image_to_bev, size)
        except Exception as exc:
            self.logger.warning("overview observation BEV warp failed: %s", exc)
            return None

    def build(
        self,
        image_id: str,
        image: np.ndarray,
        markers: list[ArucoMarker],
        out_dir: Path,
        map_version: int,
    ) -> tuple[OverviewMap | None, np.ndarray | None]:
        estimated = self._estimate_world_homography(markers)
        if estimated is None:
            return None, None
        h_overview_to_world, used_ids, reprojection_error = estimated

        try:
            import cv2

            h_overview_to_bev = world_to_bev_matrix(self.scale_px_per_cm) @ h_overview_to_world
            width_px = int(round(self.field_width_cm * self.scale_px_per_cm))
            height_px = int(round(self.field_height_cm * self.scale_px_per_cm))
            bev = cv2.warpPerspective(image, h_overview_to_bev, (width_px, height_px))
            out_dir.mkdir(parents=True, exist_ok=True)
            bev_path = out_dir / f"{image_id}_bev.jpg"
            if self.image_writer is None:
                cv2.imwrite(str(bev_path), bev)
            else:
                self.image_writer(bev_path, bev)
            overview = OverviewMap(
                map_version=map_version,
                source_image_id=image_id,
                bev_image_path=bev_path,
                width_px=width_px,
                height_px=height_px,
                scale_px_per_cm=self.scale_px_per_cm,
                h_overview_to_world_cm=matrix_to_list(h_overview_to_world),
                h_overview_to_bev_px=matrix_to_list(h_overview_to_bev),
                aruco_ids=used_ids,
                sharpness=sharpness_laplacian(image),
                reprojection_error=reprojection_error,
            )
            return overview, bev
        except Exception as exc:
            self.logger.warning("overview BEV creation failed image_id=%s: %s", image_id, exc)
            return None, None

    def _estimate_world_homography(
        self,
        markers: list[ArucoMarker],
    ) -> tuple[np.ndarray, list[int], float] | None:
        world_points = {
            int(k): (float(v[0]), float(v[1]))
            for k, v in self.field_map.get("aruco_world_points", {}).items()
        }
        pairs = [
            (marker, world_points[marker.marker_id])
            for marker in markers
            if marker.marker_id in world_points and marker.marker_id in self.expected_aruco_ids
        ]
        if len(pairs) < self.min_expected_markers:
            self.logger.warning("overview rejected: expected ArUco markers not enough ids=%s", sorted(marker_ids(markers)))
            return None

        try:
            import cv2

            src = marker_reference_points(
                [marker for marker, _ in pairs],
                use_marker_corners=self.use_marker_corners,
            )
            dst_world = np.array([world for _, world in pairs], dtype=np.float32)
            h_overview_to_world, _ = cv2.findHomography(src, dst_world, method=0)
            if h_overview_to_world is None:
                self.logger.warning("overview homography calculation returned no matrix")
                return None
            reprojection_error = mean_reprojection_error(src, dst_world, h_overview_to_world)
            return h_overview_to_world, [marker.marker_id for marker, _ in pairs], reprojection_error
        except Exception as exc:
            self.logger.warning("overview homography failed: %s", exc)
            return None
