import numpy as np

from bda_pipeline.core.config_loader import load_all_configs
from bda_pipeline.core.models import ArucoMarker
from bda_pipeline.vision.aruco_homography import (
    ArucoHomographyEstimator,
    marker_reference_points,
)
from bda_pipeline.vision.overview_map import OverviewMapBuilder


def _markers() -> list[ArucoMarker]:
    return [
        ArucoMarker(1, [(10, 10), (30, 10), (30, 30), (10, 30)], (20, 20)),
        ArucoMarker(2, [(70, 10), (90, 10), (90, 30), (70, 30)], (80, 20)),
        ArucoMarker(3, [(70, 70), (90, 70), (90, 90), (70, 90)], (80, 80)),
        ArucoMarker(4, [(10, 70), (30, 70), (30, 90), (10, 90)], (20, 80)),
    ]


def _field_map() -> dict:
    return {
        "field": {"width_cm": 100, "height_cm": 100},
        "aruco_world_points": {
            1: [0, 0],
            2: [100, 0],
            3: [100, 100],
            4: [0, 100],
        },
    }


def _transform(points: np.ndarray, matrix: list[list[float]]) -> np.ndarray:
    homogeneous = np.column_stack((points, np.ones(len(points))))
    projected = (np.asarray(matrix, dtype=float) @ homogeneous.T).T
    return projected[:, :2] / projected[:, 2:3]


def test_marker_reference_points_select_outward_facing_corners():
    markers = _markers()

    centers = marker_reference_points(markers, use_marker_corners=False)
    outer = marker_reference_points(markers, use_marker_corners=True)

    np.testing.assert_allclose(centers, [[20, 20], [80, 20], [80, 80], [20, 80]])
    np.testing.assert_allclose(outer, [[10, 10], [90, 10], [90, 90], [10, 90]])


def test_overview_homography_maps_marker_outer_corners_to_map_boundary():
    markers = _markers()
    builder = OverviewMapBuilder(
        field_map=_field_map(),
        scale_px_per_cm=1,
        expected_aruco_ids=[1, 2, 3, 4],
        use_marker_corners=True,
    )

    result = builder.estimate_observation_homography(markers, (100, 100))

    assert result is not None
    outer = marker_reference_points(markers, use_marker_corners=True)
    np.testing.assert_allclose(
        _transform(outer, result.matrix),
        [[0, 0], [100, 0], [100, 100], [0, 100]],
        atol=1e-5,
    )


def test_standalone_aruco_estimator_uses_same_outer_corner_policy(monkeypatch):
    markers = _markers()
    estimator = ArucoHomographyEstimator(
        field_map=_field_map(),
        min_markers=4,
        cache_file=None,
        allow_manual_fallback=False,
        use_marker_corners=True,
    )
    monkeypatch.setattr(estimator, "detect_markers", lambda image: markers)

    result = estimator.estimate(np.zeros((100, 100, 3), dtype=np.uint8))

    outer = marker_reference_points(markers, use_marker_corners=True)
    np.testing.assert_allclose(
        _transform(outer, result.matrix),
        [[0, 0], [100, 0], [100, 100], [0, 100]],
        atol=1e-5,
    )


def test_mission_config_enables_outer_corner_mode():
    config = load_all_configs("configs/mission.yaml")
    assert config["event_pipeline"]["overview"]["use_marker_corners"] is True


def test_mission_field_map_matches_venue_marker_layout():
    config = load_all_configs("configs/mission.yaml")
    points = config["field_map"]["aruco_world_points"]

    assert points == {
        1: [0, 0],
        2: [500, 0],
        3: [0, 400],
        4: [500, 400],
    }


def test_operational_overview_builder_maps_venue_marker_layout_without_crossing():
    config = load_all_configs("configs/mission.yaml")
    markers = [
        ArucoMarker(1, [(10, 10), (30, 10), (30, 30), (10, 30)], (20, 20)),
        ArucoMarker(2, [(470, 10), (490, 10), (490, 30), (470, 30)], (480, 20)),
        ArucoMarker(3, [(10, 370), (30, 370), (30, 390), (10, 390)], (20, 380)),
        ArucoMarker(4, [(470, 370), (490, 370), (490, 390), (470, 390)], (480, 380)),
    ]
    builder = OverviewMapBuilder(
        field_map=config["field_map"],
        scale_px_per_cm=config["event_pipeline"]["map_scale_px_per_cm"],
        expected_aruco_ids=config["event_pipeline"]["overview"]["expected_aruco_ids"],
        use_marker_corners=True,
    )

    result = builder.estimate_observation_homography(markers, (400, 500))

    assert result is not None
    outer = marker_reference_points(markers, use_marker_corners=True)
    np.testing.assert_allclose(
        _transform(outer, result.matrix),
        [[0, 0], [500, 0], [0, 400], [500, 400]],
        atol=1e-5,
    )
