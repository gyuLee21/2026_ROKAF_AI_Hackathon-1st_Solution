from bda_pipeline.core.models import ArucoMarker
from bda_pipeline.vision.overview_map import has_expected_markers


def _marker(marker_id: int) -> ArucoMarker:
    return ArucoMarker(marker_id=marker_id, corners_px=[], center_px=(0.0, 0.0))


def test_expected_four_aruco_markers_routes_overview():
    markers = [_marker(1), _marker(2), _marker(3), _marker(4)]

    assert has_expected_markers(markers, [1, 2, 3, 4], min_expected=4)


def test_missing_aruco_marker_routes_low_alt():
    markers = [_marker(1), _marker(2), _marker(3)]

    assert not has_expected_markers(markers, [1, 2, 3, 4], min_expected=4)
