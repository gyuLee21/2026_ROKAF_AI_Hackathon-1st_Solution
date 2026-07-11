import numpy as np

from bda_pipeline.vision.low_alt_registration import compose_bev_to_world, compose_low_to_world
from bda_pipeline.vision.map_geometry import inlier_coverage_ratio, transform_point


def test_low_to_world_composition_applies_bev_scale():
    h_low_to_bev = np.array(
        [[1.0, 0.0, 1000.0], [0.0, 1.0, 500.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    h_low_to_world = compose_bev_to_world(h_low_to_bev, scale_px_per_cm=10)

    assert transform_point(h_low_to_bev, (20, 30)) == (1020.0, 530.0)
    assert transform_point(h_low_to_world, (20, 30)) == (102.0, 53.0)


def test_crop_offset_is_restored_before_world_conversion():
    h_low_to_crop = np.eye(3, dtype=float)

    h_low_to_bev, h_low_to_world = compose_low_to_world(
        h_low_to_crop,
        crop_x0_px=1000,
        crop_y0_px=500,
        scale_px_per_cm=10,
    )

    assert transform_point(h_low_to_bev, (20, 30)) == (1020.0, 530.0)
    assert transform_point(h_low_to_world, (20, 30)) == (102.0, 53.0)


def test_inlier_coverage_ratio_high_when_points_spread_across_frame():
    image_shape = (1000, 2000, 3)
    src_pts = np.array(
        [[0, 0], [2000, 0], [2000, 1000], [0, 1000], [1000, 500]],
        dtype=np.float32,
    )
    mask = np.ones((5, 1), dtype=np.uint8)

    ratio = inlier_coverage_ratio(src_pts, mask, image_shape)

    assert ratio == 1.0


def test_inlier_coverage_ratio_low_when_points_clumped_in_one_quadrant():
    image_shape = (1000, 2000, 3)
    # all inliers sit in a small patch near the bottom-left corner, as would
    # happen if only a sliver of runway floor is visible in an oblique
    # facility close-up shot
    src_pts = np.array(
        [[10, 900], [50, 950], [90, 990], [30, 970]],
        dtype=np.float32,
    )
    mask = np.ones((4, 1), dtype=np.uint8)

    ratio = inlier_coverage_ratio(src_pts, mask, image_shape)

    assert ratio < 0.05


def test_inlier_coverage_ratio_ignores_non_inlier_points():
    image_shape = (1000, 2000, 3)
    src_pts = np.array(
        [[0, 0], [2000, 1000], [10, 10], [20, 20]],
        dtype=np.float32,
    )
    # only the clumped bottom two points are inliers; the spread-out pair is not
    mask = np.array([[0], [0], [1], [1]], dtype=np.uint8)

    ratio = inlier_coverage_ratio(src_pts, mask, image_shape)

    assert ratio < 0.001
