import numpy as np

from bda_pipeline.vision.low_alt_registration import compose_low_to_world
from bda_pipeline.vision.map_geometry import transform_point


def test_low_to_world_composition_applies_crop_offset_and_scale():
    h_low_to_crop = np.eye(3, dtype=float)
    h_low_to_bev, h_low_to_world = compose_low_to_world(
        h_low_to_crop,
        crop_x0_px=1000,
        crop_y0_px=500,
        scale_px_per_cm=10,
    )

    assert transform_point(h_low_to_bev, (20, 30)) == (1020.0, 530.0)
    assert transform_point(h_low_to_world, (20, 30)) == (102.0, 53.0)
