from pathlib import Path

import numpy as np

from bda_pipeline.core.event_models import OverviewMap
from bda_pipeline.vision.global_map_features import GlobalMapFeatureBuilder
from bda_pipeline.vision.low_alt_registration import LowAltRegistrar
from bda_pipeline.vision.map_geometry import transform_point


def _map_state() -> OverviewMap:
    return OverviewMap(
        map_version=1,
        source_image_id="overview_001",
        bev_image_path=Path("bev.jpg"),
        width_px=600,
        height_px=400,
        scale_px_per_cm=1.0,
        h_overview_to_world_cm=np.eye(3).tolist(),
        h_overview_to_bev_px=np.eye(3).tolist(),
        aruco_ids=[1, 2, 3, 4],
    )


def test_global_map_sift_recovers_low_image_location():
    rng = np.random.default_rng(42)
    bev = rng.integers(0, 256, size=(400, 600, 3), dtype=np.uint8)
    low = bev[100:300, 150:450].copy()
    features = GlobalMapFeatureBuilder(nfeatures=3000).build(bev, map_version=1)
    assert features is not None
    assert features.feature_count > 100

    registrar = LowAltRegistrar(
        {
            "low_sift_nfeatures": 1500,
            "min_good_matches": 10,
            "min_inliers": 8,
            "min_inlier_ratio": 0.5,
            "max_reprojection_error_px": 2.0,
            "ransac_reproj_threshold_px": 2.0,
            "footprint_margin_px": 5,
            "min_inlier_coverage_ratio": 0.05,
        }
    )
    result = registrar.estimate("low_001", low, features, _map_state())

    assert result.ok, result.reason
    assert result.registration_source == "global_map"
    assert result.h_low_to_bev_px is not None
    mapped_center = transform_point(result.h_low_to_bev_px, (150.0, 100.0))
    assert np.allclose(mapped_center, (300.0, 200.0), atol=1.0)
    assert registrar._matcher_map_version == 1


def test_global_map_registration_rejects_stale_feature_cache():
    rng = np.random.default_rng(7)
    bev = rng.integers(0, 256, size=(200, 300, 3), dtype=np.uint8)
    features = GlobalMapFeatureBuilder(nfeatures=500).build(bev, map_version=1)
    assert features is not None
    map_state = _map_state()
    map_state.map_version = 2

    result = LowAltRegistrar({}).estimate("low_002", bev, features, map_state)

    assert not result.ok
    assert result.reason == "stale_global_map_features"
