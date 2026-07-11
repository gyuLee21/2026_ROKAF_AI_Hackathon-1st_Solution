from pathlib import Path

import numpy as np

from bda_pipeline.core.event_models import CandidateCrop, CachedCandidateCrop, OverviewMap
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


def _cached_crop(crop_id: str, image: np.ndarray, x0: int, y0: int) -> CachedCandidateCrop:
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = cv2.SIFT_create(nfeatures=2000).detectAndCompute(gray, None)
    return CachedCandidateCrop(
        crop=CandidateCrop(crop_id, x0, y0, image.shape[1], image.shape[0], []),
        image=image,
        keypoints=keypoints,
        descriptors=descriptors,
    )


def test_candidate_crop_sift_selects_correct_crop_and_restores_offset():
    rng = np.random.default_rng(42)
    correct = rng.integers(0, 256, size=(200, 300, 3), dtype=np.uint8)
    wrong = rng.integers(0, 256, size=(200, 300, 3), dtype=np.uint8)
    cache = [
        _cached_crop("wrong", wrong, 0, 0),
        _cached_crop("rw_tw", correct, 150, 100),
    ]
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

    result = registrar.estimate("low_001", correct.copy(), cache, _map_state())

    assert result.ok, result.reason
    assert result.best_crop_id == "rw_tw"
    assert result.registration_source == "candidate_crop:rw_tw"
    assert result.h_low_to_bev_px is not None
    mapped_center = transform_point(result.h_low_to_bev_px, (150.0, 100.0))
    assert np.allclose(mapped_center, (300.0, 200.0), atol=1.0)


def test_candidate_crop_registration_requires_cached_features():
    empty = CachedCandidateCrop(
        crop=CandidateCrop("empty", 0, 0, 100, 100, []),
        image=np.zeros((100, 100, 3), dtype=np.uint8),
    )

    result = LowAltRegistrar({}).estimate(
        "low_002",
        np.zeros((100, 100, 3), dtype=np.uint8),
        [empty],
        _map_state(),
    )

    assert not result.ok
    assert result.reason == "no_candidate_crop_features"
