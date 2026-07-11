from pathlib import Path

import pytest

from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.core.models import HomographyResult
from bda_pipeline.detectors.overview_damage_detector import OverviewDamageDetector
from bda_pipeline.vision.zone_mapper import ZoneMapper


def _detector() -> OverviewDamageDetector:
    return OverviewDamageDetector(
        Path("models/overview_damage/does_not_exist.pt"),
        imgsz=1280,
        conf=0.25,
        class_map=load_yaml("configs/class_map.yaml"),
    )


def _bev_homography() -> HomographyResult:
    return HomographyResult(
        matrix=[[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]],
        inverse_matrix=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 1.0]],
        used_marker_ids=[1, 2, 3, 4],
        reprojection_error=0.0,
        source_image_shape=(4000, 5000),
        timestamp="test",
    )


def test_overview_damage_maps_crater_and_fire_to_separate_tasks():
    detector = _detector()
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    crater = detector._map_yolo_detection(
        "crater",
        0.9,
        (700.0, 1950.0, 800.0, 2050.0),
        "overview.jpg",
        _bev_homography(),
        mapper,
    )
    fire = detector._map_yolo_detection(
        "fire",
        0.8,
        (50.0, 50.0, 150.0, 150.0),
        "overview.jpg",
        _bev_homography(),
        mapper,
    )

    accepted = detector._postprocess([crater, fire])

    assert [item.task for item in accepted] == ["crater", "facility"]
    assert crater.zone == "RW-02"
    assert crater.size == "small"
    assert fire.zone == "FA-01"
    assert fire.status == "fire"


@pytest.mark.parametrize(
    ("bbox", "expected_size"),
    [
        ((700.0, 1950.0, 800.0, 2050.0), "small"),
        ((650.0, 1925.0, 800.0, 2075.0), "medium"),
        ((650.0, 1905.0, 840.0, 2095.0), "big"),
    ],
)
def test_crater_size_is_derived_only_from_bev_world_area(bbox, expected_size):
    detector = _detector()
    crater = detector._map_yolo_detection(
        "crater",
        0.9,
        bbox,
        "overview.jpg",
        _bev_homography(),
        ZoneMapper(load_yaml("configs/field_map.yaml")),
    )

    assert crater.size == expected_size
