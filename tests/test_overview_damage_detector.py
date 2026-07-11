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
        "crater_small",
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
    assert crater.metadata["size_source"] == "model_class"
    assert fire.zone == "FA-01"
    assert fire.status == "fire"


@pytest.mark.parametrize(
    ("label", "expected_size"),
    [
        ("crater_small", "small"),
        ("crater_medium", "medium"),
        ("crater_big", "big"),
    ],
)
def test_crater_size_is_derived_from_model_class(label, expected_size):
    detector = _detector()
    crater = detector._map_yolo_detection(
        label,
        0.9,
        (700.0, 1950.0, 800.0, 2050.0),
        "overview.jpg",
        _bev_homography(),
        ZoneMapper(load_yaml("configs/field_map.yaml")),
    )

    assert crater.size == expected_size
    assert crater.metadata["source_class"] == label


def test_overview_class_map_has_four_expected_classes():
    classes = load_yaml("configs/class_map.yaml")["overview_damage"]["classes"]

    assert classes == {
        0: "crater_small",
        1: "crater_medium",
        2: "crater_big",
        3: "fire",
    }
