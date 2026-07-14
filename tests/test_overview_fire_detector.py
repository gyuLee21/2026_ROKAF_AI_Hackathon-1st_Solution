from pathlib import Path

from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.core.models import HomographyResult
from bda_pipeline.detectors.overview_fire_detector import OverviewFireDetector
from bda_pipeline.vision.zone_mapper import ZoneMapper


def _detector() -> OverviewFireDetector:
    return OverviewFireDetector(
        Path("models/overview_fire/does_not_exist.pt"),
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


def test_overview_fire_maps_only_fa_fire_to_facility_state():
    detector = _detector()
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    facility_fire = detector._map_yolo_detection(
        "fire",
        0.8,
        (50.0, 50.0, 150.0, 150.0),
        "overview.jpg",
        _bev_homography(),
        mapper,
    )
    runway_fire = detector._map_yolo_detection(
        "fire",
        0.9,
        (700.0, 1950.0, 800.0, 2050.0),
        "overview.jpg",
        _bev_homography(),
        mapper,
    )

    accepted = detector._postprocess([facility_fire, runway_fire])

    assert accepted == [facility_fire]
    assert facility_fire.task == "facility"
    assert facility_fire.zone == "FA-01"
    assert facility_fire.status == "fire"
    assert facility_fire.metadata["source"] == "overview_fire"


def test_overview_fire_class_map_has_one_expected_class():
    assert load_yaml("configs/class_map.yaml")["overview_fire"]["classes"] == {0: "fire"}
