import numpy as np

from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.core.mission_state import MissionState
from bda_pipeline.detectors.facility_closeup_detector import FacilityCloseupDetector
from bda_pipeline.vision.zone_mapper import ZoneMapper

CLASS_MAP = load_yaml("configs/class_map.yaml")
FIELD_MAP = load_yaml("configs/field_map.yaml")


def _detector(max_position_age_sec: float = 5.0) -> FacilityCloseupDetector:
    return FacilityCloseupDetector(
        model_path=__import__("pathlib").Path("models/facility_closeup/does_not_exist.pt"),
        imgsz=640,
        conf=0.25,
        class_map=CLASS_MAP,
        max_position_age_sec=max_position_age_sec,
        dummy_if_missing=True,
    )


def _state() -> MissionState:
    zone_mapper = ZoneMapper(FIELD_MAP)
    return MissionState("TEST1234", zone_mapper, CLASS_MAP)


def test_dummy_prediction_resolves_zone_from_recent_position():
    detector = _detector()
    state = _state()
    state.update_last_known_position((80.0, 40.0), image_id="nadir_001")  # inside FA-01
    zone_mapper = ZoneMapper(FIELD_MAP)
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    detections = detector.predict(image, "closeup_001.jpg", state, zone_mapper)

    assert len(detections) == 1
    assert detections[0].zone == "FA-01"
    assert detections[0].status == "normal"
    assert detections[0].task == "facility"


def test_dummy_prediction_skips_when_no_recent_position():
    detector = _detector()
    state = _state()  # no last_known_position recorded
    zone_mapper = ZoneMapper(FIELD_MAP)
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    detections = detector.predict(image, "closeup_002.jpg", state, zone_mapper)

    assert detections == []


def test_dummy_prediction_skips_when_position_stale():
    detector = _detector(max_position_age_sec=5.0)
    state = _state()
    state.update_last_known_position((80.0, 40.0), image_id="nadir_001", timestamp=0.0)
    zone_mapper = ZoneMapper(FIELD_MAP)
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    detections = detector.predict(image, "closeup_003.jpg", state, zone_mapper)

    assert detections == []


def test_postprocess_maps_damage_label_to_destroy_status():
    detector = _detector()
    from bda_pipeline.core.models import Detection

    det = Detection(
        task="facility",
        label="damage",
        confidence=0.9,
        bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        center_px=(5.0, 5.0),
        center_world=(80.0, 40.0),
        zone="FA-01",
        size=None,
        status=None,
        image_name="closeup_004.jpg",
        metadata={},
    )

    result = detector._postprocess([det])

    assert result[0].status == "destroy"
    assert result[0].label == "facility"
    assert result[0].metadata["facility_id"] == "FA-01"
