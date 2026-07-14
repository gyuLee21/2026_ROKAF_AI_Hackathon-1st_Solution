from types import SimpleNamespace

import numpy as np

from bda_pipeline.core.event_models import (
    FacilityCloseupTarget,
    FacilityConditionPrediction,
    RawDetection,
)
from bda_pipeline.detectors.facility_closeup_detector import FacilityCloseupDetector
from bda_pipeline.detectors.facility_crop import pad_image_to_square


def _target() -> FacilityCloseupTarget:
    return FacilityCloseupTarget(
        zone="FA-01",
        world_cm=(80.0, 40.0),
        source_image_id="nadir_001",
        map_version=1,
    )


def _detector(
    detections: list[RawDetection],
    prediction: FacilityConditionPrediction | None,
) -> FacilityCloseupDetector:
    classifier = SimpleNamespace(
        prepare_input=lambda image: pad_image_to_square(image, 114),
        predict_prepared=lambda image, name: prediction,
    )
    return FacilityCloseupDetector(
        building_detector=SimpleNamespace(predict_raw=lambda image, name: detections),
        condition_classifier=classifier,
        bbox_margin_ratio=0.0,
        fallback_mode="center_crop",
        fallback_center_crop_ratio=0.60,
    )


def test_center_nearest_building_is_cropped_before_damage_classification():
    detections = [
        RawDetection("building", 0.95, (40.0, 40.0, 60.0, 60.0)),
        RawDetection("building", 0.80, (5.0, 10.0, 55.0, 70.0)),
    ]
    prediction = FacilityConditionPrediction("damage", 0.91, {"damage": 0.91, "normal": 0.09}, True)
    detector = _detector(detections, prediction)

    result = detector.predict(np.zeros((100, 100, 3), dtype=np.uint8), "closeup.jpg", _target())

    assert result.selected_bbox == (40.0, 40.0, 60.0, 60.0)
    assert result.crop_bbox == result.selected_bbox
    assert result.crop_bbox == (40.0, 40.0, 60.0, 60.0)
    assert result.classification_crop.shape == (20, 20, 3)
    assert result.classification_padding == (0, 0, 0, 0)
    assert result.final_detection is not None
    assert result.final_detection.status == "destroy"
    assert result.final_detection.zone == "FA-01"
    assert result.final_detection.metadata["building_selection_policy"] == "center_nearest"


def test_zero_building_detection_uses_center_sixty_percent_fallback():
    prediction = FacilityConditionPrediction("normal", 0.93, {"damage": 0.07, "normal": 0.93}, True)
    detector = _detector([], prediction)

    result = detector.predict(np.zeros((80, 100, 3), dtype=np.uint8), "closeup.jpg", _target())

    assert result.fallback_used is True
    assert result.fallback_reason == "no_building_detection"
    assert result.selected_bbox is None
    assert result.crop_bbox == (20.0, 16.0, 80.0, 64.0)
    assert result.classification_crop.shape == (60, 60, 3)
    assert result.classification_padding == (0, 6, 0, 6)
    assert result.final_detection is not None
    assert result.final_detection.status == "normal"


def test_uncertain_classification_does_not_create_state_detection():
    prediction = FacilityConditionPrediction("damage", 0.69, {"damage": 0.69, "normal": 0.31}, False)
    detector = _detector([RawDetection("building", 0.9, (10.0, 10.0, 90.0, 90.0))], prediction)

    result = detector.predict(np.zeros((100, 100, 3), dtype=np.uint8), "closeup.jpg", _target())

    assert result.classification is not None
    assert result.classification.accepted is False
    assert result.final_detection is None


def test_closeup_result_serialization_excludes_crop_pixels():
    prediction = FacilityConditionPrediction("damage", 0.95, {"damage": 0.95, "normal": 0.05}, True)
    detector = _detector([], prediction)

    result = detector.predict(np.zeros((20, 20, 3), dtype=np.uint8), "closeup.jpg", _target())
    payload = result.to_dict()

    assert "classification_crop" not in payload
    assert payload["final_detection"]["status"] == "destroy"
