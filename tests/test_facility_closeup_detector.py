from pathlib import Path

import numpy as np

from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.core.event_models import FacilityCloseupTarget, RawDetection
from bda_pipeline.detectors.facility_closeup_detector import FacilityCloseupDetector

CLASS_MAP = load_yaml("configs/class_map.yaml")


def _detector(*, inference_mode: str = "full_frame", class_thresholds: dict | None = None) -> FacilityCloseupDetector:
    return FacilityCloseupDetector(
        model_path=Path("models/facility_closeup/does_not_exist.pt"),
        imgsz=640,
        conf=0.25,
        class_map=CLASS_MAP,
        sahi_config={"class_thresholds": class_thresholds or {}},
        inference_mode=inference_mode,
        dummy_if_missing=True,
    )


def _target() -> FacilityCloseupTarget:
    return FacilityCloseupTarget(
        zone="FA-01",
        world_cm=(80.0, 40.0),
        source_image_id="nadir_001",
        map_version=1,
    )


def test_dummy_prediction_uses_explicit_facility_target():
    detector = _detector()
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    detections = detector.predict(image, "closeup_001.jpg", _target())

    assert len(detections) == 1
    assert detections[0].zone == "FA-01"
    assert detections[0].status == "normal"
    assert detections[0].task == "facility"
    assert detections[0].metadata["source_image_id"] == "nadir_001"


def test_damage_label_maps_to_destroy_status(monkeypatch):
    detector = _detector()
    monkeypatch.setattr(
        detector.engine,
        "predict_full_frame_raw",
        lambda image, image_name: [
            RawDetection(
                label="damage",
                confidence=0.9,
                bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
                metadata={"mode": "test"},
            )
        ],
    )

    detections = detector.predict(np.zeros((100, 100, 3), dtype=np.uint8), "closeup.jpg", _target())

    assert detections[0].status == "destroy"
    assert detections[0].label == "facility"
    assert detections[0].metadata["facility_id"] == "FA-01"


def test_facility_sahi_mode_is_explicitly_selectable(monkeypatch):
    detector = _detector(inference_mode="sahi")
    calls = {"sahi": 0, "full_frame": 0}
    monkeypatch.setattr(
        detector.engine,
        "predict_raw",
        lambda image, image_name: calls.__setitem__("sahi", calls["sahi"] + 1) or [],
    )
    monkeypatch.setattr(
        detector.engine,
        "predict_full_frame_raw",
        lambda image, image_name: calls.__setitem__("full_frame", calls["full_frame"] + 1) or [],
    )

    detector.predict(np.zeros((20, 20, 3), dtype=np.uint8), "closeup.jpg", _target())

    assert calls == {"sahi": 1, "full_frame": 0}


def test_facility_class_threshold_filters_uncertain_damage(monkeypatch):
    detector = _detector(class_thresholds={"normal": 0.25, "damage": 0.90})
    monkeypatch.setattr(
        detector.engine,
        "predict_full_frame_raw",
        lambda image, image_name: [
            RawDetection("damage", 0.89, (0.0, 0.0, 10.0, 10.0))
        ],
    )

    detections = detector.predict(np.zeros((20, 20, 3), dtype=np.uint8), "closeup.jpg", _target())

    assert detections == []
