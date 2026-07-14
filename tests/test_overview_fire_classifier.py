from pathlib import Path

import numpy as np

from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.core.event_models import ClassificationPrediction, OverviewMap
from bda_pipeline.detectors.overview_fire_classifier import OverviewFireClassifier
from bda_pipeline.vision.facility_roi import FacilityRoiCropper


def _overview() -> OverviewMap:
    return OverviewMap(
        map_version=3,
        source_image_id="overview",
        bev_image_path=None,
        width_px=5000,
        height_px=4000,
        scale_px_per_cm=10.0,
        h_overview_to_world_cm=np.eye(3).tolist(),
        h_overview_to_bev_px=np.eye(3).tolist(),
        aruco_ids=[1, 2, 3, 4],
    )


def _classifier() -> OverviewFireClassifier:
    return OverviewFireClassifier(
        model_path=Path("models/overview_fire/does_not_exist.pt"),
        imgsz=512,
        class_map=load_yaml("configs/class_map.yaml"),
        field_map=load_yaml("configs/field_map.yaml"),
        scale_px_per_cm=10,
        class_thresholds={"fire1": 0.60, "fire2": 0.60, "nonfire": 0.60},
        batch_size=6,
    )


def test_facility_roi_cropper_uses_exact_80cm_world_boxes_at_10px_per_cm():
    cropper = FacilityRoiCropper(
        load_yaml("configs/field_map.yaml"),
        scale_px_per_cm=10,
        roi_size_cm=(80, 80),
    )

    assert cropper.pixel_bbox_for_zone("FA-01") == (400, 0, 1200, 800)
    assert cropper.pixel_bbox_for_zone("FA-02") == (2100, 0, 2900, 800)
    assert cropper.pixel_bbox_for_zone("FA-03") == (3800, 0, 4600, 800)
    assert cropper.pixel_bbox_for_zone("FA-04") == (400, 3200, 1200, 4000)
    assert cropper.pixel_bbox_for_zone("FA-05") == (2100, 3200, 2900, 4000)
    assert cropper.pixel_bbox_for_zone("FA-06") == (3800, 3200, 4600, 4000)

    crops = cropper.extract(np.zeros((4000, 5000, 3), dtype=np.uint8))

    assert [crop.zone for crop in crops] == [f"FA-{index:02d}" for index in range(1, 7)]
    assert all(crop.image.shape[:2] == (800, 800) for crop in crops)
    assert all(crop.padding_ltrb == (0, 0, 0, 0) for crop in crops)


def test_overview_fire_classification_keeps_crop_zone_identity_and_uncertain_policy():
    classifier = _classifier()
    predictions = [
        ClassificationPrediction("nonfire", 0.91, {"fire1": 0.04, "fire2": 0.05, "nonfire": 0.91}, True),
        ClassificationPrediction("fire1", 0.88, {"fire1": 0.88, "fire2": 0.08, "nonfire": 0.04}, True),
        ClassificationPrediction("nonfire", 0.90, {"fire1": 0.05, "fire2": 0.05, "nonfire": 0.90}, True),
        ClassificationPrediction("fire2", 0.58, {"fire1": 0.10, "fire2": 0.58, "nonfire": 0.32}, False),
        ClassificationPrediction("nonfire", 0.93, {"fire1": 0.03, "fire2": 0.04, "nonfire": 0.93}, True),
        ClassificationPrediction("fire2", 0.81, {"fire1": 0.10, "fire2": 0.81, "nonfire": 0.09}, True),
    ]
    captured_names: list[str] = []

    def _predict(images, names):
        assert len(images) == 6
        captured_names.extend(names)
        return predictions

    classifier.classifier.predict_prepared_batch = _predict

    result = classifier.predict(
        np.zeros((4000, 5000, 3), dtype=np.uint8),
        "overview.jpg",
        _overview(),
    )

    assert captured_names == [f"overview.jpg::FA-{index:02d}" for index in range(1, 7)]
    assert result.uncertain_zones == ["FA-04"]
    assert result.complete is False
    assert [(item.zone, item.status) for item in result.detections] == [
        ("FA-01", "normal"),
        ("FA-02", "fire"),
        ("FA-03", "normal"),
        ("FA-05", "normal"),
        ("FA-06", "fire"),
    ]
    fa2 = next(item for item in result.detections if item.zone == "FA-02")
    assert fa2.metadata["source"] == "overview_fire_classification"
    assert result.crops[1].source_overview_id == "overview.jpg"
    assert result.crops[1].map_version == 3
    assert fa2.metadata["crop_index"] == 2
    assert fa2.metadata["map_version"] == 3
    assert fa2.metadata["classification_label"] == "fire1"
    fa6 = next(item for item in result.detections if item.zone == "FA-06")
    assert fa6.metadata["classification_label"] == "fire2"


def test_overview_fire_class_map_has_three_classification_labels():
    assert load_yaml("configs/class_map.yaml")["overview_fire"]["classes"] == {
        0: "fire1",
        1: "fire2",
        2: "nonfire",
    }
