from pathlib import Path

import numpy as np

from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.core.event_models import ClassificationPrediction, OverviewMap
from bda_pipeline.detectors.overview_damage_classifier import OverviewDamageClassifier
from bda_pipeline.vision.facility_roi import FacilityRoiCropper


def _overview() -> OverviewMap:
    return OverviewMap(
        map_version=4, source_image_id="overview", bev_image_path=None,
        width_px=5000, height_px=4000, scale_px_per_cm=10.0,
        h_overview_to_world_cm=np.eye(3).tolist(),
        h_overview_to_bev_px=np.eye(3).tolist(), aruco_ids=[1, 2, 3, 4],
    )


def test_overview_damage_uses_shared_crops_and_skips_uncertain_zone():
    classifier = OverviewDamageClassifier(
        model_path=Path("models/overview_damage/does_not_exist.pt"), imgsz=512,
        class_map=load_yaml("configs/class_map.yaml"),
        class_thresholds={"damage": 0.70, "normal": 0.70},
    )
    crops = FacilityRoiCropper(
        load_yaml("configs/field_map.yaml"), scale_px_per_cm=10
    ).extract(np.zeros((4000, 5000, 3), dtype=np.uint8))
    predictions = [
        ClassificationPrediction("normal", 0.9, {"damage": 0.1, "normal": 0.9}, True),
        ClassificationPrediction("damage", 0.8, {"damage": 0.8, "normal": 0.2}, True),
        ClassificationPrediction("damage", 0.6, {"damage": 0.6, "normal": 0.4}, False),
        ClassificationPrediction("normal", 0.9, {"damage": 0.1, "normal": 0.9}, True),
        ClassificationPrediction("damage", 0.9, {"damage": 0.9, "normal": 0.1}, True),
        ClassificationPrediction("normal", 0.9, {"damage": 0.1, "normal": 0.9}, True),
    ]
    classifier.classifier.predict_prepared_batch = lambda images, names: predictions
    result = classifier.predict_crops(crops, "overview.jpg", _overview())
    assert result.uncertain_zones == ["FA-03"]
    assert [(item.zone, item.status) for item in result.detections] == [
        ("FA-01", "normal"), ("FA-02", "destroy"), ("FA-04", "normal"),
        ("FA-05", "destroy"), ("FA-06", "normal"),
    ]
    assert result.predictions["FA-03"].accepted is False
    assert all(crop.classification is None for crop in crops)
