from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.core.event_models import RawDetection
from bda_pipeline.detectors.sahi_overview_hazards_detector import SahiOverviewHazardsDetector


def _detector() -> SahiOverviewHazardsDetector:
    return SahiOverviewHazardsDetector(
        Path("models/overview_hazards/does_not_exist.pt"),
        load_yaml("configs/class_map.yaml"),
        {
            "conf": 0.10,
            "class_thresholds": {"crater_big": 0.80},
        },
    )


def test_overview_hazards_class_order_matches_low_alt_contract():
    assert load_yaml("configs/class_map.yaml")["overview_hazards"]["classes"] == {
        0: "cluster",
        1: "dumb",
        2: "missile",
        3: "crater_small",
        4: "crater_medium",
        5: "crater_big",
    }


def test_overview_detector_accepts_six_classes_and_applies_thresholds():
    detector = _detector()
    detections = [
        RawDetection("cluster", 0.11, (0, 0, 1, 1)),
        RawDetection("dumb", 0.20, (0, 0, 1, 1)),
        RawDetection("missile", 0.30, (0, 0, 1, 1)),
        RawDetection("crater_small", 0.40, (0, 0, 1, 1)),
        RawDetection("crater_medium", 0.50, (0, 0, 1, 1)),
        RawDetection("crater_big", 0.79, (0, 0, 1, 1)),
        RawDetection("unknown", 0.99, (0, 0, 1, 1)),
    ]
    detector.engine = SimpleNamespace(
        predict_raw=lambda image, image_name: detections,
        logger=SimpleNamespace(warning=lambda *args: None),
    )

    accepted, diagnostic = detector.predict_with_diagnostics(
        np.zeros((32, 32, 3), dtype=np.uint8),
        "overview.jpg",
    )

    assert [detection.label for detection in accepted] == [
        "cluster",
        "dumb",
        "missile",
        "crater_small",
        "crater_medium",
    ]
    assert diagnostic == detections
