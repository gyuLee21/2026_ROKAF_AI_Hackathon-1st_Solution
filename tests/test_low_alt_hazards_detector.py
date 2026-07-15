from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.core.event_models import RawDetection
from bda_pipeline.detectors.sahi_low_alt_hazards_detector import SahiLowAltHazardsDetector


def _detector() -> SahiLowAltHazardsDetector:
    return SahiLowAltHazardsDetector(
        Path("models/low_alt_hazards/does_not_exist.pt"),
        load_yaml("configs/class_map.yaml"),
        {
            "conf": 0.20,
            "class_thresholds": {"crater_big": 0.80},
        },
    )


def test_low_alt_hazards_class_order_is_exact():
    assert load_yaml("configs/class_map.yaml")["low_alt_hazards"]["classes"] == {
        0: "cluster",
        1: "dumb",
        2: "missile",
        3: "crater_small",
        4: "crater_medium",
        5: "crater_big",
    }


def test_combined_detector_accepts_six_classes_and_applies_per_class_threshold():
    detector = _detector()
    detections = [
        RawDetection("cluster", 0.21, (0, 0, 1, 1)),
        RawDetection("dumb", 0.30, (0, 0, 1, 1)),
        RawDetection("missile", 0.40, (0, 0, 1, 1)),
        RawDetection("crater_small", 0.50, (0, 0, 1, 1)),
        RawDetection("crater_medium", 0.60, (0, 0, 1, 1)),
        RawDetection("crater_big", 0.79, (0, 0, 1, 1)),
        RawDetection("unknown", 0.99, (0, 0, 1, 1)),
    ]
    detector.engine = SimpleNamespace(
        predict_raw=lambda image, image_name: detections,
        logger=SimpleNamespace(warning=lambda *args: None),
    )

    accepted, diagnostic = detector.predict_with_diagnostics(
        np.zeros((32, 32, 3), dtype=np.uint8),
        "low.jpg",
    )

    assert [detection.label for detection in accepted] == [
        "cluster",
        "dumb",
        "missile",
        "crater_small",
        "crater_medium",
    ]
    assert diagnostic == detections


def test_combined_detector_warmup_delegates_to_one_sahi_engine():
    detector = _detector()
    calls: list[str] = []
    detector.engine = SimpleNamespace(warmup=lambda: calls.append("warmup"))

    detector.warmup()

    assert calls == ["warmup"]
