from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bda_pipeline.detectors.image_classifier import YoloImageClassifier


class _Values:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return list(self._values)


def _result(top1: int, confidence: float, values: list[float]):
    return SimpleNamespace(
        probs=SimpleNamespace(top1=top1, top1conf=confidence, data=_Values(values))
    )


def _classifier() -> YoloImageClassifier:
    return YoloImageClassifier(
        task_name="overview_fire",
        model_path=Path("missing.pt"),
        imgsz=512,
        class_names={0: "fire", 1: "non_fire"},
        class_thresholds={"fire": 0.60, "non_fire": 0.60},
    )


def test_shared_classifier_applies_per_class_threshold_to_batch():
    classifier = _classifier()
    classifier.runtime.predict = lambda images: [
        _result(0, 0.75, [0.75, 0.25]),
        _result(1, 0.55, [0.45, 0.55]),
    ]

    predictions = classifier.predict_prepared_batch(
        [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(2)],
        ["FA-01", "FA-02"],
    )

    assert predictions[0].label == "fire" and predictions[0].accepted is True
    assert predictions[1].label == "non_fire" and predictions[1].accepted is False


def test_shared_classifier_rejects_result_count_mismatch():
    classifier = _classifier()
    classifier.runtime.predict = lambda images: []

    with pytest.raises(RuntimeError, match="batch result count mismatch"):
        classifier.predict_prepared_batch(
            [np.zeros((8, 8, 3), dtype=np.uint8)],
            ["FA-01"],
        )
