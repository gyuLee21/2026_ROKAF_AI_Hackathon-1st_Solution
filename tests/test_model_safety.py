from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bda_pipeline.app.run_mission import main
from bda_pipeline.detectors.base_detector import (
    BaseDetector,
    passes_class_threshold,
    precision_predict_kwargs,
    validate_model_class_names,
)
from bda_pipeline.detectors.sahi_inference import SahiInferenceEngine


def test_sahi_missing_model_fails_in_operational_mode(tmp_path: Path):
    engine = SahiInferenceEngine(
        task_name="low_alt_hazards",
        model_path=tmp_path / "missing.pt",
        class_names={0: "cluster"},
        config={},
    )

    with pytest.raises(FileNotFoundError, match="low_alt_hazards model not found"):
        engine.predict_raw(np.zeros((32, 32, 3), dtype=np.uint8), "input.jpg")


def test_server_send_rejects_explicit_dummy_mode():
    with pytest.raises(ValueError, match="dummy model mode is forbidden"):
        main(["--send", "--allow-dummy-models", "--no-watch"])


def test_model_warmup_uses_explicit_cuda_device(monkeypatch, tmp_path: Path):
    detector = BaseDetector(
        model_path=tmp_path / "best.pt",
        imgsz=1280,
        conf=0.25,
        device="cuda",
        precision="fp16",
    )
    model = Mock()
    monkeypatch.setattr(detector, "_load_model", lambda: model)

    detector.warmup()

    assert model.predict.call_args.kwargs["device"] == "cuda"
    assert model.predict.call_args.kwargs["imgsz"] == 1280
    assert model.predict.call_args.kwargs["quantize"] == 16


def test_invalid_inference_precision_is_rejected():
    with pytest.raises(ValueError, match="unsupported inference precision"):
        precision_predict_kwargs("int4")


def test_class_threshold_overrides_global_threshold_per_label():
    thresholds = {"fire": 0.90, "crater_small": 0.60}

    assert passes_class_threshold("fire", 0.89, thresholds, 0.25) is False
    assert passes_class_threshold("fire", 0.90, thresholds, 0.25) is True
    assert passes_class_threshold("crater_big", 0.30, thresholds, 0.25) is True


def test_model_class_metadata_mismatch_fails_fast():
    model = SimpleNamespace(names={0: "dumb", 1: "cluster", 2: "missile"})

    with pytest.raises(RuntimeError, match="class order mismatch"):
        validate_model_class_names(
            model,
            {0: "cluster", 1: "dumb", 2: "missile"},
            "low_alt_hazards",
        )
