import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bda_pipeline.detectors.sahi_inference import SahiInferenceEngine


def test_sahi_model_load_uses_configured_inference_size(monkeypatch, tmp_path):
    model_path = tmp_path / "best.pt"
    model_path.write_bytes(b"placeholder")
    captured = {}

    class _AutoDetectionModel:
        @staticmethod
        def from_pretrained(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(model=SimpleNamespace(names={0: "item"}, overrides={}))

    monkeypatch.setitem(
        sys.modules,
        "sahi",
        SimpleNamespace(AutoDetectionModel=_AutoDetectionModel),
    )
    engine = SahiInferenceEngine(
        task_name="test",
        model_path=Path(model_path),
        class_names={0: "item"},
        config={
            "imgsz": 1024,
            "slice_width": 1024,
            "conf": 0.2,
            "device": "cuda",
            "precision": "fp16",
        },
    )

    assert engine._load_model() is not None
    assert captured["image_size"] == 1024
    assert engine._plain_model is engine._model.model
    assert engine._plain_model.overrides["quantize"] == 16


def test_sahi_warmup_runs_inference_before_mission(monkeypatch, tmp_path):
    engine = SahiInferenceEngine(
        task_name="uxo",
        model_path=tmp_path / "best.pt",
        class_names={0: "missile"},
        config={"slice_height": 64, "slice_width": 64, "batch_size": 2},
    )
    seen = {}
    monkeypatch.setattr(engine, "_load_model", lambda: object())
    monkeypatch.setattr(
        engine,
        "predict_raw",
        lambda image, image_name: seen.update(shape=image.shape, name=image_name) or [],
    )

    engine.warmup()

    assert seen["shape"] == (64, 128, 3)
    assert "warmup" in seen["name"]


def test_plain_fallback_reuses_sahi_ultralytics_model(monkeypatch, tmp_path):
    engine = SahiInferenceEngine(
        task_name="uxo",
        model_path=tmp_path / "best.pt",
        class_names={0: "missile"},
        config={"imgsz": 64, "conf": 0.2, "device": "cuda", "precision": "fp16"},
    )
    shared_model = Mock()
    shared_model.predict.return_value = []
    engine._plain_model = shared_model

    result = engine._predict_plain_yolo(np.zeros((64, 64, 3), dtype=np.uint8))

    assert result == []
    assert shared_model.predict.call_count == 1
    assert shared_model.predict.call_args.kwargs["quantize"] == 16
    assert shared_model.predict.call_args.kwargs["device"] == "cuda"


def test_full_frame_inference_reuses_loaded_sahi_model(monkeypatch, tmp_path):
    engine = SahiInferenceEngine(
        task_name="facility_closeup",
        model_path=tmp_path / "best.pt",
        class_names={0: "damage"},
        config={"imgsz": 640, "conf": 0.25, "device": "cuda", "precision": "fp16"},
    )
    shared_model = Mock()
    shared_model.predict.return_value = []
    engine._plain_model = shared_model
    monkeypatch.setattr(engine, "_load_model", lambda: object())

    result = engine.predict_full_frame_raw(np.zeros((64, 64, 3), dtype=np.uint8), "closeup.jpg")

    assert result == []
    assert shared_model.predict.call_count == 1
    assert shared_model.predict.call_args.kwargs["imgsz"] == 640


def test_sahi_retries_cuda_oom_with_smaller_batches(monkeypatch, tmp_path):
    calls = []

    def get_sliced_prediction(
        *,
        image,
        detection_model,
        slice_height,
        slice_width,
        overlap_height_ratio,
        overlap_width_ratio,
        postprocess_match_threshold,
        verbose,
        postprocess_class_agnostic=False,
        batch_size=1,
        perform_standard_pred=True,
    ):
        calls.append(
            (
                batch_size,
                perform_standard_pred,
                postprocess_match_threshold,
                postprocess_class_agnostic,
            )
        )
        if batch_size > 1:
            raise RuntimeError("CUDA out of memory")
        return SimpleNamespace(object_prediction_list=[])

    monkeypatch.setitem(
        sys.modules,
        "sahi.predict",
        SimpleNamespace(get_sliced_prediction=get_sliced_prediction),
    )
    engine = SahiInferenceEngine(
        task_name="uxo",
        model_path=tmp_path / "best.pt",
        class_names={0: "missile"},
        config={
            "slice_height": 1024,
            "slice_width": 1024,
            "batch_size": 4,
            "min_batch_size": 1,
            "retry_on_cuda_oom": True,
            "perform_standard_pred": False,
            "postprocess_match_threshold": 0.45,
            "postprocess_class_agnostic": False,
        },
    )
    monkeypatch.setattr(engine, "_load_model", lambda: object())
    monkeypatch.setattr(engine, "_release_unused_cuda_cache", lambda: None)

    assert engine.predict_raw(np.zeros((64, 64, 3), dtype=np.uint8), "uxo.jpg") == []
    assert calls == [
        (4, False, 0.45, False),
        (2, False, 0.45, False),
        (1, False, 0.45, False),
    ]
    assert engine._last_effective_batch_size == 1


def test_sahi_does_not_hide_exhausted_cuda_oom_with_full_frame(monkeypatch, tmp_path):
    def get_sliced_prediction(*, batch_size=1, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setitem(
        sys.modules,
        "sahi.predict",
        SimpleNamespace(get_sliced_prediction=get_sliced_prediction),
    )
    engine = SahiInferenceEngine(
        task_name="uxo",
        model_path=tmp_path / "best.pt",
        class_names={0: "missile"},
        config={"batch_size": 1, "fallback_to_full_frame": True},
    )
    monkeypatch.setattr(engine, "_load_model", lambda: object())
    plain_fallback = Mock()
    monkeypatch.setattr(engine, "_predict_plain_yolo", plain_fallback)

    with pytest.raises(RuntimeError, match="CUDA OOM after batch-size retries"):
        engine.predict_raw(np.zeros((64, 64, 3), dtype=np.uint8), "uxo.jpg")
    plain_fallback.assert_not_called()
