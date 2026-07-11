import sys
from pathlib import Path
from types import SimpleNamespace

from bda_pipeline.detectors.sahi_inference import SahiInferenceEngine


def test_sahi_model_load_uses_configured_inference_size(monkeypatch, tmp_path):
    model_path = tmp_path / "best.pt"
    model_path.write_bytes(b"placeholder")
    captured = {}

    class _AutoDetectionModel:
        @staticmethod
        def from_pretrained(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(model=SimpleNamespace(names={0: "item"}))

    monkeypatch.setitem(
        sys.modules,
        "sahi",
        SimpleNamespace(AutoDetectionModel=_AutoDetectionModel),
    )
    engine = SahiInferenceEngine(
        task_name="test",
        model_path=Path(model_path),
        class_names={0: "item"},
        config={"imgsz": 1024, "slice_width": 1024, "conf": 0.2, "device": "cuda"},
    )

    assert engine._load_model() is not None
    assert captured["image_size"] == 1024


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
