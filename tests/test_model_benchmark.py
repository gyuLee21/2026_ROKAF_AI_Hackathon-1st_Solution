import logging
from pathlib import Path

import cv2
import numpy as np

import bda_pipeline.diagnostics.model_benchmark as benchmark_module
from bda_pipeline.core.config_loader import load_all_configs
from bda_pipeline.core.event_models import RawDetection
from bda_pipeline.diagnostics.model_benchmark import ModelBenchmark, collect_images


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.zeros((64, 96, 3), dtype=np.uint8))


def test_collect_images_is_recursive_sorted_and_filters_extensions(tmp_path):
    _write_image(tmp_path / "b.png")
    _write_image(tmp_path / "nested" / "a.jpg")
    (tmp_path / "ignore.txt").write_text("not an image", encoding="utf-8")

    assert [path.name for path in collect_images(tmp_path)] == ["b.png", "a.jpg"]


def test_low_alt_hazards_benchmark_reuses_one_detector_for_multiple_images(monkeypatch, tmp_path):
    image_dir = tmp_path / "images"
    _write_image(image_dir / "001.jpg")
    _write_image(image_dir / "002.jpg")
    calls: list[str] = []

    class _Detector:
        def predict_raw(self, image, image_name):
            calls.append(image_name)
            return [RawDetection("missile", 0.9, (10, 10, 20, 20))]

    created: list[_Detector] = []

    def make_detector(config, logger):
        detector = _Detector()
        created.append(detector)
        return detector

    monkeypatch.setattr(benchmark_module, "make_low_alt_hazards_detector", make_detector)
    config = load_all_configs("configs/mission.yaml")
    config["event_pipeline"]["preprocessing"]["undistort_enabled"] = False
    out_dir = tmp_path / "out"

    report = ModelBenchmark(config, "low_alt_hazards", out_dir, logging.getLogger("test")).run(
        collect_images(image_dir)
    )

    assert len(created) == 1
    assert calls == ["001.jpg", "002.jpg"]
    assert report["success_count"] == 2
    assert (out_dir / "benchmark.json").exists()
    assert (out_dir / "annotated" / "001.jpg").exists()
    assert (out_dir / "annotated" / "002.jpg").exists()
