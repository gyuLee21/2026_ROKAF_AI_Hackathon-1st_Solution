import json
from pathlib import Path

import pytest

from bda_pipeline.diagnostics.overview_fire_validation import (
    FireExpectation,
    evaluate_fire_predictions,
    load_fire_manifest,
)


def _facility_fire(zone: str) -> dict:
    return {"task": "facility", "status": "fire", "zone": zone}


def test_fire_validation_scores_image_zone_pairs_and_false_positives(tmp_path: Path):
    first = (tmp_path / "first.jpg").resolve()
    second = (tmp_path / "second.jpg").resolve()
    expectations = [
        FireExpectation(first, frozenset({"FA-01", "FA-02"})),
        FireExpectation(second, frozenset()),
    ]
    benchmark = {
        "images": [
            {
                "image": str(first),
                "ok": True,
                "detections": [_facility_fire("FA-01")],
            },
            {
                "image": str(second),
                "ok": True,
                "detections": [_facility_fire("FA-03")],
            },
        ]
    }

    result = evaluate_fire_predictions(expectations, benchmark, min_recall=0.99)

    assert result["true_positive_zone_count"] == 1
    assert result["false_negative_zone_count"] == 1
    assert result["false_positive_zone_count"] == 1
    assert result["recall"] == 0.5
    assert result["precision"] == 0.5
    assert result["passed"] is False


def test_fire_validation_requires_every_image_to_process(tmp_path: Path):
    image = (tmp_path / "fire.jpg").resolve()
    expectations = [FireExpectation(image, frozenset({"FA-01"}))]

    result = evaluate_fire_predictions(expectations, {"images": []}, min_recall=0.99)

    assert result["all_images_processed"] is False
    assert result["false_negative_zone_count"] == 1
    assert result["passed"] is False


def test_fire_validation_requires_precision_and_zero_uncertain_zones(tmp_path: Path):
    image = (tmp_path / "fire.jpg").resolve()
    expectations = [FireExpectation(image, frozenset({"FA-01"}))]
    benchmark = {
        "images": [
            {
                "image": str(image),
                "ok": True,
                "detections": [_facility_fire("FA-01")],
                "uncertain_zones": ["FA-03"],
            }
        ]
    }

    result = evaluate_fire_predictions(
        expectations,
        benchmark,
        min_recall=0.99,
        min_precision=0.95,
        max_uncertain_rate=0.0,
    )

    assert result["recall"] == 1.0
    assert result["precision"] == 1.0
    assert result["uncertain_zone_count"] == 1
    assert result["passed"] is False


def test_fire_manifest_resolves_relative_images_and_validates_zones(tmp_path: Path):
    image = tmp_path / "overview.jpg"
    image.write_bytes(b"image")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"images": [{"image": "overview.jpg", "fire_zones": ["FA-01"]}]}),
        encoding="utf-8",
    )

    loaded = load_fire_manifest(manifest, valid_facility_zones={"FA-01", "FA-02"})

    assert loaded == [FireExpectation(image.resolve(), frozenset({"FA-01"}))]


def test_fire_manifest_rejects_unknown_facility_zone(tmp_path: Path):
    image = tmp_path / "overview.jpg"
    image.write_bytes(b"image")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"images": [{"image": "overview.jpg", "fire_zones": ["RW-01"]}]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown facility zones"):
        load_fire_manifest(manifest, valid_facility_zones={"FA-01"})
