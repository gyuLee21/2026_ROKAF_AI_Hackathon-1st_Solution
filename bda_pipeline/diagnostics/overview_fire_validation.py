"""Venue validation for overview fire recall using the operational pipeline."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bda_pipeline.diagnostics.model_benchmark import ModelBenchmark
from bda_pipeline.io.json_store import atomic_write_json


@dataclass(frozen=True)
class FireExpectation:
    image: Path
    fire_zones: frozenset[str]


def load_fire_manifest(
    path: Path,
    *,
    valid_facility_zones: set[str],
) -> list[FireExpectation]:
    """Read image-level expected FA zones; relative images use manifest parent."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = raw.get("images") if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("fire validation manifest must contain a non-empty 'images' list")
    expectations: list[FireExpectation] = []
    seen: set[Path] = set()
    for index, item in enumerate(entries):
        if not isinstance(item, dict):
            raise ValueError(f"manifest images[{index}] must be an object")
        raw_image = item.get("image")
        if not isinstance(raw_image, str) or not raw_image.strip():
            raise ValueError(f"manifest images[{index}].image must be a path string")
        image = Path(raw_image)
        if not image.is_absolute():
            image = path.parent / image
        image = image.resolve()
        if image in seen:
            raise ValueError(f"manifest contains duplicate image: {image}")
        if not image.is_file():
            raise FileNotFoundError(f"fire validation image not found: {image}")
        raw_zones = item.get("fire_zones", [])
        if not isinstance(raw_zones, list) or not all(isinstance(zone, str) for zone in raw_zones):
            raise ValueError(f"manifest images[{index}].fire_zones must be a string list")
        zones = frozenset(str(zone).strip() for zone in raw_zones)
        unexpected = set(zones) - valid_facility_zones
        if unexpected:
            raise ValueError(f"manifest has unknown facility zones for {image.name}: {sorted(unexpected)}")
        expectations.append(FireExpectation(image=image, fire_zones=zones))
        seen.add(image)
    if not any(item.fire_zones for item in expectations):
        raise ValueError("fire recall requires at least one expected positive FA zone")
    return expectations


def evaluate_fire_predictions(
    expectations: list[FireExpectation],
    benchmark_report: dict[str, Any],
    *,
    min_recall: float,
) -> dict[str, Any]:
    """Score image/FA-zone pairs, matching the facility_status submission unit."""
    if not 0.0 <= float(min_recall) <= 1.0:
        raise ValueError("min_recall must be between 0 and 1")
    records_by_path = {
        Path(str(record.get("image", ""))).resolve(): record
        for record in benchmark_report.get("images", [])
        if isinstance(record, dict) and record.get("image")
    }
    true_positive = false_negative = false_positive = 0
    exact = 0
    processed = 0
    records: list[dict[str, Any]] = []
    for expectation in expectations:
        benchmark = records_by_path.get(expectation.image.resolve())
        ok = bool(benchmark and benchmark.get("ok"))
        predicted = set()
        if ok and benchmark is not None:
            processed += 1
            for detection in benchmark.get("detections", []):
                if not isinstance(detection, dict):
                    continue
                if (
                    detection.get("task") == "facility"
                    and detection.get("status") == "fire"
                    and isinstance(detection.get("zone"), str)
                ):
                    predicted.add(str(detection["zone"]))
        expected = set(expectation.fire_zones)
        tp = expected & predicted
        fn = expected - predicted
        fp = predicted - expected
        true_positive += len(tp)
        false_negative += len(fn)
        false_positive += len(fp)
        if ok and expected == predicted:
            exact += 1
        records.append(
            {
                "image": str(expectation.image),
                "ok": ok,
                "expected_fire_zones": sorted(expected),
                "predicted_fire_zones": sorted(predicted),
                "true_positive_zones": sorted(tp),
                "false_negative_zones": sorted(fn),
                "false_positive_zones": sorted(fp),
                "error": None if benchmark is None else benchmark.get("error"),
            }
        )
    expected_positive_count = true_positive + false_negative
    recall = true_positive / expected_positive_count if expected_positive_count else 0.0
    precision_denominator = true_positive + false_positive
    precision = true_positive / precision_denominator if precision_denominator else 0.0
    all_processed = processed == len(expectations)
    return {
        "passed": bool(all_processed and expected_positive_count > 0 and recall >= min_recall),
        "min_recall": float(min_recall),
        "all_images_processed": all_processed,
        "image_count": len(expectations),
        "processed_image_count": processed,
        "expected_positive_zone_count": expected_positive_count,
        "true_positive_zone_count": true_positive,
        "false_negative_zone_count": false_negative,
        "false_positive_zone_count": false_positive,
        "recall": recall,
        "precision": precision,
        "exact_image_zone_set_accuracy": exact / len(expectations),
        "images": records,
    }


class OverviewFireValidator:
    def __init__(self, config: dict[str, Any], out_dir: Path, logger: logging.Logger):
        self.config = config
        self.out_dir = out_dir
        self.logger = logger

    def run(self, manifest_path: Path, *, min_recall: float = 0.99) -> dict[str, Any]:
        facility_zones = set(
            self.config.get("field_map", {}).get("zones", {}).get("facility", {})
        )
        expectations = load_fire_manifest(
            manifest_path,
            valid_facility_zones=facility_zones,
        )
        benchmark = ModelBenchmark(
            self.config,
            "overview_damage",
            self.out_dir,
            self.logger,
        ).run([item.image for item in expectations])
        evaluation = evaluate_fire_predictions(
            expectations,
            benchmark,
            min_recall=min_recall,
        )
        overview_model = self.config.get("model_paths", {}).get("models", {}).get(
            "overview_damage", {}
        )
        evaluation.update(
            {
                "task": "overview_fire_venue_validation",
                "manifest": str(manifest_path.resolve()),
                "model_path": str(overview_model.get("path", "")),
                "imgsz": int(overview_model.get("imgsz", 0)),
                "configured_fire_threshold": float(
                    overview_model.get("class_thresholds", {}).get(
                        "fire",
                        overview_model.get("conf", 0.0),
                    )
                ),
                "benchmark_report": str((self.out_dir / "benchmark.json").resolve()),
            }
        )
        atomic_write_json(self.out_dir / "fire_validation.json", evaluation)
        return evaluation
