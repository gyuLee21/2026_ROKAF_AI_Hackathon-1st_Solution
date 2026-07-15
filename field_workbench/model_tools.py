"""모델 직접 추론 및 dataset 정량 검증 명령.

입력 경로:
- ``model-check --config configs/venue.yaml --task ... --images <사진/폴더>``
- ``model-val --config configs/venue.yaml --task ... --data <dataset root or YOLO data.yaml>``

출력 경로:
- ``model-check``: annotated 사진과 ``benchmark.json``을 ``--out`` 아래 저장한다.
- ``model-val``: Ultralytics validation plot과 ``result.json``을 ``--out`` 아래 저장한다.

확인 목적:
- model-check는 실전 추론 방식 그대로 실행한다. overview=BEV FA ROI 6-crop batch
  classification, UXO=SAHI, facility=설정된 full_frame/SAHI를 결과 JSON에 명시한다.
- model-val은 base YOLO 자체의 precision/recall/mAP를 확인하며 SAHI를 사용하지 않는다.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from bda_pipeline.core.config_loader import load_all_configs, load_yaml
from bda_pipeline.core.time_utils import timestamp_for_path
from bda_pipeline.diagnostics.model_benchmark import ModelBenchmark, collect_images
from bda_pipeline.detectors.base_detector import validate_model_class_names
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.vision.preprocess import ImagePreprocessor, load_image, save_image
from field_workbench.common import json_safe
from field_workbench.tile_low_alt_hazards import tile_origins


CHECK_TASKS = (
    "overview_fire",
    "low_alt_hazards",
    "facility_building",
    "facility_condition",
    "facility_closeup",
)
VAL_TASKS = (
    "overview_fire",
    "overview_fire_binary",
    "overview_damage",
    "low_alt_hazards",
    "facility_building",
    "facility_condition",
)


def register(subparsers) -> None:
    check = subparsers.add_parser("model-check", help="run mission-equivalent visual inference")
    check.add_argument("--task", required=True, choices=CHECK_TASKS)
    check.add_argument("--images", required=True, type=Path)
    check.add_argument("--config", default="configs/mission.yaml")
    check.add_argument("--out", type=Path)
    check.set_defaults(handler=run_model_check)

    validate = subparsers.add_parser("model-val", help="run Ultralytics dataset metrics")
    validate.add_argument("--task", required=True, choices=VAL_TASKS)
    validate.add_argument("--data", required=True, type=Path)
    validate.add_argument("--config", default="configs/mission.yaml")
    validate.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="dataset split to evaluate",
    )
    validate.add_argument("--out", type=Path)
    validate.set_defaults(handler=run_model_val)


def inference_strategy(config: dict[str, Any], task: str) -> dict[str, Any]:
    event = config.get("event_pipeline", {})
    if task == "low_alt_hazards":
        sahi = event.get("sahi_low_alt_hazards", {})
        return {"mode": "sahi", "tile": [sahi.get("slice_width", 1024), sahi.get("slice_height", 1024)], "overlap": [sahi.get("overlap_width_ratio", 0.2), sahi.get("overlap_height_ratio", 0.2)], "batch_size": sahi.get("batch_size", 1)}
    if task == "facility_building":
        return {"mode": "full_frame_building_detection", "sahi": None}
    if task == "facility_condition":
        return {"mode": "classification_crop", "sahi": None}
    if task == "facility_closeup":
        facility = event.get("facility_closeup", {})
        return {
            "mode": "building_detect_center_nearest_crop_classify",
            "sahi": None,
            "selection_policy": facility.get("selection_policy", "center_nearest"),
            "bbox_margin_ratio": facility.get("bbox_margin_ratio", 0.0),
            "fallback_mode": facility.get("fallback_mode", "center_crop"),
            "fallback_center_crop_ratio": facility.get("fallback_center_crop_ratio", 0.60),
        }
    if task in {"overview_fire", "overview_damage"}:
        overview_fire = event.get("overview_fire", {})
        return {
            "mode": "bev_facility_roi_batch_classification",
            "sahi": None,
            "roi_size_cm": overview_fire.get("roi_size_cm", [80, 80]),
            "batch_size": overview_fire.get("batch_size", 6),
        }
    return {"mode": "full_frame", "sahi": None}


def _default_out(command: str, task: str) -> Path:
    return Path("runs/field_workbench") / timestamp_for_path() / f"{command}_{task}"


def _save_sahi_tile_grids(
    config: dict[str, Any],
    images: list[Path],
    out_dir: Path,
    strategy: dict[str, Any],
    logger: logging.Logger,
) -> Path | None:
    if strategy.get("mode") != "sahi":
        return None
    import cv2

    tile_width, tile_height = (int(value) for value in strategy["tile"])
    overlap_width, overlap_height = (float(value) for value in strategy["overlap"])
    preprocessor = ImagePreprocessor(
        config.get("event_pipeline", {}).get("preprocessing", {}),
        logger=logger,
    )
    grid_dir = out_dir / "tile_grid"
    for path in images:
        image = preprocessor.process(load_image(path))
        canvas = image.copy()
        height, width = canvas.shape[:2]
        index = 0
        for tile_y in tile_origins(height, tile_height, overlap_height):
            for tile_x in tile_origins(width, tile_width, overlap_width):
                index += 1
                end_x, end_y = min(tile_x + tile_width, width), min(tile_y + tile_height, height)
                cv2.rectangle(canvas, (tile_x, tile_y), (end_x - 1, end_y - 1), (255, 0, 255), 3)
                cv2.putText(canvas, f"tile {index}", (tile_x + 8, tile_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 0, 255), 2)
        if not save_image(grid_dir / f"{path.stem}_tile_grid.jpg", canvas):
            raise RuntimeError(f"failed to save SAHI tile grid for {path}")
    return grid_dir


def run_model_check(args: argparse.Namespace) -> int:
    images = collect_images(args.images)
    if not images:
        raise FileNotFoundError(f"no supported images found: {args.images}")
    config = load_all_configs(args.config)
    config.setdefault("pipeline", {})["dummy_if_model_missing"] = False
    out_dir = args.out or _default_out("model_check", args.task)
    logger = logging.getLogger("field_workbench.model_check")
    report = ModelBenchmark(config, args.task, out_dir, logger).run(images)
    strategy = inference_strategy(config, args.task)
    tile_grid_dir = _save_sahi_tile_grids(config, images, out_dir, strategy, logger)
    report["inference_strategy"] = strategy
    models = config.get("model_paths", {}).get("models", {})
    report["model_config"] = (
        {
            "facility_building": models.get("facility_building", {}),
            "facility_condition": models.get("facility_condition", {}),
        }
        if args.task == "facility_closeup"
        else models.get(args.task, {})
    )
    report["where_to_check"] = {
        "annotated_images": str((out_dir / "annotated").resolve()),
        "bev_images": str((out_dir / "bev").resolve()) if args.task == "overview_fire" else None,
        "sahi_tile_grids": str(tile_grid_dir.resolve()) if tile_grid_dir else None,
        "report": str((out_dir / "benchmark.json").resolve()),
    }
    atomic_write_json(out_dir / "benchmark.json", json_safe(report))
    print(f"strategy: {report['inference_strategy']['mode']}")
    print(f"report: {out_dir / 'benchmark.json'}")
    return 0 if report["success_count"] == report["image_count"] else 1


def _expected_names(config: dict[str, Any], task: str) -> list[str]:
    values = config.get("class_map", {}).get(task, {}).get("classes", {})
    if isinstance(values, dict):
        return [str(values[index]) for index in sorted(values)]
    return [str(value) for value in values]


def classification_breakdown(
    class_names: list[str],
    truths: list[str],
    predictions: list[str],
    confidences: list[float],
) -> dict[str, Any]:
    if not (len(truths) == len(predictions) == len(confidences)):
        raise ValueError("classification metric inputs must have equal lengths")
    indices = {name: index for index, name in enumerate(class_names)}
    matrix = [[0 for _ in class_names] for _ in class_names]
    per_class = {
        name: {
            "support": 0,
            "correct": 0,
            "accuracy": 0.0,
            "mean_top1_confidence": 0.0,
            "min_top1_confidence": 0.0,
            "_confidence_sum": 0.0,
            "_confidence_min": None,
        }
        for name in class_names
    }
    for truth, prediction, confidence in zip(truths, predictions, confidences, strict=True):
        if truth not in indices or prediction not in indices:
            raise ValueError(f"unknown classification label: truth={truth}, prediction={prediction}")
        matrix[indices[truth]][indices[prediction]] += 1
        per_class[truth]["support"] += 1
        per_class[truth]["_confidence_sum"] += confidence
        current_min = per_class[truth]["_confidence_min"]
        per_class[truth]["_confidence_min"] = (
            confidence if current_min is None else min(current_min, confidence)
        )
        if truth == prediction:
            per_class[truth]["correct"] += 1
    for item in per_class.values():
        item["accuracy"] = item["correct"] / item["support"] if item["support"] else 0.0
        item["mean_top1_confidence"] = (
            item.pop("_confidence_sum") / item["support"] if item["support"] else 0.0
        )
        item["min_top1_confidence"] = item.pop("_confidence_min") or 0.0
    for name, index in indices.items():
        true_positive = matrix[index][index]
        false_positive = sum(matrix[row][index] for row in range(len(class_names)) if row != index)
        false_negative = sum(matrix[index][column] for column in range(len(class_names)) if column != index)
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        per_class[name]["precision"] = precision
        per_class[name]["recall"] = recall
        per_class[name]["f1"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    correct = sum(truth == prediction for truth, prediction in zip(truths, predictions, strict=True))
    payload: dict[str, Any] = {
        "sample_count": len(truths),
        "accuracy": correct / len(truths) if truths else 0.0,
        "mean_top1_confidence": sum(confidences) / len(confidences) if confidences else 0.0,
        "min_top1_confidence": min(confidences) if confidences else 0.0,
        "confusion_matrix": {
            "labels": class_names,
            "rows_truth_columns_prediction": matrix,
        },
        "per_class": per_class,
    }
    if class_names == ["fire1", "fire2", "nonfire"]:
        truth_fire = [label in {"fire1", "fire2"} for label in truths]
        prediction_fire = [label in {"fire1", "fire2"} for label in predictions]
        true_positive = sum(t and p for t, p in zip(truth_fire, prediction_fire, strict=True))
        true_negative = sum(not t and not p for t, p in zip(truth_fire, prediction_fire, strict=True))
        false_positive = sum(not t and p for t, p in zip(truth_fire, prediction_fire, strict=True))
        false_negative = sum(t and not p for t, p in zip(truth_fire, prediction_fire, strict=True))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        payload["collapsed_fire_status"] = {
            "true_positive": true_positive,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        }
    return payload


def _classification_predictions(
    model,
    val_root: Path,
    class_names: list[str],
    model_cfg: dict[str, Any],
) -> dict[str, Any]:
    paths: list[Path] = []
    truths: list[str] = []
    for class_name in class_names:
        class_images = collect_images(val_root / class_name)
        paths.extend(class_images)
        truths.extend([class_name] * len(class_images))
    results = model.predict(
        source=[str(path) for path in paths],
        imgsz=int(model_cfg.get("imgsz", 640)),
        device=str(model_cfg.get("device", "cuda")),
        half=str(model_cfg.get("precision", "fp32")).lower() == "fp16",
        verbose=False,
    )
    predictions: list[str] = []
    confidences: list[float] = []
    for result in results:
        if result.probs is None:
            raise RuntimeError("classification validation returned no probabilities")
        predictions.append(class_names[int(result.probs.top1)])
        confidences.append(float(result.probs.top1conf))
    payload = classification_breakdown(class_names, truths, predictions, confidences)
    payload["misclassified"] = [
        {"path": str(path), "truth": truth, "prediction": prediction, "confidence": confidence}
        for path, truth, prediction, confidence in zip(paths, truths, predictions, confidences, strict=True)
        if truth != prediction
    ]
    return payload


def run_model_val(args: argparse.Namespace) -> int:
    config = load_all_configs(args.config)
    classification_tasks = {
        "overview_fire",
        "overview_fire_binary",
        "overview_damage",
        "facility_condition",
    }
    if args.task in classification_tasks:
        if not args.data.is_dir():
            raise FileNotFoundError(f"classification dataset root not found: {args.data}")
        split_root = args.data / args.split
        if not split_root.is_dir():
            raise FileNotFoundError(
                f"classification {args.split} directory not found: {split_root}"
            )
        actual = sorted(path.name for path in split_root.iterdir() if path.is_dir())
    else:
        if not args.data.is_file():
            raise FileNotFoundError(f"YOLO data.yaml not found: {args.data}")
        dataset = load_yaml(args.data)
        actual_names = dataset.get("names", {})
        if isinstance(actual_names, dict):
            actual = [str(actual_names[index]) for index in sorted(actual_names)]
        else:
            actual = [str(value) for value in actual_names]
    expected = _expected_names(config, args.task)
    if actual != expected:
        raise ValueError(f"dataset class order mismatch: expected={expected}, actual={actual}")
    model_cfg = config.get("model_paths", {}).get("models", {}).get(args.task, {})
    model_path = Path(model_cfg.get("path", ""))
    if not model_path.is_file():
        raise FileNotFoundError(f"model weight not found: {model_path}")
    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(f"ultralytics is required: {exc}") from exc
    out_dir = args.out or _default_out("model_val", args.task)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_path))
    expected_mapping = {
        int(key): str(value)
        for key, value in config.get("class_map", {}).get(args.task, {}).get("classes", {}).items()
    }
    validate_model_class_names(model, expected_mapping, args.task)
    val_kwargs: dict[str, Any] = {
        "data": str(args.data),
        "imgsz": int(model_cfg.get("imgsz", 640)),
        "device": str(model_cfg.get("device", "cuda")),
        "quantize": 16 if str(model_cfg.get("precision", "fp32")).lower() == "fp16" else None,
        "split": args.split,
        "project": str(out_dir.resolve()),
        "name": f"ultralytics_{args.split}",
        "exist_ok": True,
        "plots": True,
    }
    if args.task == "facility_building":
        from bda_pipeline.diagnostics.runtime_detection_validator import (
            facility_building_validator_type,
        )

        val_kwargs.update(
            validator=facility_building_validator_type(),
            batch=1,
            rect=True,
        )
    result = model.val(**val_kwargs)
    metrics = json_safe(getattr(result, "results_dict", {}))
    classification_metrics = None
    if args.task in classification_tasks:
        classification_metrics = _classification_predictions(
            model,
            args.data / "val",
            expected,
            model_cfg,
        )
    payload = {
        "tool": "field_workbench.model_val",
        "task": args.task,
        "model": str(model_path),
        "data": str(args.data),
        "split": args.split,
        "validation_strategy": (
            "ultralytics_classification_dataset_validation"
            if args.task in classification_tasks
            else (
                "runtime_predict_minimum_rectangle_single_image"
                if args.task == "facility_building"
                else "ultralytics_full_frame_dataset_validation_no_sahi"
            )
        ),
        "mission_inference_strategy": inference_strategy(config, args.task),
        "metrics": metrics,
        "classification_breakdown": classification_metrics,
        "save_dir": str(
            getattr(result, "save_dir", out_dir / f"ultralytics_{args.split}")
        ),
        "note": (
            "facility_building validation mirrors mission predict with batch=1 and minimum "
            "stride-aligned padding; other detection metrics measure the base YOLO model."
            if args.task == "facility_building"
            else "SAHI/full-frame mission behavior is visually checked with model-check; model-val measures the base YOLO model."
        ),
    }
    report_path = atomic_write_json(out_dir / "result.json", payload)
    print(f"report: {report_path}")
    return 0
