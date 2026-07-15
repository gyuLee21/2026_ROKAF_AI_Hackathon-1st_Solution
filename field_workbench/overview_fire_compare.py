"""Build balanced overview-fire datasets and compare binary and subtype models.

Input: an X-AnyLabeling overview-fire workspace with source-group metadata.
Output: paired classification datasets, candidate weights, and detailed reports.
Purpose: run a reproducible fire/nonfire versus fire1/fire2/nonfire experiment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.time_utils import timestamp_for_path
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.training.yolo_trainer import YoloTrainingPipeline
from bda_pipeline.vision.preprocess import load_image, save_image
from field_workbench.model_tools import classification_breakdown
from field_workbench.overview_fire_dataset import read_xany_label


THREE_CLASSES = ("fire1", "fire2", "nonfire")
BINARY_CLASSES = ("fire", "nonfire")
TOTAL_TARGET = {"nonfire": 210, "fire1": 60, "fire2": 30}
SPLIT_TARGETS = {
    "train": {"nonfire": 189, "fire1": 54, "fire2": 27},
    "val": {"nonfire": 21, "fire1": 6, "fire2": 3},
}
VAL_GROUP_SUFFIXES = (
    "DJI_20260714110700_0005_D",
    "DJI_20260714110813_0007_D",
    "DJI_20260714182239_0078_D",
    "drone_20260715105855",
)
HARD_NEGATIVE_ALLOCATION = (
    ("_0093_D", "FA-01", 5),
    ("_0097_D", "FA-01", 5),
    ("_0035_D", "FA-04", 2),
    ("_0040_D", "FA-04", 2),
    ("_0079_D", "FA-04", 2),
    ("_0080_D", "FA-04", 2),
    ("_0085_D", "FA-04", 2),
    ("_0086_D", "FA-04", 2),
)
TRANSFORMS = (
    ("rot90", 90, None),
    ("rot180", 180, None),
    ("flip_lr_rot90", 90, "lr"),
    ("flip_lr_rot180", 180, "lr"),
    ("flip_ud_rot90", 90, "ud"),
    ("flip_ud_rot180", 180, "ud"),
    ("rot270", 270, None),
    ("flip_lr", 0, "lr"),
    ("flip_ud", 0, "ud"),
    ("flip_lr_rot270", 270, "lr"),
)
HARD_NEGATIVE_SUFFIXES = {item[0] for item in HARD_NEGATIVE_ALLOCATION}


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "overview-fire-compare",
        help="augment, split, train, and compare binary and three-class fire models",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("data/labeling/overview_fire_20260714"),
    )
    parser.add_argument(
        "--dataset-out",
        type=Path,
        default=Path("data/datasets/overview_fire_comparison"),
    )
    parser.add_argument("--training-config", default="configs/training.yaml")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--device", default="0")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.set_defaults(handler=run)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _empty_output(path: Path, overwrite: bool) -> None:
    path = path.resolve()
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"output directory is not empty; use --overwrite: {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _load_records(workspace: Path) -> list[dict[str, Any]]:
    manifest_path = workspace / "workspace_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("records", [])
    if not records:
        raise ValueError(f"workspace manifest has no records: {manifest_path}")
    loaded: list[dict[str, Any]] = []
    for raw in records:
        image = workspace / str(raw["crop"])
        annotation = image.with_suffix(".json")
        if not image.is_file() or not annotation.is_file():
            raise FileNotFoundError(f"workspace crop/annotation pair is incomplete: {image}")
        digest = _sha256(image)
        if digest != str(raw["sha256"]):
            raise ValueError(f"workspace crop hash mismatch: {image}")
        label = read_xany_label(annotation)
        loaded.append({**raw, "image": image, "label": label, "source_sha256": digest})
    counts = Counter(str(record["label"]) for record in loaded)
    expected = {"nonfire": 181, "fire1": 23, "fire2": 8}
    if dict(counts) != expected:
        raise ValueError(f"unexpected source class counts: expected={expected}, actual={dict(counts)}")
    return loaded


def _split_for_group(group_id: str) -> str:
    return "val" if any(group_id.endswith(suffix) for suffix in VAL_GROUP_SUFFIXES) else "train"


def _find_record(
    records: list[dict[str, Any]],
    *,
    group_suffix: str,
    zone: str,
    label: str,
) -> dict[str, Any]:
    found = [
        record
        for record in records
        if str(record["group_id"]).endswith(group_suffix)
        and str(record["zone"]) == zone
        and str(record["label"]) == label
    ]
    if len(found) != 1:
        raise ValueError(
            f"expected one source for suffix={group_suffix} zone={zone} label={label}; "
            f"found={len(found)}"
        )
    return found[0]


def _balanced_sources(records: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if not records:
        raise ValueError("cannot augment from an empty source list")
    ordered = sorted(records, key=lambda item: (str(item["zone"]), str(item["group_id"])))
    chosen: list[dict[str, Any]] = []
    offset = 0
    while len(chosen) < count:
        cycle = ordered[offset:] + ordered[:offset]
        chosen.extend(cycle[: count - len(chosen)])
        offset = (offset + 1) % len(ordered)
    return chosen


def _augmentation_sources(
    records: list[dict[str, Any]],
    split: str,
    label: str,
    count: int,
) -> list[dict[str, Any]]:
    candidates = [
        record
        for record in records
        if _split_for_group(str(record["group_id"])) == split and record["label"] == label
    ]
    if split == "train" and label == "nonfire":
        chosen: list[dict[str, Any]] = []
        for suffix, zone, copies in HARD_NEGATIVE_ALLOCATION:
            chosen.extend(
                [_find_record(candidates, group_suffix=suffix, zone=zone, label=label)] * copies
            )
        remaining = count - len(chosen)
        if remaining < 0:
            raise ValueError("hard-negative allocation exceeds the normal augmentation target")
        excluded = {(str(item["group_id"]), str(item["zone"])) for item in chosen}
        general = [
            item
            for item in candidates
            if (str(item["group_id"]), str(item["zone"])) not in excluded
        ]
        chosen.extend(_balanced_sources(general, remaining))
        return chosen
    return _balanced_sources(candidates, count)


def _rotate_flip(image: np.ndarray, rotation: int, flip: str | None) -> np.ndarray:
    import cv2

    transformed = image
    if flip == "lr":
        transformed = cv2.flip(transformed, 1)
    elif flip == "ud":
        transformed = cv2.flip(transformed, 0)
    if rotation == 90:
        transformed = cv2.rotate(transformed, cv2.ROTATE_90_CLOCKWISE)
    elif rotation == 180:
        transformed = cv2.rotate(transformed, cv2.ROTATE_180)
    elif rotation == 270:
        transformed = cv2.rotate(transformed, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return transformed


def apply_augmentation(
    image: np.ndarray,
    *,
    index: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    import cv2

    name, rotation, flip = TRANSFORMS[index % len(TRANSFORMS)]
    rng = random.Random(seed + index * 104729)
    transformed = _rotate_flip(image, rotation, flip)
    height, width = transformed.shape[:2]
    scale = rng.uniform(0.85, 1.15)
    translate_x = rng.uniform(-0.10, 0.10)
    translate_y = rng.uniform(-0.10, 0.10)
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), 0.0, scale)
    matrix[0, 2] += translate_x * width
    matrix[1, 2] += translate_y * height
    transformed = cv2.warpAffine(
        transformed,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )
    brightness = rng.uniform(0.60, 1.50)
    contrast = rng.uniform(0.80, 1.20)
    values = transformed.astype(np.float32)
    values = ((values - 127.5) * contrast + 127.5) * brightness
    transformed = np.clip(values, 0, 255).astype(np.uint8)
    occlusion_fraction = rng.uniform(0.10, 0.25)
    aspect = rng.uniform(0.65, 1.55)
    occlusion_width = min(width, max(1, int(round((width * height * occlusion_fraction * aspect) ** 0.5))))
    occlusion_height = min(
        height,
        max(1, int(round(width * height * occlusion_fraction / occlusion_width))),
    )
    left = rng.randint(0, max(0, width - occlusion_width))
    top = rng.randint(0, max(0, height - occlusion_height))
    right = left + occlusion_width
    bottom = top + occlusion_height
    transformed[top:bottom, left:right] = 114
    metadata = {
        "name": name,
        "rotation_degrees": rotation,
        "reflection": flip,
        "scale": scale,
        "translation_fraction_xy": [translate_x, translate_y],
        "brightness": brightness,
        "contrast": contrast,
        "occlusion_fraction": occlusion_fraction,
        "occlusion_xyxy": [left, top, right, bottom],
    }
    return transformed, metadata


def _copy_dataset_image(
    source: Path,
    output: Path,
    *,
    split: str,
    label: str,
    name: str,
) -> tuple[Path, Path]:
    three_path = output / "three_class" / split / label / name
    binary_label = "nonfire" if label == "nonfire" else "fire"
    binary_path = output / "binary" / split / binary_label / name
    three_path.parent.mkdir(parents=True, exist_ok=True)
    binary_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, three_path)
    shutil.copy2(source, binary_path)
    return three_path, binary_path


def prepare_dataset(
    workspace: Path,
    output: Path,
    *,
    seed: int = 42,
    overwrite: bool = False,
) -> Path:
    workspace = workspace.resolve()
    output = output.resolve()
    records = _load_records(workspace)
    _empty_output(output, overwrite)
    base_counts = {
        split: Counter(str(item["label"]) for item in records if _split_for_group(str(item["group_id"])) == split)
        for split in ("train", "val")
    }
    expected_base = {
        "train": Counter({"nonfire": 163, "fire1": 20, "fire2": 6}),
        "val": Counter({"nonfire": 18, "fire1": 3, "fire2": 2}),
    }
    if base_counts != expected_base:
        raise ValueError(f"unexpected grouped base counts: expected={expected_base}, actual={base_counts}")

    output_records: list[dict[str, Any]] = []
    hashes_by_split: dict[str, set[str]] = {"train": set(), "val": set()}
    for record in records:
        split = _split_for_group(str(record["group_id"]))
        name = Path(str(record["crop"])).name
        three_path, binary_path = _copy_dataset_image(
            Path(record["image"]), output, split=split, label=str(record["label"]), name=name
        )
        digest = _sha256(three_path)
        hashes_by_split[split].add(digest)
        output_records.append(
            {
                "name": name,
                "source_crop": str(Path(record["image"]).resolve()),
                "source_sha256": record["source_sha256"],
                "group_id": str(record["group_id"]),
                "augmentation_group_id": str(record["group_id"]),
                "zone": str(record["zone"]),
                "label": str(record["label"]),
                "binary_label": "nonfire" if record["label"] == "nonfire" else "fire",
                "split": split,
                "is_augmented": False,
                "transform": None,
                "three_class_output": three_path.relative_to(output).as_posix(),
                "binary_output": binary_path.relative_to(output).as_posix(),
                "sha256": digest,
            }
        )

    augmentation_index = 0
    for split in ("train", "val"):
        for label in THREE_CLASSES:
            needed = SPLIT_TARGETS[split][label] - base_counts[split][label]
            sources = _augmentation_sources(records, split, label, needed)
            for source in sources:
                source_image = load_image(Path(source["image"]))
                augmented, transform = apply_augmentation(
                    source_image,
                    index=augmentation_index,
                    seed=seed,
                )
                name = (
                    f"aug_{augmentation_index:03d}_{label}_{Path(str(source['crop'])).stem}_"
                    f"{transform['name']}.png"
                )
                stage = output / "_generated" / name
                if not save_image(stage, augmented):
                    raise RuntimeError(f"failed to save augmented image: {stage}")
                three_path, binary_path = _copy_dataset_image(
                    stage, output, split=split, label=label, name=name
                )
                stage.unlink()
                digest = _sha256(three_path)
                other = "val" if split == "train" else "train"
                if digest in hashes_by_split[other]:
                    raise ValueError(f"identical image leaked across train/val: {name}")
                hashes_by_split[split].add(digest)
                output_records.append(
                    {
                        "name": name,
                        "source_crop": str(Path(source["image"]).resolve()),
                        "source_sha256": source["source_sha256"],
                        "group_id": str(source["group_id"]),
                        "augmentation_group_id": str(source["group_id"]),
                        "zone": str(source["zone"]),
                        "label": label,
                        "binary_label": "nonfire" if label == "nonfire" else "fire",
                        "split": split,
                        "is_augmented": True,
                        "transform": transform,
                        "three_class_output": three_path.relative_to(output).as_posix(),
                        "binary_output": binary_path.relative_to(output).as_posix(),
                        "sha256": digest,
                    }
                )
                augmentation_index += 1

    generated_dir = output / "_generated"
    if generated_dir.exists():
        generated_dir.rmdir()
    _validate_dataset_records(output_records)
    rotation_90_180 = sum(
        bool(record["is_augmented"])
        and int(record["transform"]["rotation_degrees"]) in {90, 180}
        for record in output_records
    )
    augmented_count = sum(bool(record["is_augmented"]) for record in output_records)
    payload = {
        "tool": "field_workbench.overview_fire_compare.prepare",
        "source_workspace": str(workspace),
        "seed": seed,
        "classes": list(THREE_CLASSES),
        "binary_classes": list(BINARY_CLASSES),
        "target_ratio_normal_fire1_fire2": [7, 2, 1],
        "class_counts": {
            split: dict(Counter(record["label"] for record in output_records if record["split"] == split))
            for split in ("train", "val")
        },
        "original_count": sum(not record["is_augmented"] for record in output_records),
        "augmented_count": augmented_count,
        "rotation_90_or_180_count": rotation_90_180,
        "rotation_90_or_180_fraction": rotation_90_180 / augmented_count,
        "records": output_records,
    }
    return atomic_write_json(output / "augmentation_manifest.json", payload)


def _validate_dataset_records(records: list[dict[str, Any]]) -> None:
    counts = {
        split: Counter(str(record["label"]) for record in records if record["split"] == split)
        for split in ("train", "val")
    }
    expected = {split: Counter(values) for split, values in SPLIT_TARGETS.items()}
    if counts != expected:
        raise ValueError(f"balanced split mismatch: expected={expected}, actual={counts}")
    groups: dict[str, set[str]] = {}
    for record in records:
        groups.setdefault(str(record["augmentation_group_id"]), set()).add(str(record["split"]))
    leaked = {group: splits for group, splits in groups.items() if len(splits) != 1}
    if leaked:
        raise ValueError(f"augmentation source groups leaked across splits: {leaked}")
    augmented = [record for record in records if record["is_augmented"]]
    if not augmented or sum(record["transform"]["rotation_degrees"] in {90, 180} for record in augmented) / len(augmented) < 0.60:
        raise ValueError("fewer than 60% of augmented samples use a 90/180-degree rotation")


def _fire_metrics(truths: list[bool], predictions: list[bool]) -> dict[str, Any]:
    tp = sum(t and p for t, p in zip(truths, predictions, strict=True))
    tn = sum(not t and not p for t, p in zip(truths, predictions, strict=True))
    fp = sum(not t and p for t, p in zip(truths, predictions, strict=True))
    fn = sum(t and not p for t, p in zip(truths, predictions, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def _predict_records(
    model: Any,
    records: list[dict[str, Any]],
    *,
    mode: str,
    dataset_root: Path,
    device: str,
) -> tuple[list[dict[str, Any]], float]:
    expected = list(BINARY_CLASSES if mode == "binary" else THREE_CLASSES)
    raw_names = model.names
    names = [str(raw_names[index]) for index in sorted(raw_names)] if isinstance(raw_names, dict) else list(raw_names)
    if names != expected:
        raise ValueError(f"{mode} model class order mismatch: expected={expected}, actual={names}")
    key = "binary_output" if mode == "binary" else "three_class_output"
    paths = [dataset_root / str(record[key]) for record in records]
    started = time.perf_counter()
    results = model.predict(
        source=[str(path) for path in paths],
        imgsz=512,
        device=device,
        half=str(device).lower() not in {"cpu", "mps"},
        verbose=False,
    )
    elapsed = time.perf_counter() - started
    predictions: list[dict[str, Any]] = []
    for record, path, result in zip(records, paths, results, strict=True):
        if result.probs is None:
            raise RuntimeError(f"classification result has no probabilities: {path}")
        values = [float(value) for value in result.probs.data.detach().float().cpu().tolist()]
        probabilities = dict(zip(names, values, strict=True))
        prediction = names[int(result.probs.top1)]
        truth = str(record["binary_label"] if mode == "binary" else record["label"])
        fire_probability = probabilities.get("fire", 0.0) + probabilities.get("fire1", 0.0) + probabilities.get("fire2", 0.0)
        predictions.append(
            {
                "name": record["name"],
                "path": str(path),
                "group_id": record["group_id"],
                "zone": record["zone"],
                "is_augmented": record["is_augmented"],
                "truth": truth,
                "prediction": prediction,
                "confidence": float(result.probs.top1conf),
                "probabilities": probabilities,
                "truth_fire": truth != "nonfire",
                "prediction_fire": prediction != "nonfire",
                "fire_probability": fire_probability,
            }
        )
    return predictions, elapsed


def _metrics_for_predictions(predictions: list[dict[str, Any]], class_names: list[str]) -> dict[str, Any]:
    truths = [str(item["truth"]) for item in predictions]
    predicted = [str(item["prediction"]) for item in predictions]
    confidences = [float(item["confidence"]) for item in predictions]
    payload = classification_breakdown(class_names, truths, predicted, confidences)
    payload["fire_status"] = _fire_metrics(
        [bool(item["truth_fire"]) for item in predictions],
        [bool(item["prediction_fire"]) for item in predictions],
    )
    payload["uncertain_at_0_60"] = [
        item["name"] for item in predictions if float(item["confidence"]) < 0.60
    ]
    payload["threshold_sweep"] = []
    truths_fire = [bool(item["truth_fire"]) for item in predictions]
    for step in range(1, 20):
        threshold = step * 0.05
        metrics = _fire_metrics(
            truths_fire,
            [float(item["fire_probability"]) >= threshold for item in predictions],
        )
        payload["threshold_sweep"].append({"threshold": threshold, **metrics})
    return payload


def _save_confusion_image(path: Path, metrics: dict[str, Any]) -> None:
    import cv2

    confusion = metrics["confusion_matrix"]
    labels = confusion["labels"]
    matrix = confusion["rows_truth_columns_prediction"]
    cell = 150
    margin = 170
    canvas = np.full((margin + cell * len(labels), margin + cell * len(labels), 3), 245, np.uint8)
    for index, label in enumerate(labels):
        cv2.putText(canvas, label, (margin + index * cell + 10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
        cv2.putText(canvas, label, (10, margin + index * cell + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
    for row, values in enumerate(matrix):
        for column, value in enumerate(values):
            left = margin + column * cell
            top = margin + row * cell
            color = (220, 245, 220) if row == column else (230, 230, 250)
            cv2.rectangle(canvas, (left, top), (left + cell, top + cell), color, -1)
            cv2.rectangle(canvas, (left, top), (left + cell, top + cell), (100, 100, 100), 1)
            cv2.putText(canvas, str(value), (left + 55, top + 90), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    save_image(path, canvas)


def _save_misclassified(output: Path, predictions: list[dict[str, Any]]) -> list[str]:
    import cv2

    saved: list[str] = []
    for item in predictions:
        if item["truth"] == item["prediction"] and item["truth_fire"] == item["prediction_fire"]:
            continue
        image = load_image(Path(item["path"]))
        text = f"truth={item['truth']} pred={item['prediction']} conf={item['confidence']:.3f}"
        cv2.rectangle(image, (0, 0), (image.shape[1], 55), (0, 0, 0), -1)
        cv2.putText(image, text, (12, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        destination = output / f"{Path(str(item['name'])).stem}.jpg"
        if save_image(destination, image):
            saved.append(str(destination.resolve()))
    return saved


def _history_summary(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "results.csv"
    if not path.is_file():
        return {"results_csv": str(path), "best_epoch": None}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    fitness_keys = ("fitness", "metrics/accuracy_top1")
    key = next((name for name in fitness_keys if rows and name in rows[0]), None)
    best_index = max(range(len(rows)), key=lambda index: float(rows[index].get(key, 0.0))) if rows and key else None
    return {
        "results_csv": str(path.resolve()),
        "completed_epochs": len(rows),
        "selection_column": key,
        "best_epoch": best_index + 1 if best_index is not None else None,
        "best_value": float(rows[best_index][key]) if best_index is not None and key else None,
    }


def checkpoint_rank(
    *,
    top1_accuracy: float,
    fire_recall: float,
    fire_f1: float,
    val_loss: float,
) -> tuple[float, float, float, float]:
    return (top1_accuracy, fire_recall, fire_f1, -val_loss)


def _epoch_rows(run_dir: Path) -> list[dict[str, str]]:
    path = run_dir / "results.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _select_custom_checkpoint(
    run_dir: Path,
    destination: Path,
    records: list[dict[str, Any]],
    *,
    mode: str,
    dataset_root: Path,
    device: str,
) -> dict[str, Any]:
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import strip_optimizer

    rows = _epoch_rows(run_dir)
    checkpoints: list[tuple[int, Path]] = []
    for path in sorted((run_dir / "weights").glob("epoch*.pt")):
        raw_epoch = path.stem.removeprefix("epoch")
        if raw_epoch.isdigit():
            checkpoints.append((int(raw_epoch) + 1, path))
    if not checkpoints:
        raise FileNotFoundError(
            f"custom checkpoint selection requires save_period=1 epoch weights: {run_dir}"
        )
    class_names = list(BINARY_CLASSES if mode == "binary" else THREE_CLASSES)
    evaluations: list[dict[str, Any]] = []
    for epoch, checkpoint in checkpoints:
        if epoch > len(rows):
            continue
        predictions, inference_sec = _predict_records(
            YOLO(checkpoint),
            records,
            mode=mode,
            dataset_root=dataset_root,
            device=device,
        )
        metrics = _metrics_for_predictions(predictions, class_names)
        val_loss = float(rows[epoch - 1]["val/loss"])
        fire = metrics["fire_status"]
        rank = checkpoint_rank(
            top1_accuracy=float(metrics["accuracy"]),
            fire_recall=float(fire["recall"]),
            fire_f1=float(fire["f1"]),
            val_loss=val_loss,
        )
        evaluations.append(
            {
                "epoch": epoch,
                "checkpoint": str(checkpoint.resolve()),
                "top1_accuracy": metrics["accuracy"],
                "fire_recall": fire["recall"],
                "fire_f1": fire["f1"],
                "val_loss": val_loss,
                "rank": list(rank),
                "inference_sec": inference_sec,
            }
        )
    selected = max(evaluations, key=lambda item: tuple(item["rank"]))
    destination.parent.mkdir(parents=True, exist_ok=True)
    strip_optimizer(Path(selected["checkpoint"]), destination)
    return {
        "policy": ["top1_accuracy", "fire_recall", "fire_f1", "lowest_val_loss"],
        "selected": selected,
        "evaluated_epoch_count": len(evaluations),
        "epochs": evaluations,
    }


def _write_prediction_csv(path: Path, candidates: dict[str, dict[str, Any]]) -> None:
    rows: list[dict[str, Any]] = []
    for mode, result in candidates.items():
        for item in result["predictions"]:
            rows.append(
                {
                    "model": mode,
                    "name": item["name"],
                    "group_id": item["group_id"],
                    "zone": item["zone"],
                    "is_augmented": item["is_augmented"],
                    "truth": item["truth"],
                    "prediction": item["prediction"],
                    "confidence": item["confidence"],
                    "fire_probability": item["fire_probability"],
                    "probabilities": json.dumps(item["probabilities"], sort_keys=True),
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Overview Fire Model Comparison",
        "",
        "No candidate was deployed automatically.",
        "",
        "| model | accuracy | fire precision | fire recall | fire F1 | specificity | latency/image (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, candidate in report["candidates"].items():
        metrics = candidate["metrics_all"]
        fire = metrics["fire_status"]
        lines.append(
            f"| {mode} | {metrics['accuracy']:.4f} | {fire['precision']:.4f} | "
            f"{fire['recall']:.4f} | {fire['f1']:.4f} | {fire['specificity']:.4f} | "
            f"{candidate['inference_sec_per_image']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Original-only Validation",
            "",
            "| model | samples | accuracy | fire precision | fire recall | fire F1 | specificity |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mode, candidate in report["candidates"].items():
        metrics = candidate["metrics_original_only"]
        fire = metrics["fire_status"]
        lines.append(
            f"| {mode} | {metrics['sample_count']} | {metrics['accuracy']:.4f} | "
            f"{fire['precision']:.4f} | {fire['recall']:.4f} | {fire['f1']:.4f} | "
            f"{fire['specificity']:.4f} |"
        )
    for mode, candidate in report["candidates"].items():
        lines.extend(["", f"## {mode} Details", "", "### Per-class Metrics", ""])
        selection = candidate.get("checkpoint_selection", {}).get("selected", {})
        if selection:
            lines.extend(
                [
                    f"- selected epoch: `{selection['epoch']}`",
                    "- checkpoint policy: `top1 -> fire recall -> fire F1 -> lowest val loss`",
                    f"- selected val loss: `{selection['val_loss']:.6f}`",
                    "",
                ]
            )
        lines.extend(
            [
                "| class | support | precision | recall | F1 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for label, item in candidate["metrics_all"]["per_class"].items():
            lines.append(
                f"| {label} | {item['support']} | {item['precision']:.4f} | "
                f"{item['recall']:.4f} | {item['f1']:.4f} |"
            )
        latest = candidate.get("latest_fa01_fire2")
        lines.extend(["", "### Latest FA-01 fire2", ""])
        if latest:
            lines.append(
                f"- prediction: `{latest['prediction']}` confidence={latest['confidence']:.4f} "
                f"fire_probability={latest['fire_probability']:.4f}"
            )
            lines.append(f"- probabilities: `{json.dumps(latest['probabilities'], sort_keys=True)}`")
        lines.extend(
            [
                "",
                f"- false positives: `{len(candidate.get('false_positives', []))}`",
                f"- false negatives: `{len(candidate.get('false_negatives', []))}`",
                f"- uncertain at 0.60: `{len(candidate['metrics_all']['uncertain_at_0_60'])}`",
                f"- hard-negative fire false positives: "
                f"`{candidate.get('hard_negative_summary', {}).get('fire_false_positive_count', 0)}`",
                "",
                "### Threshold Sweep",
                "",
                "| threshold | precision | recall | F1 | specificity |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for item in candidate["metrics_all"]["threshold_sweep"]:
            lines.append(
                f"| {item['threshold']:.2f} | {item['precision']:.4f} | {item['recall']:.4f} | "
                f"{item['f1']:.4f} | {item['specificity']:.4f} |"
            )
    lines.extend(["", "## Candidate Artifacts", ""])
    for mode, candidate in report["candidates"].items():
        lines.append(f"- {mode}: `{candidate['best_model']}`")
        lines.append(f"- {mode} confusion matrix: `{candidate['confusion_matrix_image']}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_and_compare(
    dataset_root: Path,
    training_config: Path,
    output: Path,
    *,
    epochs: int,
    device: str,
) -> Path:
    from ultralytics import YOLO

    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((dataset_root / "augmentation_manifest.json").read_text(encoding="utf-8"))
    val_records = [record for record in manifest["records"] if record["split"] == "val"]
    train_records = [record for record in manifest["records"] if record["split"] == "train"]
    hard_negative_records = [
        record
        for record in train_records
        if record["label"] == "nonfire"
        and any(str(record["group_id"]).endswith(suffix) for suffix in HARD_NEGATIVE_SUFFIXES)
    ]
    pipeline = YoloTrainingPipeline(training_config)
    candidates: dict[str, dict[str, Any]] = {}
    for mode, task, data_dir in (
        ("binary", "overview_fire_binary", dataset_root / "binary"),
        ("three_class", "overview_fire", dataset_root / "three_class"),
    ):
        candidate_dir = output / mode
        candidate_dir.mkdir(parents=True, exist_ok=True)
        model_path = candidate_dir / "best.pt"
        job = pipeline.build_job(
            task,
            data_path=data_dir,
            output_model=model_path,
            epochs=epochs,
            device=device,
            # Ultralytics early stopping only watches top1. Run every epoch so
            # the custom fire-aware tie-breaker can evaluate the full schedule.
            patience=0,
        )
        job = replace(
            job,
            project_dir=output / "training_runs",
            run_name=f"overview_fire_{mode}_{timestamp_for_path()}",
            exist_ok=False,
            augmentations={**job.augmentations, "save_period": 1},
        )
        training_started = time.perf_counter()
        result = pipeline.train(job, require_dataset=True)
        training_sec = time.perf_counter() - training_started
        checkpoint_selection = _select_custom_checkpoint(
            result.run_dir,
            model_path,
            val_records,
            mode=mode,
            dataset_root=dataset_root,
            device=device,
        )
        model = YOLO(model_path)
        predictions, inference_sec = _predict_records(
            model,
            val_records,
            mode=mode,
            dataset_root=dataset_root,
            device=device,
        )
        original_predictions = [item for item in predictions if not item["is_augmented"]]
        hard_predictions, hard_sec = _predict_records(
            model,
            hard_negative_records,
            mode=mode,
            dataset_root=dataset_root,
            device=device,
        )
        class_names = list(BINARY_CLASSES if mode == "binary" else THREE_CLASSES)
        metrics_all = _metrics_for_predictions(predictions, class_names)
        metrics_original = _metrics_for_predictions(original_predictions, class_names)
        confusion_path = candidate_dir / "confusion_matrix.png"
        _save_confusion_image(confusion_path, metrics_all)
        misclassified = _save_misclassified(candidate_dir / "misclassified", predictions)
        latest = [
            item
            for item in predictions
            if str(item["group_id"]).endswith("drone_20260715105855") and item["zone"] == "FA-01"
        ]
        false_positives = [
            item for item in predictions if not item["truth_fire"] and item["prediction_fire"]
        ]
        false_negatives = [
            item for item in predictions if item["truth_fire"] and not item["prediction_fire"]
        ]
        hard_false_positives = [item for item in hard_predictions if item["prediction_fire"]]
        max_hard = max(hard_predictions, key=lambda item: float(item["fire_probability"]))
        candidates[mode] = {
            "task": task,
            "best_model": str(model_path.resolve()),
            "training_run": str(result.run_dir.resolve() if result.run_dir else ""),
            "training_sec": training_sec,
            "training_history": _history_summary(result.run_dir) if result.run_dir else {},
            "checkpoint_selection": checkpoint_selection,
            "inference_sec": inference_sec,
            "inference_sec_per_image": inference_sec / len(predictions),
            "hard_negative_inference_sec": hard_sec,
            "metrics_all": metrics_all,
            "metrics_original_only": metrics_original,
            "predictions": predictions,
            "hard_negative_diagnostics": hard_predictions,
            "hard_negative_summary": {
                "sample_count": len(hard_predictions),
                "fire_false_positive_count": len(hard_false_positives),
                "max_fire_probability": max_hard["fire_probability"],
                "max_fire_probability_sample": max_hard["name"],
            },
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "latest_fa01_fire2": latest[0] if latest else None,
            "confusion_matrix_image": str(confusion_path.resolve()),
            "misclassified_images": misclassified,
        }
    report = {
        "tool": "field_workbench.overview_fire_compare",
        "dataset_manifest": str((dataset_root / "augmentation_manifest.json").resolve()),
        "deployed_model_unchanged": str(Path("models/overview_fire/best.pt").resolve()),
        "checkpoint_selection_policy": [
            "top1_accuracy",
            "fire_recall",
            "fire_f1",
            "lowest_val_loss",
        ],
        "candidate_deployment_policy": "manual",
        "candidates": candidates,
    }
    report_path = atomic_write_json(output / "comparison.json", report)
    _write_prediction_csv(output / "predictions.csv", candidates)
    _write_markdown(output / "comparison.md", report)
    return report_path


def run(args: argparse.Namespace) -> int:
    dataset_manifest = prepare_dataset(
        args.workspace,
        args.dataset_out,
        seed=int(args.seed),
        overwrite=bool(args.overwrite),
    )
    print(f"dataset manifest: {dataset_manifest}")
    if args.prepare_only:
        return 0
    output = args.out or Path("runs/field_workbench") / timestamp_for_path() / "overview_fire_compare"
    report = train_and_compare(
        args.dataset_out.resolve(),
        Path(args.training_config),
        output.resolve(),
        epochs=int(args.epochs),
        device=str(args.device),
    )
    print(f"comparison: {report}")
    print(f"summary: {report.with_name('comparison.md')}")
    return 0
