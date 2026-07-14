"""Prepare and finalize the overview damage classification dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from bda_pipeline.app.prepare_overview_fire_crops import OverviewFireCropDatasetPreparer
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.vision.preprocess import load_image

CLASSES = ("damage", "normal")


def register(subparsers) -> None:
    prepare = subparsers.add_parser(
        "overview-damage-prepare",
        help="copy overview fire crops into a damage X-AnyLabeling workspace",
    )
    prepare.add_argument("--source-workspace", type=Path, default=Path("data/labeling/overview_fire_20260714"))
    prepare.add_argument("--workspace", type=Path, default=Path("data/labeling/overview_damage_20260714"))
    prepare.add_argument("--overwrite", action="store_true")
    prepare.set_defaults(handler=run_prepare)

    finalize = subparsers.add_parser(
        "overview-damage-finalize",
        help="validate damage/normal flags and create a grouped train/val dataset",
    )
    finalize.add_argument("--workspace", type=Path, default=Path("data/labeling/overview_damage_20260714"))
    finalize.add_argument("--out", type=Path, default=Path("data/datasets/overview_damage"))
    finalize.add_argument("--val-fraction", type=float, default=0.20)
    finalize.add_argument("--seed", type=int, default=42)
    finalize.add_argument("--overwrite", action="store_true")
    finalize.set_defaults(handler=run_finalize)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_records(source_workspace: Path) -> list[dict[str, Any]]:
    candidates = [
        source_workspace / "workspace_manifest.json",
        Path("data/datasets/overview_fire/crop_manifest.json"),
    ]
    for path in candidates:
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            records = payload.get("records") if isinstance(payload, dict) else None
            if isinstance(records, list) and records:
                return [dict(record) for record in records]
    raise FileNotFoundError("no overview fire crop manifest with records was found")


def _write_helpers(workspace: Path) -> None:
    (workspace / "classes.txt").write_text("damage\nnormal\n", encoding="ascii")
    (workspace / "label_with_xanylabeling.bat").write_text(
        "@echo off\r\n"
        "call C:\\Users\\Admin\\miniconda3\\Scripts\\activate.bat x-anylabeling-cu12\r\n"
        "xanylabeling --flags damage,normal xanylabeling\r\n",
        encoding="ascii",
    )
    (workspace / "README_labeling.txt").write_text(
        "Select exactly one image flag: damage or normal.\n"
        "Do not draw shapes. Save each image before moving to the next.\n",
        encoding="ascii",
    )


def prepare_workspace(source_workspace: Path, workspace: Path, *, overwrite: bool = False) -> Path:
    source_workspace = source_workspace.resolve()
    workspace = workspace.resolve()
    records = _source_records(source_workspace)
    source_dir = source_workspace / "xanylabeling"
    target_dir = workspace / "xanylabeling"
    target_dir.mkdir(parents=True, exist_ok=True)
    expected = {Path(str(record["crop"])).name for record in records}
    actual = {path.name for path in target_dir.glob("*.png")}
    if actual - expected:
        raise ValueError(f"damage workspace has unexpected images: {sorted(actual-expected)[:8]}")

    output_records: list[dict[str, Any]] = []
    for record in records:
        name = Path(str(record["crop"])).name
        source = source_dir / name
        destination = target_dir / name
        if not source.is_file():
            raise FileNotFoundError(f"source fire crop not found: {source}")
        if not destination.exists() or overwrite:
            shutil.copy2(source, destination)
        digest = _sha256(destination)
        if digest != _sha256(source):
            raise ValueError(f"copied crop hash mismatch: {destination}")
        output_records.append({
            **{key: value for key, value in record.items() if key not in {"label", "split", "output"}},
            "crop": f"xanylabeling/{name}",
            "sha256": digest,
        })
    _write_helpers(workspace)
    payload = {
        "tool": "field_workbench.overview_damage_dataset.prepare",
        "source_workspace": str(source_workspace),
        "classes": list(CLASSES),
        "image_count": len({str(record["group_id"]) for record in output_records}),
        "crop_count": len(output_records),
        "records": output_records,
    }
    return atomic_write_json(workspace / "workspace_manifest.json", payload)


def read_xany_label(annotation_path: Path, image_path: Path) -> str:
    try:
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid X-AnyLabeling JSON: {annotation_path}: {exc}") from exc
    if str(annotation.get("imagePath", "")) != image_path.name:
        raise ValueError(f"imagePath mismatch in {annotation_path}: {annotation.get('imagePath')!r}")
    height, width = load_image(image_path).shape[:2]
    if int(annotation.get("imageWidth", -1)) != width or int(annotation.get("imageHeight", -1)) != height:
        raise ValueError(f"image dimensions mismatch in {annotation_path}")
    flags = annotation.get("flags")
    if not isinstance(flags, dict):
        raise ValueError(f"X-AnyLabeling annotation has no flags object: {annotation_path}")
    unknown = sorted(str(name) for name, value in flags.items() if value is True and name not in CLASSES)
    if unknown:
        raise ValueError(f"unexpected selected flags in {annotation_path}: {unknown}")
    selected = [label for label in CLASSES if flags.get(label) is True]
    if len(selected) != 1:
        raise ValueError(f"select exactly one of {list(CLASSES)} in {annotation_path}; selected={selected}")
    return selected[0]


def finalize_workspace(
    workspace: Path,
    output: Path,
    *,
    val_fraction: float = 0.20,
    seed: int = 42,
    overwrite: bool = False,
) -> Path:
    workspace = workspace.resolve()
    manifest_path = workspace / "workspace_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"workspace manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("records", [])
    if not records:
        raise ValueError("workspace manifest has no crop records")
    crop_dir = workspace / "xanylabeling"
    actual_images = {path.name for path in crop_dir.glob("*.png")}
    expected_images = {Path(str(record["crop"])).name for record in records}
    if actual_images != expected_images:
        raise ValueError(
            f"workspace PNG mismatch: missing={sorted(expected_images-actual_images)[:8]} "
            f"unexpected={sorted(actual_images-expected_images)[:8]}"
        )

    labeled: list[tuple[dict[str, Any], Path, str]] = []
    missing: list[str] = []
    for record in records:
        image_path = workspace / str(record["crop"])
        if _sha256(image_path) != str(record["sha256"]):
            raise ValueError(f"workspace crop hash mismatch: {image_path}")
        annotation_path = image_path.with_suffix(".json")
        if not annotation_path.is_file():
            missing.append(annotation_path.name)
        else:
            labeled.append((record, image_path, read_xany_label(annotation_path, image_path)))
    if missing:
        raise ValueError(f"X-AnyLabeling annotations are incomplete: missing={len(missing)} sample={missing[:8]}")

    group_splits = OverviewFireCropDatasetPreparer._assign_splits(
        [{"group_id": str(record["group_id"])} for record in records],
        val_fraction=val_fraction,
        seed=seed,
        labeled=True,
    )
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(f"output directory is not empty; use --overwrite: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    class_counts = {split: {label: 0 for label in CLASSES} for split in ("train", "val")}
    hashes = {"train": set(), "val": set()}
    output_records: list[dict[str, Any]] = []
    for record, image_path, label in labeled:
        split = str(group_splits[str(record["group_id"])])
        destination = output / split / label / image_path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, destination)
        digest = _sha256(destination)
        other = "val" if split == "train" else "train"
        if digest in hashes[other]:
            raise ValueError(f"identical crop leaked across train/val: {image_path}")
        hashes[split].add(digest)
        class_counts[split][label] += 1
        output_records.append({
            **record,
            "label": label,
            "split": split,
            "output": destination.relative_to(output).as_posix(),
            "sha256": digest,
        })
    for split in ("train", "val"):
        empty = [label for label, count in class_counts[split].items() if count == 0]
        if empty:
            raise ValueError(f"overview damage dataset has empty classes in {split}: {empty}")
    payload = {
        "tool": "field_workbench.overview_damage_dataset.finalize",
        "source_workspace": str(workspace),
        "classes": list(CLASSES),
        "val_fraction": val_fraction,
        "seed": seed,
        "group_splits": group_splits,
        "class_counts": class_counts,
        "crop_count": len(output_records),
        "records": output_records,
    }
    return atomic_write_json(output / "crop_manifest.json", payload)


def run_prepare(args: argparse.Namespace) -> int:
    path = prepare_workspace(args.source_workspace, args.workspace, overwrite=bool(args.overwrite))
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(f"images={payload['image_count']} crops={payload['crop_count']}")
    print(f"manifest: {path}")
    return 0


def run_finalize(args: argparse.Namespace) -> int:
    path = finalize_workspace(
        args.workspace,
        args.out,
        val_fraction=float(args.val_fraction),
        seed=int(args.seed),
        overwrite=bool(args.overwrite),
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(f"dataset: {args.out.resolve()}")
    print(f"class counts: {payload['class_counts']}")
    print(f"manifest: {path}")
    return 0
