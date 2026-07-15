"""Import accepted combined-overview predictions into labeling workspaces."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.vision.preprocess import load_image


PREFIX_PATTERN = re.compile(r"^(\d{3})_")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _next_prefix(workspace: Path) -> int:
    values = []
    for path in (workspace / "xanylabeling").glob("*.png"):
        match = PREFIX_PATTERN.match(path.name)
        if match:
            values.append(int(match.group(1)))
    return max(values, default=0) + 1


def _annotation(image_path: Path, classes: tuple[str, ...], label: str) -> dict[str, Any]:
    height, width = load_image(image_path).shape[:2]
    return {
        "version": "4.0.0-beta.13",
        "flags": {name: name == label for name in classes},
        "checked": False,
        "shapes": [],
        "imagePath": image_path.name,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }


def _prediction_for_task(item: dict[str, Any], task: str) -> tuple[str, float, dict[str, float]]:
    if task == "fire":
        label = str(item["classification"])
        confidence = float(item["confidence"])
        probabilities = dict(item["probabilities"])
        accepted = bool(item["accepted"])
        allowed = {"fire1", "fire2", "nonfire"}
    else:
        label = str(item["damage_classification"])
        confidence = float(item["damage_confidence"])
        probabilities = dict(item["damage_probabilities"])
        accepted = bool(item["damage_accepted"])
        allowed = {"damage", "normal"}
    if not accepted or label not in allowed:
        raise ValueError(f"cannot import uncertain {task} prediction for {item['zone']}: {label}")
    return label, confidence, probabilities


def _parse_label_overrides(values: list[str], allowed: set[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for value in values:
        zone, separator, label = value.partition("=")
        zone = zone.strip().upper()
        label = label.strip().lower()
        if not separator or not re.fullmatch(r"FA-0[1-6]", zone):
            raise ValueError(f"label override must be FA-01=label, got: {value}")
        if label not in allowed:
            raise ValueError(f"unsupported label override {value}; expected one of {sorted(allowed)}")
        overrides[zone] = label
    return overrides


def _update_workspace(
    workspace: Path,
    report_path: Path,
    report: dict[str, Any],
    sources: dict[str, Path],
    *,
    task: str,
    label_overrides: dict[str, str] | None = None,
) -> None:
    workspace = workspace.resolve()
    manifest_path = workspace / "workspace_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = list(manifest["records"])
    existing_groups = {str(record["group_id"]) for record in records}
    templates = {}
    for record in records:
        templates.setdefault(str(record["zone"]), record)
    classes = ("fire1", "fire2", "nonfire") if task == "fire" else ("damage", "normal")
    prefix = _next_prefix(workspace)
    added_groups = 0
    added_records = 0
    for image in report["images"]:
        source_name = str(image["image_name"])
        group_id = Path(source_name).stem
        if group_id in existing_groups:
            raise ValueError(f"source group already exists in {workspace}: {group_id}")
        source = sources.get(source_name)
        if source is None or not source.is_file():
            raise FileNotFoundError(f"source image not provided: {source_name}")
        raw_destination = workspace / "raw" / source_name
        raw_destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, raw_destination)
        predictions = {str(item["zone"]): item for item in image["predictions"]}
        for zone_index in range(1, 7):
            zone = f"FA-{zone_index:02d}"
            source_crop = report_path.parent / "crops" / f"{group_id}__{zone}.png"
            if not source_crop.is_file():
                raise FileNotFoundError(f"inference crop not found: {source_crop}")
            name = f"{prefix:03d}_{group_id}__{zone}.png"
            destination = workspace / "xanylabeling" / name
            shutil.copy2(source_crop, destination)
            label, confidence, probabilities = _prediction_for_task(predictions[zone], task)
            if label_overrides and zone in label_overrides:
                label = label_overrides[zone]
                confidence = 1.0
                probabilities = {name: float(name == label) for name in classes}
            atomic_write_json(destination.with_suffix(".json"), _annotation(destination, classes, label))
            template = templates[zone]
            records.append({
                "source": f"raw/{source_name}",
                "source_original": str(source.resolve()),
                "group_id": group_id,
                "zone": zone,
                "crop_index": int(template["crop_index"]),
                "crop": f"xanylabeling/{name}",
                "world_bbox_cm": list(template["world_bbox_cm"]),
                "bev_bbox_xyxy": list(template["bev_bbox_xyxy"]),
                "padding_ltrb": list(template["padding_ltrb"]),
                "sha256": _sha256(destination),
                "registration_method": str(image["registration_method"]),
                "label_source": "manual_override" if label_overrides and zone in label_overrides else "model_inference",
                "label_confidence": confidence,
                "label_probabilities": probabilities,
                "inference_report": str(report_path.resolve()),
            })
            added_records += 1
        existing_groups.add(group_id)
        added_groups += 1
        prefix += 1
    manifest["records"] = records
    manifest["image_count"] = len(existing_groups)
    manifest["crop_count"] = len(records)
    if isinstance(manifest.get("registration_method_counts"), dict):
        counts = dict(manifest["registration_method_counts"])
        counts["sift_reference"] = int(counts.get("sift_reference", 0)) + added_groups
        manifest["registration_method_counts"] = counts
    atomic_write_json(manifest_path, manifest)
    print(f"{task}: added_groups={added_groups} added_crops={added_records} total={len(records)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--source", required=True, nargs="+", type=Path)
    parser.add_argument("--fire-workspace", type=Path, default=Path("data/labeling/overview_fire_20260714"))
    parser.add_argument("--damage-workspace", type=Path, default=Path("data/labeling/overview_damage_20260714"))
    parser.add_argument("--fire-label", action="append", default=[], metavar="FA-01=fire2")
    parser.add_argument("--damage-label", action="append", default=[], metavar="FA-01=damage")
    args = parser.parse_args()
    report_path = args.report.resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    sources = {path.name: path.resolve() for path in args.source}
    report_names = {str(item["image_name"]) for item in report["images"]}
    if set(sources) != report_names:
        raise ValueError(f"source/report mismatch: source={sorted(sources)} report={sorted(report_names)}")
    fire_overrides = _parse_label_overrides(args.fire_label, {"fire1", "fire2", "nonfire"})
    damage_overrides = _parse_label_overrides(args.damage_label, {"damage", "normal"})
    _update_workspace(
        args.fire_workspace,
        report_path,
        report,
        sources,
        task="fire",
        label_overrides=fire_overrides,
    )
    _update_workspace(
        args.damage_workspace,
        report_path,
        report,
        sources,
        task="damage",
        label_overrides=damage_overrides,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
