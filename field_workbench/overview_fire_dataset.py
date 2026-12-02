"""Prepare and finalize the overview fire image-classification dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from bda_pipeline.app.prepare_overview_fire_crops import OverviewFireCropDatasetPreparer
from bda_pipeline.core.event_models import OverviewMap
from bda_pipeline.core.models import ArucoMarker
from bda_pipeline.vision.aruco_homography import detect_expected_markers
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.vision.global_map_features import GlobalMapFeatureBuilder
from bda_pipeline.vision.low_alt_registration import LowAltRegistrar
from bda_pipeline.vision.overview_recovery import (
    is_recoverable_overview,
    make_overview_recovery_registrar,
    recover_overview_bev,
    recovery_min_expected_markers,
)
from bda_pipeline.vision.preprocess import load_image, save_image
from field_workbench.common import (
    create_context,
    make_aruco_estimator,
    make_overview_builder,
)
from field_workbench.visualization import (
    annotate_aruco,
    labeled_image_grid,
    overlay_facility_rois,
    overlay_zones,
    side_by_side,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CLASSES = ("fire1", "fire2", "nonfire")
DEFAULT_REFERENCE = "DJI_20260714155146_0073_D.JPG"


def register(subparsers) -> None:
    prepare = subparsers.add_parser(
        "overview-fire-prepare",
        help="copy top views, register them to BEV, and create X-AnyLabeling crops",
    )
    prepare.add_argument("--source", required=True, type=Path)
    prepare.add_argument("--workspace", required=True, type=Path)
    prepare.add_argument("--reference", type=Path, default=Path(DEFAULT_REFERENCE))
    prepare.add_argument("--config", default="configs/mission.yaml")
    prepare.add_argument("--overwrite", action="store_true")
    prepare.set_defaults(handler=run_prepare)

    finalize = subparsers.add_parser(
        "overview-fire-finalize",
        help="convert X-AnyLabeling flags into a grouped train/val dataset",
    )
    finalize.add_argument("--workspace", required=True, type=Path)
    finalize.add_argument("--out", type=Path, default=Path("data/datasets/overview_fire"))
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


def _prepare_empty_directory(path: Path, *, overwrite: bool, forbidden: Iterable[Path]) -> None:
    resolved = path.resolve()
    forbidden_paths = {item.resolve() for item in forbidden}
    if resolved in forbidden_paths:
        raise ValueError(f"refusing to replace protected directory: {resolved}")
    existing = (
        [item for item in resolved.iterdir() if item.name != ".gitkeep"]
        if resolved.exists()
        else []
    )
    if existing:
        if not overwrite:
            raise FileExistsError(f"output directory is not empty; use --overwrite: {resolved}")
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True, exist_ok=True)


def detect_overview_markers(
    image: np.ndarray,
    estimator,
    expected_ids: Iterable[int],
    minimum_expected: int | None = None,
) -> list[ArucoMarker]:
    """Use the same raw-image ArUco detection policy as mission runtime."""
    expected = [int(value) for value in expected_ids]
    required = len(expected) if minimum_expected is None else int(minimum_expected)
    return detect_expected_markers(
        image,
        estimator,
        expected,
        minimum_expected=required,
    )


def _copy_source_images(source: Path, workspace: Path) -> list[Path]:
    if not source.is_dir():
        raise FileNotFoundError(f"top-view source directory not found: {source}")
    images = sorted(
        item for item in source.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise ValueError(f"no supported top-view images found: {source}")
    raw_dir = workspace / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for image in images:
        destination = raw_dir / image.name
        shutil.copy2(image, destination)
        copied.append(destination)
    return copied


def _reference_path(reference: Path, copied: list[Path]) -> Path:
    by_name = {path.name.lower(): path for path in copied}
    candidate = by_name.get(reference.name.lower())
    if candidate is None:
        available = ", ".join(path.name for path in copied)
        raise FileNotFoundError(
            f"reference image was not copied from the source: {reference.name}; available={available}"
        )
    return candidate


def build_registration_reference(context, reference_path: Path, workspace: Path):
    estimator = make_aruco_estimator(context)
    builder = make_overview_builder(context)
    builder.image_writer = lambda path, image: save_image(path, image)
    image = context.preprocessor.process(load_image(reference_path))
    markers = detect_overview_markers(image, estimator, builder.expected_aruco_ids)
    if not builder.is_overview(markers):
        raise RuntimeError(
            f"reference requires four ArUco markers: {reference_path.name}; "
            f"detected={sorted(marker.marker_id for marker in markers)}"
        )
    overview, bev = builder.build(
        image_id=reference_path.stem,
        image=image,
        markers=markers,
        out_dir=workspace / "bev",
        map_version=1,
    )
    if overview is None or bev is None:
        raise RuntimeError(f"failed to build reference BEV: {reference_path}")
    registration_cfg = context.config.get("event_pipeline", {}).get("registration", {})
    features = GlobalMapFeatureBuilder(
        nfeatures=int(registration_cfg.get("map_sift_nfeatures", 12000)),
        logger=context.logger,
    ).build(bev, overview.map_version)
    if features is None:
        raise RuntimeError("reference BEV contains no SIFT features")
    return estimator, builder, overview, bev, features


def make_sift_registrar(context) -> LowAltRegistrar:
    return make_overview_recovery_registrar(context.config, context.logger)


def _registered_bev(
    image_id: str,
    image: np.ndarray,
    markers: list[ArucoMarker],
    builder,
    registrar: LowAltRegistrar,
    reference: OverviewMap,
    map_features,
    config: dict[str, Any],
) -> tuple[np.ndarray, str, dict[str, Any]]:
    if builder.is_overview(markers):
        homography = builder.estimate_observation_homography(markers, tuple(image.shape[:2]))
        if homography is None:
            raise RuntimeError(f"ArUco homography failed: {image_id}")
        bev = builder.warp_observation_to_bev(image, homography)
        if bev is None:
            raise RuntimeError(f"ArUco BEV warp failed: {image_id}")
        return bev, "aruco_4", {
            "used_marker_ids": homography.used_marker_ids,
            "reprojection_error": homography.reprojection_error,
        }

    if not is_recoverable_overview(markers, builder.expected_aruco_ids, config):
        raise RuntimeError(
            f"image is neither a four-marker nor recoverable overview: {image_id}; "
            f"detected={sorted(marker.marker_id for marker in markers)}"
        )
    match, bev = recover_overview_bev(image_id, image, map_features, reference, registrar)
    if bev is None:
        raise RuntimeError(
            f"SIFT reference registration failed: {image_id}: {match.reason}: {match.debug}"
        )
    return bev, "sift_reference", match.to_dict()


def _write_labeling_helpers(workspace: Path) -> None:
    classes_path = workspace / "classes.txt"
    classes_path.write_text("fire1\nfire2\nnonfire\n", encoding="utf-8")
    instructions = (
        "Overview fire labeling\n"
        "1. Run label_with_xanylabeling.bat.\n"
        "2. Press Ctrl+3 and select MultiClass mode.\n"
        "3. Set exactly one flag for every image: fire1, fire2, or nonfire.\n"
        "4. Use D for next image, A for previous, and Ctrl+D for next unlabeled image.\n"
        "5. Autosave must create one JSON file beside every PNG.\n"
        "6. Close X-AnyLabeling after all 102 images have JSON annotations.\n"
        "7. Run overview-fire-finalize from the repository root.\n"
        "8. Train overview_fire, then run model-val on the finalized dataset.\n"
    )
    (workspace / "README_labeling.txt").write_text(instructions, encoding="utf-8")
    python = Path.home() / "miniconda3" / "envs" / "x-anylabeling-cu12" / "python.exe"
    command = (
        "@echo off\r\n"
        'pushd "%~dp0\\..\\..\\.."\r\n'
        f'"{python}" "scripts/launch_xanylabeling_gpu.py" --flags fire1,fire2,nonfire '
        '--autosave --nodata --filename "%~dp0xanylabeling"\r\n'
        "popd\r\n"
        "pause\r\n"
    )
    (workspace / "label_with_xanylabeling.bat").write_text(command, encoding="ascii")


def prepare_workspace(
    source: Path,
    workspace: Path,
    reference: Path,
    config_path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    source = source.resolve()
    workspace = workspace.resolve()
    _prepare_empty_directory(
        workspace,
        overwrite=overwrite,
        forbidden=(source, Path.cwd()),
    )
    copied = _copy_source_images(source, workspace)
    reference_path = _reference_path(reference, copied)
    context = create_context(
        "overview-fire-prepare",
        config_path,
        workspace / "workbench",
    )
    estimator, builder, overview, reference_bev, map_features = build_registration_reference(
        context,
        reference_path,
        workspace,
    )
    registrar = make_sift_registrar(context)
    cropper = OverviewFireCropDatasetPreparer(context.config, logger=context.logger).cropper
    scale = float(context.config.get("event_pipeline", {}).get("map_scale_px_per_cm", 10))
    records: list[dict[str, Any]] = []
    method_counts = {"aruco_4": 0, "sift_reference": 0}
    for index, path in enumerate(copied, start=1):
        image = context.preprocessor.process(load_image(path))
        markers = detect_overview_markers(
            image,
            estimator,
            builder.expected_aruco_ids,
            minimum_expected=recovery_min_expected_markers(context.config),
        )
        bev, method, quality = _registered_bev(
            path.stem,
            image,
            markers,
            builder,
            registrar,
            overview,
            map_features,
            context.config,
        )
        method_counts[method] += 1
        bev_path = workspace / "bev" / f"{path.stem}__bev.jpg"
        if not save_image(bev_path, bev):
            raise RuntimeError(f"failed to save BEV: {bev_path}")
        crops = cropper.extract(bev, source_overview_id=path.stem, map_version=1)
        annotated = annotate_aruco(image, markers, builder.expected_aruco_ids)
        bev_overlay = overlay_facility_rois(
            overlay_zones(bev, context.config["field_map"], scale),
            crops,
        )
        alignment = side_by_side(annotated, bev_overlay, method, "BEV + facility ROIs")
        alignment_path = workspace / "previews" / f"{path.stem}__alignment.jpg"
        if not save_image(alignment_path, alignment):
            raise RuntimeError(f"failed to save alignment preview: {alignment_path}")
        crop_grid = labeled_image_grid(
            [(crop.zone, crop.image) for crop in crops],
            columns=3,
        )
        grid_path = workspace / "previews" / f"{path.stem}__facility_crops.jpg"
        if not save_image(grid_path, crop_grid):
            raise RuntimeError(f"failed to save crop preview: {grid_path}")
        for crop in crops:
            filename = f"{index:03d}_{path.stem}__{crop.zone}.png"
            crop_path = workspace / "xanylabeling" / filename
            if not save_image(crop_path, crop.image):
                raise RuntimeError(f"failed to save classifier crop: {crop_path}")
            records.append(
                {
                    "source": str(path.relative_to(workspace).as_posix()),
                    "source_original": str((source / path.name).resolve()),
                    "group_id": path.stem,
                    "zone": crop.zone,
                    "crop_index": crop.crop_index,
                    "crop": str(crop_path.relative_to(workspace).as_posix()),
                    "world_bbox_cm": list(crop.world_bbox_cm),
                    "bev_bbox_xyxy": list(crop.bev_bbox_xyxy),
                    "padding_ltrb": list(crop.padding_ltrb),
                    "sha256": _sha256(crop_path),
                    "registration_method": method,
                }
            )
        context.logger.info(
            "prepared overview fire image=%s method=%s markers=%s crops=%s",
            path.name,
            method,
            sorted(marker.marker_id for marker in markers),
            len(crops),
        )

    expected_crop_count = len(copied) * len(cropper.facility_zones)
    if len(records) != expected_crop_count:
        raise RuntimeError(
            f"crop count mismatch: expected={expected_crop_count}, actual={len(records)}"
        )
    _write_labeling_helpers(workspace)
    payload = {
        "tool": "field_workbench.overview_fire_dataset.prepare",
        "source": str(source),
        "workspace": str(workspace),
        "reference": str(reference_path.relative_to(workspace).as_posix()),
        "reference_bev_shape": list(reference_bev.shape),
        "classes": list(CLASSES),
        "image_count": len(copied),
        "crop_count": len(records),
        "facility_zones": list(cropper.facility_zones),
        "registration_method_counts": method_counts,
        "records": records,
    }
    return atomic_write_json(workspace / "workspace_manifest.json", payload)


def read_xany_label(annotation_path: Path) -> str:
    try:
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid X-AnyLabeling JSON: {annotation_path}: {exc}") from exc
    flags = annotation.get("flags") if isinstance(annotation, dict) else None
    if not isinstance(flags, dict):
        raise ValueError(f"X-AnyLabeling annotation has no flags object: {annotation_path}")
    unknown_selected = sorted(
        str(name) for name, value in flags.items() if name not in CLASSES and value is True
    )
    if unknown_selected:
        raise ValueError(
            f"unexpected selected X-AnyLabeling flags in {annotation_path}: {unknown_selected}"
        )
    selected = [label for label in CLASSES if flags.get(label) is True]
    if len(selected) != 1:
        raise ValueError(
            f"select exactly one of {list(CLASSES)} in {annotation_path}; selected={selected}"
        )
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
    records = manifest.get("records") if isinstance(manifest, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError("workspace manifest has no crop records")

    labeled_records: list[tuple[dict[str, Any], Path, str]] = []
    missing: list[Path] = []
    for record in records:
        crop_path = workspace / str(record["crop"])
        annotation_path = crop_path.with_suffix(".json")
        if not annotation_path.is_file():
            missing.append(annotation_path)
            continue
        labeled_records.append((record, crop_path, read_xany_label(annotation_path)))
    if missing:
        sample = ", ".join(path.name for path in missing[:8])
        raise ValueError(
            f"X-AnyLabeling annotations are incomplete: missing={len(missing)} sample={sample}"
        )

    split_entries = [{"group_id": str(record["group_id"])} for record in records]
    group_splits = OverviewFireCropDatasetPreparer._assign_splits(
        split_entries,
        val_fraction=val_fraction,
        seed=seed,
        labeled=True,
    )
    output = output.resolve()
    _prepare_empty_directory(
        output,
        overwrite=overwrite,
        forbidden=(workspace, Path.cwd()),
    )
    hashes_by_split: dict[str, set[str]] = {"train": set(), "val": set()}
    class_counts: dict[str, dict[str, int]] = {
        "train": {label: 0 for label in CLASSES},
        "val": {label: 0 for label in CLASSES},
    }
    output_records: list[dict[str, Any]] = []
    for record, crop_path, label in labeled_records:
        group_id = str(record["group_id"])
        split = str(group_splits[group_id])
        destination = output / split / label / crop_path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(crop_path, destination)
        digest = _sha256(destination)
        other_split = "val" if split == "train" else "train"
        if digest in hashes_by_split[other_split]:
            raise ValueError(f"identical crop leaked across train/val: {crop_path}")
        hashes_by_split[split].add(digest)
        class_counts[split][label] += 1
        output_records.append(
            {
                **record,
                "label": label,
                "split": split,
                "output": str(destination.relative_to(output).as_posix()),
                "sha256": digest,
            }
        )

    required_splits = ("train", "val") if val_fraction > 0 else ("train",)
    for split in required_splits:
        missing_classes = [label for label in CLASSES if class_counts[split][label] == 0]
        if missing_classes:
            raise ValueError(f"overview fire dataset has empty classes in {split}: {missing_classes}")
    dataset_manifest = {
        "tool": "field_workbench.overview_fire_dataset.finalize",
        "source_workspace": str(workspace),
        "classes": list(CLASSES),
        "val_fraction": val_fraction,
        "seed": seed,
        "group_splits": group_splits,
        "class_counts": class_counts,
        "crop_count": len(output_records),
        "records": output_records,
    }
    return atomic_write_json(output / "crop_manifest.json", dataset_manifest)


def run_prepare(args: argparse.Namespace) -> int:
    manifest = prepare_workspace(
        args.source,
        args.workspace,
        args.reference,
        args.config,
        overwrite=bool(args.overwrite),
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    print(f"images={payload['image_count']} crops={payload['crop_count']}")
    print(f"registration={payload['registration_method_counts']}")
    print(f"labeling folder: {args.workspace.resolve() / 'xanylabeling'}")
    print(f"manifest: {manifest}")
    return 0


def run_finalize(args: argparse.Namespace) -> int:
    manifest = finalize_workspace(
        args.workspace,
        args.out,
        val_fraction=float(args.val_fraction),
        seed=int(args.seed),
        overwrite=bool(args.overwrite),
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    print(f"dataset: {args.out.resolve()}")
    print(f"class counts: {payload['class_counts']}")
    print(f"manifest: {manifest}")
    return 0
