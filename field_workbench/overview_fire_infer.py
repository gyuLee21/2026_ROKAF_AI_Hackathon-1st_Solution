"""Run timed end-to-end overview fire inference on one or more top-view images."""

from __future__ import annotations

import argparse
import math
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from bda_pipeline.core.time_utils import iso_timestamp, timestamp_for_path
from bda_pipeline.detectors.factory import make_overview_damage_classifier, make_overview_fire_classifier
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.vision.debug_draw import draw_overview_fire_classifications
from bda_pipeline.vision.preprocess import load_image, save_image
from field_workbench.common import (
    create_context,
    json_safe,
    make_aruco_estimator,
    make_overview_builder,
)
from field_workbench.model_tools import collect_images
from field_workbench.overview_fire_dataset import (
    build_registration_reference,
    detect_overview_markers,
    make_sift_registrar,
)
from bda_pipeline.vision.overview_recovery import (
    is_recoverable_overview,
    recovery_min_expected_markers,
)


TIMING_KEYS = (
    "load_sec",
    "preprocess_sec",
    "aruco_detection_sec",
    "registration_sec",
    "bev_warp_sec",
    "crop_sec",
    "fire_inference_sec",
    "damage_inference_sec",
    "inference_sec",
    "output_sec",
    "total_sec",
)


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "overview-fire-infer",
        help="run timed homography-to-fire inference on top-view images",
    )
    parser.add_argument(
        "--input",
        required=True,
        nargs="+",
        type=Path,
        help="image files or directories; directories are searched recursively",
    )
    parser.add_argument(
        "--latest",
        type=int,
        help="process only the N most recently modified images",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="clean four-marker reference image; auto-selected from the inputs when omitted",
    )
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--force-sift",
        action="store_true",
        help="attempt reference SIFT below the configured two-marker runtime threshold",
    )
    parser.set_defaults(handler=run)


def select_inference_images(inputs: Iterable[Path], latest: int | None = None) -> list[Path]:
    images: dict[Path, Path] = {}
    for raw_path in inputs:
        path = raw_path.resolve()
        for image in collect_images(path):
            images[image.resolve()] = image.resolve()
    selected = sorted(
        images.values(),
        key=lambda path: (path.stat().st_mtime_ns, path.name.lower(), str(path).lower()),
    )
    if not selected:
        raise FileNotFoundError("no supported inference images found")
    if latest is not None:
        if latest <= 0:
            raise ValueError("--latest must be positive")
        selected = selected[-latest:]
    return selected


def timing_summary(records: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    for key in TIMING_KEYS:
        values = sorted(
            float(record["timings"][key])
            for record in records
            if key in record["timings"]
        )
        if not values:
            continue
        p50_index = max(0, math.ceil(0.50 * len(values)) - 1)
        p95_index = max(0, math.ceil(0.95 * len(values)) - 1)
        summary[key] = {
            "count": len(values),
            "sum": sum(values),
            "mean": sum(values) / len(values),
            "p50": values[p50_index],
            "p95": values[p95_index],
            "max": values[-1],
        }
    return summary


def _prepare_output(path: Path, overwrite: bool) -> Path:
    resolved = path.resolve()
    if resolved == Path.cwd().resolve():
        raise ValueError("inference output cannot be the repository root")
    if resolved.exists() and any(resolved.iterdir()):
        if not overwrite:
            raise FileExistsError(f"output directory is not empty; use --overwrite: {resolved}")
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _sync_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        return


def _auto_reference(context, images: list[Path]) -> Path:
    estimator = make_aruco_estimator(context)
    builder = make_overview_builder(context)
    attempts: list[str] = []
    for path in images:
        image = context.preprocessor.process(load_image(path))
        markers = detect_overview_markers(image, estimator, builder.expected_aruco_ids)
        marker_ids = sorted(marker.marker_id for marker in markers)
        attempts.append(f"{path.name}:{marker_ids}")
        if builder.is_overview(markers):
            return path
    raise RuntimeError(
        "no four-marker reference found in inputs; pass --reference. "
        f"attempts={attempts}"
    )


def _estimate_bev(
    image_id: str,
    image: np.ndarray,
    markers,
    builder,
    registrar,
    reference,
    map_features,
    config: dict[str, Any],
    force_sift: bool = False,
) -> tuple[np.ndarray, str, dict[str, Any], float, float]:
    if builder.is_overview(markers):
        registration_started = time.perf_counter()
        homography = builder.estimate_observation_homography(markers, tuple(image.shape[:2]))
        registration_sec = time.perf_counter() - registration_started
        if homography is None:
            raise RuntimeError(f"ArUco homography failed: {image_id}")
        warp_started = time.perf_counter()
        bev = builder.warp_observation_to_bev(image, homography)
        bev_warp_sec = time.perf_counter() - warp_started
        if bev is None:
            raise RuntimeError(f"ArUco BEV warp failed: {image_id}")
        quality = {
            "used_marker_ids": homography.used_marker_ids,
            "reprojection_error": homography.reprojection_error,
        }
        return bev, "aruco_4", quality, registration_sec, bev_warp_sec

    if not force_sift and not is_recoverable_overview(markers, builder.expected_aruco_ids, config):
        raise RuntimeError(
            f"image is neither a four-marker nor recoverable overview: {image_id}; "
            f"detected={sorted(marker.marker_id for marker in markers)}"
        )
    registration_started = time.perf_counter()
    match = registrar.estimate(image_id, image, map_features, reference)
    registration_sec = time.perf_counter() - registration_started
    if not match.ok or match.h_low_to_bev_px is None:
        raise RuntimeError(
            f"SIFT reference registration failed: {image_id}: {match.reason}: {match.debug}"
        )
    import cv2

    warp_started = time.perf_counter()
    bev = cv2.warpPerspective(
        image,
        np.asarray(match.h_low_to_bev_px, dtype=np.float64),
        (reference.width_px, reference.height_px),
    )
    bev_warp_sec = time.perf_counter() - warp_started
    return bev, "sift_reference", match.to_dict(), registration_sec, bev_warp_sec


def _prediction_records(result, damage_result) -> list[dict[str, Any]]:
    detections = {item.zone: item for item in result.detections}
    damage_detections = {item.zone: item for item in damage_result.detections}
    records: list[dict[str, Any]] = []
    for crop in result.crops:
        prediction = crop.classification
        detection = detections.get(crop.zone)
        damage_prediction = damage_result.predictions.get(crop.zone)
        damage_detection = damage_detections.get(crop.zone)
        final_status = "fire" if detection and detection.status == "fire" else (
            "destroy" if damage_detection and damage_detection.status == "destroy" else "normal"
        )
        records.append(
            {
                "zone": crop.zone,
                "classification": prediction.label if prediction else None,
                "confidence": prediction.confidence if prediction else None,
                "probabilities": dict(prediction.probabilities) if prediction else {},
                "accepted": bool(prediction and prediction.accepted),
                "damage_classification": damage_prediction.label if damage_prediction else None,
                "damage_confidence": damage_prediction.confidence if damage_prediction else None,
                "damage_probabilities": dict(damage_prediction.probabilities) if damage_prediction else {},
                "damage_accepted": bool(damage_prediction and damage_prediction.accepted),
                "final_status": final_status,
                "fire_detected": bool(detection and detection.status == "fire"),
            }
        )
    return records


def _timing_text(report: dict[str, Any]) -> str:
    lines = [
        "Overview fire end-to-end inference timing",
        f"images: {report['image_count']}",
        f"reference: {report['reference']}",
        f"model_startup_sec: {report['startup_timings']['model_startup_sec']:.6f}",
        f"reference_prepare_sec: {report['startup_timings']['reference_prepare_sec']:.6f}",
        "",
    ]
    for record in report["images"]:
        timings = record["timings"]
        lines.append(
            f"{record['image_name']} method={record['registration_method']} "
            + " ".join(f"{key}={timings[key]:.6f}" for key in TIMING_KEYS if key in timings)
        )
        lines.append(
            "  "
            + " ".join(
                f"{item['zone']}={item['final_status'] or 'uncertain'}"
                f"({item['classification']},{float(item['confidence'] or 0.0):.4f})"
                for item in record["predictions"]
            )
        )
    lines.extend(
        [
            "",
            f"pipeline_total_sec: {report['pipeline_total_sec']:.6f}",
            f"per_image_total_mean_sec: {report['timing_summary']['total_sec']['mean']:.6f}",
            f"per_image_total_p95_sec: {report['timing_summary']['total_sec']['p95']:.6f}",
        ]
    )
    return "\n".join(lines) + "\n"


def infer(
    inputs: list[Path],
    *,
    latest: int | None,
    reference_path: Path | None,
    config_path: str | Path,
    out_dir: Path,
    overwrite: bool = False,
    force_sift: bool = False,
) -> Path:
    started_at = iso_timestamp()
    pipeline_started = time.perf_counter()
    output = _prepare_output(out_dir, overwrite)
    context = create_context("overview-fire-infer", config_path, output / "workbench")
    images = select_inference_images(inputs, latest)

    reference_selection_started = time.perf_counter()
    if reference_path is None:
        selected_reference = _auto_reference(context, images)
    else:
        selected_reference = reference_path.resolve()
        if not selected_reference.is_file():
            raise FileNotFoundError(f"reference image not found: {selected_reference}")
    reference_selection_sec = time.perf_counter() - reference_selection_started

    reference_started = time.perf_counter()
    estimator, builder, reference, _, map_features = build_registration_reference(
        context,
        selected_reference,
        output,
    )
    reference_prepare_sec = time.perf_counter() - reference_started
    registrar = make_sift_registrar(context)

    model_started = time.perf_counter()
    classifier = make_overview_fire_classifier(context.config, context.logger)
    damage_classifier = make_overview_damage_classifier(context.config, context.logger)
    classifier.preload()
    classifier.warmup()
    damage_classifier.preload()
    damage_classifier.warmup()
    _sync_cuda()
    model_startup_sec = time.perf_counter() - model_started

    records: list[dict[str, Any]] = []
    method_counts = {"aruco_4": 0, "sift_reference": 0}
    for index, path in enumerate(images, start=1):
        image_started = time.perf_counter()
        load_started = time.perf_counter()
        raw = load_image(path)
        load_sec = time.perf_counter() - load_started

        preprocess_started = time.perf_counter()
        image = context.preprocessor.process(raw)
        preprocess_sec = time.perf_counter() - preprocess_started

        marker_started = time.perf_counter()
        markers = detect_overview_markers(
            image,
            estimator,
            builder.expected_aruco_ids,
            minimum_expected=recovery_min_expected_markers(context.config),
        )
        aruco_detection_sec = time.perf_counter() - marker_started

        bev, method, quality, registration_sec, bev_warp_sec = _estimate_bev(
            path.stem,
            image,
            markers,
            builder,
            registrar,
            reference,
            map_features,
            context.config,
            force_sift=force_sift,
        )
        method_counts[method] += 1
        bev_path = output / "bev" / f"{path.stem}__bev.jpg"
        map_state = replace(
            reference,
            source_image_id=path.stem,
            bev_image_path=bev_path,
            map_version=index,
        )

        _sync_cuda()
        classify_started = time.perf_counter()
        result = classifier.predict(bev, path.name, map_state)
        damage_result = damage_classifier.predict_crops(result.crops, path.name, map_state)
        _sync_cuda()
        classify_total_sec = time.perf_counter() - classify_started
        crop_sec = float(result.timings.get("overview_crop_sec", 0.0))
        fire_inference_sec = float(result.timings.get("overview_fire_batch_sec", 0.0))
        damage_inference_sec = float(damage_result.timings.get("overview_damage_batch_sec", 0.0))
        inference_sec = fire_inference_sec + damage_inference_sec
        unaccounted = max(0.0, classify_total_sec - crop_sec - inference_sec)
        inference_sec += unaccounted
        predictions = _prediction_records(result, damage_result)

        output_started = time.perf_counter()
        if not save_image(bev_path, bev):
            raise RuntimeError(f"failed to save BEV: {bev_path}")
        for crop in result.crops:
            crop_path = output / "crops" / f"{path.stem}__{crop.zone}.png"
            if not save_image(crop_path, crop.image):
                raise RuntimeError(f"failed to save crop: {crop_path}")
        draw_overview_fire_classifications(
            bev,
            result,
            output / "annotated" / f"{path.stem}__fire.jpg",
        )
        output_sec = time.perf_counter() - output_started
        total_sec = time.perf_counter() - image_started
        timings = {
            "load_sec": load_sec,
            "preprocess_sec": preprocess_sec,
            "aruco_detection_sec": aruco_detection_sec,
            "registration_sec": registration_sec,
            "bev_warp_sec": bev_warp_sec,
            "crop_sec": crop_sec,
            "inference_sec": inference_sec,
            "fire_inference_sec": fire_inference_sec,
            "damage_inference_sec": damage_inference_sec,
            "output_sec": output_sec,
            "total_sec": total_sec,
        }
        record = {
            "image_index": index,
            "image_name": path.name,
            "source": str(path),
            "input_shape": list(image.shape),
            "detected_marker_ids": sorted(marker.marker_id for marker in markers),
            "registration_method": method,
            "registration_quality": quality,
            "complete": result.complete,
            "uncertain_zones": list(result.uncertain_zones),
            "damage_uncertain_zones": list(damage_result.uncertain_zones),
            "predictions": predictions,
            "facility_status": [
                {"zone": item["zone"], "status": item["final_status"]}
                for item in predictions
                if item["final_status"] is not None
            ],
            "artifacts": {
                "bev": str(bev_path),
                "annotated": str(output / "annotated" / f"{path.stem}__fire.jpg"),
                "crops": str(output / "crops"),
            },
            "timings": timings,
        }
        records.append(record)
        atomic_write_json(output / "results" / f"{path.stem}.json", json_safe(record))
        statuses = " ".join(
            f"{item['zone']}={item['final_status'] or 'uncertain'}"
            for item in predictions
        )
        print(
            f"[{index}/{len(images)}] {path.name} method={method} "
            f"total={total_sec:.3f}s inference={inference_sec:.3f}s {statuses}"
        )

    report = {
        "tool": "field_workbench.overview_fire_infer",
        "started_at": started_at,
        "completed_at": iso_timestamp(),
        "config": str(Path(config_path).resolve()),
        "models": {
            task: str(Path(
                context.config.get("model_paths", {}).get("models", {}).get(task, {}).get(
                    "path", f"models/{task}/best.pt"
                )
            ).resolve())
            for task in ("overview_fire", "overview_damage")
        },
        "reference": str(selected_reference),
        "image_count": len(records),
        "registration_method_counts": method_counts,
        "startup_timings": {
            "reference_selection_sec": reference_selection_sec,
            "reference_prepare_sec": reference_prepare_sec,
            "model_startup_sec": model_startup_sec,
        },
        "timing_summary": timing_summary(records),
        "pipeline_total_sec": time.perf_counter() - pipeline_started,
        "images": records,
    }
    report = json_safe(report)
    report_path = atomic_write_json(output / "inference_report.json", report)
    (output / "timing_report.txt").write_text(_timing_text(report), encoding="utf-8")
    return report_path


def run(args: argparse.Namespace) -> int:
    out_dir = args.out or (
        Path("runs/field_workbench") / timestamp_for_path() / "overview_fire_infer"
    )
    report_path = infer(
        args.input,
        latest=args.latest,
        reference_path=args.reference,
        config_path=args.config,
        out_dir=out_dir,
        overwrite=bool(args.overwrite),
        force_sift=bool(args.force_sift),
    )
    print(f"report: {report_path}")
    print(f"timings: {report_path.parent / 'timing_report.txt'}")
    return 0
