"""Register reproducibly sampled video frames against one overview image."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from bda_pipeline.core.event_models import OverviewMap
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.vision.low_alt_registration import LowAltRegistrar
from bda_pipeline.vision.map_geometry import matrix_to_list, transform_point
from bda_pipeline.vision.global_map_features import GlobalMapFeatureBuilder
from bda_pipeline.vision.overview_recovery import make_overview_recovery_registrar
from field_workbench.common import (
    ReferenceMap,
    build_reference_map,
    create_context,
    load_processed_image,
    make_aruco_estimator,
)
from field_workbench.registration_check import RegistrationRun, draw_sift_matches
from field_workbench.visualization import draw_low_projection, save


def _fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(
        image,
        (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.full((height, width, 3), 32, dtype=np.uint8)
    x = (width - resized.shape[1]) // 2
    y = (height - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def _label(image: np.ndarray, title: str, detail: str = "") -> np.ndarray:
    canvas = image.copy()
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 72), (255, 255, 255), -1)
    cv2.putText(canvas, title, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
    if detail:
        cv2.putText(canvas, detail, (16, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 20, 20), 1)
    return canvas


def _comparison(
    original: np.ndarray,
    matches: np.ndarray,
    projection: np.ndarray,
    *,
    frame_index: int,
    timestamp_sec: float,
    result: dict[str, Any],
) -> np.ndarray:
    status = "PASS" if result["ok"] else f"FAIL: {result['reason']}"
    candidate = "" if result["ok"] else f" | candidate={result['candidate_zone'] or 'OUTSIDE'}"
    summary = (
        f"{status} | zone={result['center_zone']} | inliers={result['inlier_count']} "
        f"({result['inlier_ratio']:.3f}) | error={result['reprojection_error']}{candidate}"
    )
    left = _label(
        _fit(original, 960, 540),
        "Original video frame",
        f"frame={frame_index}, time={timestamp_sec:.3f}s",
    )
    right = _label(_fit(projection, 960, 540), "Location on overview 110", summary)
    match_panel = _label(
        _fit(matches, 1920, 720),
        "SIFT inlier matches: frame 109 -> overview 110 image",
        f"good_matches={result['good_matches']}, visual_inliers={result['visual_inliers']}",
    )
    return np.vstack((np.hstack((left, right)), match_panel))


def _draw_untrusted_center(
    reference: np.ndarray,
    h_frame_to_reference: list[list[float]],
    frame_shape: tuple[int, ...],
    label: str,
) -> np.ndarray:
    canvas = reference.copy()
    h, w = frame_shape[:2]
    center = np.float32([[[w / 2.0, h / 2.0]]])
    projected = cv2.perspectiveTransform(
        center,
        np.asarray(h_frame_to_reference, dtype=np.float64),
    )[0, 0]
    if np.isfinite(projected).all():
        x, y = (int(round(projected[0])), int(round(projected[1])))
        if 0 <= x < canvas.shape[1] and 0 <= y < canvas.shape[0]:
            cv2.drawMarker(canvas, (x, y), (255, 0, 255), cv2.MARKER_CROSS, 45, 7)
            cv2.putText(
                canvas,
                label,
                (max(10, min(x + 20, canvas.shape[1] - 700)), max(45, y - 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 0, 255),
                3,
            )
            return canvas
    cv2.putText(
        canvas,
        f"UNTRUSTED CENTER OUTSIDE IMAGE: {label}",
        (60, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 255),
        3,
    )
    return canvas


def _overlay_world_zones(
    image: np.ndarray,
    field_map: dict[str, Any],
    h_world_to_image: np.ndarray,
) -> np.ndarray:
    canvas = image.copy()
    colors = {
        "runway": (0, 255, 255),
        "taxiway_a": (255, 180, 0),
        "taxiway_b": (255, 180, 0),
        "facility": (0, 120, 255),
    }
    for group, zones in field_map.get("zones", {}).items():
        color = colors.get(group, (255, 255, 255))
        for name, polygon in zones.items():
            world = np.float32(polygon).reshape(-1, 1, 2)
            points = cv2.perspectiveTransform(world, h_world_to_image).astype(np.int32)
            cv2.polylines(canvas, [points], True, color, 5)
            center = np.mean(points.reshape(-1, 2), axis=0).astype(int)
            cv2.putText(
                canvas,
                name,
                tuple(center),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )
    return canvas


def _build_experiment_reference(context, overview_path: Path) -> tuple[ReferenceMap, np.ndarray]:
    """Register overview 110 to the permanent map, then use its pixels as the SIFT target."""
    source = overview_path.resolve()
    raw, image = load_processed_image(context, source)
    event_cfg = context.config.get("event_pipeline", {})
    permanent_path = Path(event_cfg.get("overview", {}).get("reference_image", ""))
    permanent = build_reference_map(context, permanent_path)
    recovery = make_overview_recovery_registrar(context.config, context.logger).estimate(
        source.stem,
        image,
        permanent.map_features,
        permanent.overview,
    )
    if not recovery.ok or recovery.h_low_to_world_cm is None:
        raise RuntimeError(f"failed to register overview 110 to permanent map: {recovery.reason}")
    h_reference_to_world = np.asarray(recovery.h_low_to_world_cm, dtype=np.float64)

    registration_cfg = event_cfg.get("registration", {})
    map_features = GlobalMapFeatureBuilder(
        nfeatures=int(registration_cfg.get("map_sift_nfeatures", 12000)),
        logger=context.logger,
    ).build(image, 110)
    if map_features is None:
        raise RuntimeError("overview 110 contains no SIFT features")
    fake_overview = OverviewMap(
        map_version=110,
        source_image_id=source.stem,
        bev_image_path=None,
        width_px=image.shape[1],
        height_px=image.shape[0],
        scale_px_per_cm=1.0,
        h_overview_to_world_cm=matrix_to_list(h_reference_to_world),
        h_overview_to_bev_px=matrix_to_list(np.eye(3)),
        aruco_ids=[marker.marker_id for marker in make_aruco_estimator(context).detect_markers(image)],
    )
    return (
        ReferenceMap(source, raw, image, [], fake_overview, image, map_features),
        h_reference_to_world,
    )


def _register_frame(context, reference: ReferenceMap, frame_path: Path, h_reference_to_world: np.ndarray):
    raw, image = load_processed_image(context, frame_path)
    registration_cfg = context.config.get("event_pipeline", {}).get("registration", {})
    registrar = LowAltRegistrar(registration_cfg, logger=context.logger)
    geo = registrar.estimate(frame_path.stem, image, reference.map_features, reference.overview)

    candidate_geo = geo
    if not geo.ok:
        candidate_cfg = dict(registration_cfg)
        candidate_cfg.update(
            {
                "min_good_matches": 4,
                "min_inliers": 4,
                "min_inlier_ratio": 0.0,
                "max_reprojection_error_px": 10.0,
                "footprint_margin_px": 10000,
                "min_inlier_coverage_ratio": 0.0,
            }
        )
        candidate_geo = LowAltRegistrar(candidate_cfg, logger=context.logger).estimate(
            frame_path.stem,
            image,
            reference.map_features,
            reference.overview,
        )

    location_geo = geo if geo.ok else candidate_geo
    world = None
    zone = None
    if location_geo.ok and location_geo.h_low_to_bev_px is not None:
        h_frame_to_reference = np.asarray(location_geo.h_low_to_bev_px, dtype=np.float64)
        h_frame_to_world = h_reference_to_world @ h_frame_to_reference
        location_geo.h_low_to_world_cm = matrix_to_list(h_frame_to_world)
        h, w = image.shape[:2]
        world = transform_point(h_frame_to_world, (w / 2.0, h / 2.0))
        zone = context.zone_mapper.point_to_zone(*world)
    item = RegistrationRun(reference, frame_path, raw, image, geo, world if geo.ok else None, zone if geo.ok else None)
    return item, candidate_geo, world, zone


def run(args: argparse.Namespace) -> int:
    context = create_context("video_sift_experiment", args.config, args.out)
    reference, h_reference_to_world = _build_experiment_reference(context, args.overview)
    reference_zones = _overlay_world_zones(
        reference.image,
        context.config["field_map"],
        np.linalg.inv(h_reference_to_world),
    )
    save(context.out_dir / "00_overview_110_bev_zones.jpg", reference_zones)

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"failed to open video: {args.video}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if frame_count < args.count:
        raise ValueError(f"video has only {frame_count} frames, requested {args.count}")

    indices = sorted(random.Random(args.seed).sample(range(frame_count), args.count))
    frames_dir = context.out_dir / "frames"
    comparisons_dir = context.out_dir / "comparisons"
    frames_dir.mkdir(parents=True, exist_ok=True)
    comparisons_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for order, frame_index in enumerate(indices, start=1):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"failed to decode frame {frame_index}")
        frame_path = frames_dir / f"{order:02d}_frame_{frame_index:04d}.jpg"
        save(frame_path, frame)

        item, candidate_geo, candidate_world, candidate_zone = _register_frame(
            context,
            reference,
            frame_path,
            h_reference_to_world,
        )
        matches, visual_metrics = draw_sift_matches(item.low_image, reference, context.config)
        location_geo = item.geo if item.geo.ok else candidate_geo
        if location_geo.ok and location_geo.h_low_to_bev_px is not None:
            prefix = "ACCEPTED" if item.geo.ok else "UNTRUSTED CENTER"
            location_world = item.center_world_cm if item.geo.ok else candidate_world
            location_zone = item.center_zone if item.geo.ok else candidate_zone
            label = f"{prefix} {location_zone or 'OUTSIDE'} {location_world}"
            if item.geo.ok:
                projection = draw_low_projection(
                    reference_zones,
                    location_geo.h_low_to_bev_px,
                    item.low_image.shape,
                    label,
                )
            else:
                projection = _draw_untrusted_center(
                    reference_zones,
                    location_geo.h_low_to_bev_px,
                    item.low_image.shape,
                    label,
                )
        else:
            projection = reference_zones.copy()
            cv2.putText(
                projection,
                f"REGISTRATION FAILED: {item.geo.reason}",
                (80, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 0, 255),
                3,
            )

        metrics = item.geo.debug
        record = {
            "sample_order": order,
            "frame_index": frame_index,
            "timestamp_sec": frame_index / fps,
            "frame_path": str(frame_path.resolve()),
            "ok": item.geo.ok,
            "reason": item.geo.reason,
            "center_world_cm": item.center_world_cm,
            "center_zone": item.center_zone,
            "inlier_count": item.geo.inlier_count or int(metrics.get("inlier_count", 0)),
            "inlier_ratio": item.geo.inlier_ratio or float(metrics.get("inlier_ratio", 0.0)),
            "reprojection_error": item.geo.reprojection_error or metrics.get("reprojection_error"),
            "footprint_ok": item.geo.footprint_ok or bool(metrics.get("footprint_ok", False)),
            "good_matches": visual_metrics.get("good_matches", 0),
            "visual_inliers": visual_metrics.get("visual_inliers", 0),
            "candidate_available": bool(candidate_geo.ok),
            "candidate_world_cm": candidate_world,
            "candidate_zone": candidate_zone,
            "candidate_registration": candidate_geo.to_dict(),
            "registration": item.geo.to_dict(),
        }
        comparison = _comparison(
            item.low_raw,
            matches,
            projection,
            frame_index=frame_index,
            timestamp_sec=record["timestamp_sec"],
            result=record,
        )
        comparison_path = comparisons_dir / f"{order:02d}_frame_{frame_index:04d}_sift.jpg"
        save(comparison_path, comparison)
        record["comparison_path"] = str(comparison_path.resolve())
        records.append(record)

    capture.release()
    report = {
        "video": str(args.video.resolve()),
        "overview": str(args.overview.resolve()),
        "seed": args.seed,
        "frame_count": frame_count,
        "fps": fps,
        "sampled_indices": indices,
        "success_count": sum(record["ok"] for record in records),
        "results": records,
    }
    report_path = context.out_dir / "result.json"
    atomic_write_json(report_path, report)
    print(f"success={report['success_count']}/{args.count}")
    print(f"output={context.out_dir.resolve()}")
    print(f"report={report_path.resolve()}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--overview", required=True, type=Path)
    parser.add_argument("--config", default=Path("configs/mission.yaml"), type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--count", default=10, type=int)
    parser.add_argument("--seed", default=109, type=int)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
