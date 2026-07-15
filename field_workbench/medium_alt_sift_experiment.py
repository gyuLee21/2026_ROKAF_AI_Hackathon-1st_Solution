"""Test medium-altitude image registration and zone assignment by image group."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from bda_pipeline.io.json_store import atomic_write_json
from field_workbench.common import create_context
from field_workbench.registration_check import draw_sift_matches
from field_workbench.video_sift_experiment import (
    _build_experiment_reference,
    _overlay_world_zones,
    _register_frame,
)
from field_workbench.visualization import save


def _zone_polygon(field_map: dict[str, Any], zone_name: str | None):
    if zone_name is None:
        return None
    for zones in field_map.get("zones", {}).values():
        if zone_name in zones:
            return zones[zone_name]
    return None


def _draw_zone_assignment(
    reference_zones: np.ndarray,
    field_map: dict[str, Any],
    h_world_to_reference: np.ndarray,
    h_image_to_reference: list[list[float]] | None,
    image_shape: tuple[int, ...],
    world_cm: tuple[float, float] | None,
    zone: str | None,
    *,
    accepted: bool,
    reason: str | None,
) -> np.ndarray:
    canvas = reference_zones.copy()
    color = (0, 220, 0) if accepted else (255, 0, 255)
    polygon = _zone_polygon(field_map, zone)
    if polygon is not None:
        points = cv2.perspectiveTransform(
            np.float32(polygon).reshape(-1, 1, 2),
            h_world_to_reference,
        ).astype(np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [points], color)
        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0.0, canvas)
        cv2.polylines(canvas, [points], True, color, 12)

    center_px = None
    if world_cm is not None:
        center_px = cv2.perspectiveTransform(
            np.float32([[world_cm]]),
            h_world_to_reference,
        )[0, 0]
    if center_px is not None and np.isfinite(center_px).all():
        x, y = int(round(center_px[0])), int(round(center_px[1]))
        if 0 <= x < canvas.shape[1] and 0 <= y < canvas.shape[0]:
            cv2.drawMarker(canvas, (x, y), color, cv2.MARKER_CROSS, 55, 9)

    if accepted and h_image_to_reference is not None:
        h, w = image_shape[:2]
        corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(
            corners,
            np.asarray(h_image_to_reference, dtype=np.float64),
        )
        if np.isfinite(projected).all() and float(np.max(np.abs(projected))) < 1_000_000:
            cv2.polylines(canvas, [projected.astype(np.int32)], True, (0, 0, 255), 8)

    status = "ACCEPTED" if accepted else f"REJECTED: {reason}"
    label = f"{status} | zone={zone or 'OUTSIDE'} | world_cm={world_cm}"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 72), (255, 255, 255), -1)
    cv2.putText(canvas, label, (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    return canvas


def _draw_zones_on_source(
    image: np.ndarray,
    field_map: dict[str, Any],
    h_image_to_world: list[list[float]],
    center_zone: str | None,
) -> np.ndarray:
    """Project the world-zone polygons back onto the original medium-alt image."""
    canvas = image.copy()
    overlay = canvas.copy()
    h_world_to_image = np.linalg.inv(np.asarray(h_image_to_world, dtype=np.float64))
    colors = {
        "runway": (0, 255, 255),
        "taxiway_a": (255, 180, 0),
        "taxiway_b": (255, 180, 0),
        "facility": (0, 120, 255),
    }
    projected_zones: list[tuple[str, str, np.ndarray, tuple[int, int, int]]] = []
    for group, zones in field_map.get("zones", {}).items():
        color = colors.get(str(group), (255, 255, 255))
        for name, polygon in zones.items():
            projected = cv2.perspectiveTransform(
                np.float32(polygon).reshape(-1, 1, 2),
                h_world_to_image,
            )
            if not np.isfinite(projected).all() or float(np.max(np.abs(projected))) >= 1_000_000:
                continue
            points = projected.astype(np.int32)
            projected_zones.append((str(group), str(name), points, color))
            if name == center_zone:
                cv2.fillPoly(overlay, [points], (0, 220, 0))

    cv2.addWeighted(overlay, 0.20, canvas, 0.80, 0.0, canvas)
    for _, name, points, color in projected_zones:
        selected = name == center_zone
        line_color = (0, 255, 0) if selected else color
        cv2.polylines(canvas, [points], True, line_color, 9 if selected else 5)
        center = np.mean(points.reshape(-1, 2), axis=0)
        x, y = int(round(center[0])), int(round(center[1]))
        if 0 <= x < canvas.shape[1] and 30 <= y < canvas.shape[0]:
            cv2.putText(
                canvas,
                name,
                (x - 35, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                line_color,
                3,
            )

    h, w = canvas.shape[:2]
    cv2.drawMarker(canvas, (w // 2, h // 2), (0, 0, 255), cv2.MARKER_CROSS, 65, 9)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 72), (255, 255, 255), -1)
    cv2.putText(
        canvas,
        f"SIFT world zones on source image | center_zone={center_zone or 'OUTSIDE'}",
        (20, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (0, 0, 0),
        2,
    )
    return canvas


def run(args: argparse.Namespace) -> int:
    context = create_context("medium_alt_sift_experiment", args.config, args.out)
    reference, h_reference_to_world = _build_experiment_reference(context, args.overview)
    h_world_to_reference = np.linalg.inv(h_reference_to_world)
    reference_zones = _overlay_world_zones(
        reference.image,
        context.config["field_map"],
        h_world_to_reference,
    )
    save(context.out_dir / "00_reference_topview_zones.jpg", reference_zones)

    originals_dir = context.out_dir / "originals"
    matches_dir = context.out_dir / "sift_matches"
    zones_dir = context.out_dir / "zone_assignments"
    source_zones_dir = context.out_dir / "source_zone_segments"
    for directory in (originals_dir, matches_dir, zones_dir, source_zones_dir):
        directory.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for image_path in args.images:
        source = image_path.resolve()
        item, candidate_geo, candidate_world, candidate_zone = _register_frame(
            context,
            reference,
            source,
            h_reference_to_world,
        )
        matches, visual_metrics = draw_sift_matches(item.low_image, reference, context.config)
        save(originals_dir / f"{source.stem}_original.jpg", item.low_image)
        match_path = save(matches_dir / f"{source.stem}_sift_matches.jpg", matches)

        location_geo = item.geo if item.geo.ok else candidate_geo
        world = item.center_world_cm if item.geo.ok else candidate_world
        zone = item.center_zone if item.geo.ok else candidate_zone
        zone_image = _draw_zone_assignment(
            reference_zones,
            context.config["field_map"],
            h_world_to_reference,
            location_geo.h_low_to_bev_px,
            item.low_image.shape,
            world,
            zone,
            accepted=item.geo.ok,
            reason=item.geo.reason,
        )
        zone_path = save(zones_dir / f"{source.stem}_zone_assignment.jpg", zone_image)
        source_zone_path = None
        if item.geo.ok and item.geo.h_low_to_world_cm is not None:
            source_zone_image = _draw_zones_on_source(
                item.low_image,
                context.config["field_map"],
                item.geo.h_low_to_world_cm,
                item.center_zone,
            )
            source_zone_path = save(
                source_zones_dir / f"{source.stem}_source_zones.jpg",
                source_zone_image,
            )
        metrics = item.geo.debug
        records.append(
            {
                "image": str(source),
                "accepted": item.geo.ok,
                "reason": item.geo.reason,
                "center_world_cm": item.center_world_cm,
                "center_zone": item.center_zone,
                "matches": int(metrics.get("matches", 0)),
                "inlier_count": item.geo.inlier_count or int(metrics.get("inlier_count", 0)),
                "inlier_ratio": item.geo.inlier_ratio or float(metrics.get("inlier_ratio", 0.0)),
                "reprojection_error": item.geo.reprojection_error or metrics.get("reprojection_error"),
                "inlier_coverage_ratio": metrics.get("inlier_coverage_ratio"),
                "footprint_ok": item.geo.footprint_ok or bool(metrics.get("footprint_ok", False)),
                "visual_good_matches": visual_metrics.get("good_matches", 0),
                "visual_inliers": visual_metrics.get("visual_inliers", 0),
                "candidate_world_cm": candidate_world,
                "candidate_zone": candidate_zone,
                "sift_matches_image": str(match_path.resolve()),
                "zone_assignment_image": str(zone_path.resolve()),
                "source_zone_segments_image": (
                    str(source_zone_path.resolve()) if source_zone_path is not None else None
                ),
                "registration": item.geo.to_dict(),
            }
        )

    report = {
        "overview": str(args.overview.resolve()),
        "accepted_count": sum(record["accepted"] for record in records),
        "image_count": len(records),
        "results": records,
    }
    report_path = context.out_dir / "result.json"
    atomic_write_json(report_path, report)
    print(f"accepted={report['accepted_count']}/{report['image_count']}")
    for record in records:
        print(
            f"{Path(record['image']).name}: accepted={record['accepted']} "
            f"zone={record['center_zone']} world={record['center_world_cm']} "
            f"inliers={record['inlier_count']} ratio={record['inlier_ratio']:.3f} "
            f"reason={record['reason']}"
        )
    print(f"output={context.out_dir.resolve()}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--overview", required=True, type=Path)
    parser.add_argument("--images", required=True, nargs="+", type=Path)
    parser.add_argument("--config", default=Path("configs/mission.yaml"), type=Path)
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
