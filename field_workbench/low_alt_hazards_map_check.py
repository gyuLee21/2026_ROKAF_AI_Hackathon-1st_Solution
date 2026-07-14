"""저고도 통합 hazard SAHI 탐지 좌표를 전체 map에 보내는 독립 점검.

입력 경로:
- ``--overview``: ArUco 4개가 보이는 고고도 기준 사진.
- ``--low-alt``: 불발탄 또는 폭파구가 포함된 실제 저고도 사진.
- ``--config``: low_alt_hazards weight, SAHI tile/overlap, camera profile, field map 설정.

출력 경로:
- ``01_low_alt_hazards_detections.jpg``: 저고도 bbox와 변환 좌표/zone.
- ``02_hazard_points_on_full_map.jpg``: 전체 BEV에서 UXO/폭파구 위치.
- ``result.json``: raw bbox, world 좌표, 반환 zone, accept/reject 이유와 SAHI 설정.

확인 목적:
- 통합 저고도 모델이 실제 SAHI 방식으로 실행되는지, bbox 중심이 전체 map 좌표로
  올바르게 변환되고 RW/TW 구역만 최종 허용되는지 확인한다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from bda_pipeline.detectors.factory import make_low_alt_hazards_detector
from bda_pipeline.vision.map_geometry import transform_point
from field_workbench.common import build_reference_map, create_context, save_result
from field_workbench.registration_check import register_low_image
from field_workbench.visualization import overlay_zones, save


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "low-alt-hazards-map-check",
        help="run combined low-altitude SAHI and draw mapped detections on the full BEV",
    )
    parser.add_argument("--overview", required=True, type=Path)
    parser.add_argument("--low-alt", required=True, type=Path)
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--out", type=Path)
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    import cv2

    context = create_context("low_alt_hazards_map_check", args.config, args.out)
    reference = build_reference_map(context, args.overview)
    registration = register_low_image(context, reference, args.low_alt)
    if not registration.geo.ok or registration.geo.h_low_to_world_cm is None:
        report = save_result(
            context,
            {
                "ok": False,
                "failure_stage": "registration",
                "registration": registration.geo.to_dict(),
                "note": "Low-altitude hazards model was not run because position registration failed.",
            },
        )
        print(f"FAILED registration={registration.geo.reason}; low-altitude inference skipped")
        print(f"report: {report}")
        return 1

    detector = make_low_alt_hazards_detector(context.config, context.logger)
    raw_detections = detector.predict_raw(registration.low_image, registration.low_path.name)
    low_canvas = registration.low_image.copy()
    map_canvas = overlay_zones(
        reference.bev,
        context.config["field_map"],
        reference.overview.scale_px_per_cm,
    )
    mapped = []
    for detection in raw_detections:
        x1, y1, x2, y2 = detection.bbox_xyxy
        center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        world = transform_point(registration.geo.h_low_to_world_cm, center)
        zone = context.zone_mapper.point_to_zone(*world)
        accepted = zone is not None and zone.startswith(("RW-", "TW-"))
        reason = None if accepted else "outside_RW_TW"
        color = (0, 220, 0) if accepted else (0, 0, 255)
        cv2.rectangle(low_canvas, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
        label = f"{detection.label} {detection.confidence:.2f} {zone or 'OUTSIDE'}"
        cv2.putText(low_canvas, label, (int(x1), max(int(y1) - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        map_point = (
            int(round(world[0] * reference.overview.scale_px_per_cm)),
            int(round(world[1] * reference.overview.scale_px_per_cm)),
        )
        cv2.circle(map_canvas, map_point, 13, color, -1)
        cv2.putText(map_canvas, label, (map_point[0] + 12, map_point[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        mapped.append(
            {
                "label": detection.label,
                "confidence": detection.confidence,
                "bbox_xyxy": detection.bbox_xyxy,
                "center_low_px": center,
                "center_world_cm": world,
                "zone": zone,
                "accepted": accepted,
                "reject_reason": reason,
                "metadata": detection.metadata,
            }
        )
    low_path = save(context.out_dir / "01_low_alt_hazards_detections.jpg", low_canvas)
    map_path = save(context.out_dir / "02_hazard_points_on_full_map.jpg", map_canvas)
    sahi = context.config.get("event_pipeline", {}).get("sahi_low_alt_hazards", {})
    report = save_result(
        context,
        {
            "ok": True,
            "overview": str(reference.source_path),
            "low_alt": str(registration.low_path),
            "registration": registration.geo.to_dict(),
            "inference_strategy": {
                "mode": "sahi",
                "slice_width": sahi.get("slice_width", 1024),
                "slice_height": sahi.get("slice_height", 1024),
                "overlap_width_ratio": sahi.get("overlap_width_ratio", 0.2),
                "overlap_height_ratio": sahi.get("overlap_height_ratio", 0.2),
                "batch_size": sahi.get("batch_size", 1),
            },
            "raw_detection_count": len(raw_detections),
            "accepted_detection_count": sum(bool(item["accepted"]) for item in mapped),
            "detections": mapped,
            "artifacts": {"low_alt_detections": str(low_path), "full_map_points": str(map_path)},
        },
    )
    print(f"SAHI detections={len(mapped)} accepted={sum(bool(item['accepted']) for item in mapped)}")
    print(f"map: {map_path}")
    print(f"report: {report}")
    return 0
