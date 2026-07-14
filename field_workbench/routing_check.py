"""촬영 순서에 따른 라우팅을 모델 없이 독립 점검.

입력 경로:
- ``--overview``: 최초 기준 map 고고도 사진.
- ``--manifest``: 순서대로 처리할 사진과 선택적 ``expected_route``가 있는 YAML.
  사진 상대경로는 manifest 파일이 있는 폴더를 기준으로 한다.

출력 경로:
- ``annotated/NNN_<사진>.jpg``에 실제 route와 zone을 표시한다.
- ``result.json``에 순서, pending facility 상태, SIFT 결과, 기대/실제 route를 저장한다.

확인 목적:
- overview 우선, FA 위치 확인 후 다음 비-overview close-up 소비, RW/TW UXO,
  정합 실패/map 밖 무시가 실제 촬영 순서에서 올바르게 선택되는지 확인한다.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.pipeline.image_router import ImageRoute, ImageRouter
from field_workbench.common import build_reference_map, create_context, load_processed_image, make_aruco_estimator, make_overview_builder, save_result
from field_workbench.registration_check import register_low_image
from field_workbench.visualization import annotate_aruco, save


VALID_EXPECTED_ROUTES = {
    "overview",
    "facility_position",
    "facility_closeup",
    "low_alt_hazards",
    "ignored_geo_failure",
    "ignored_outside",
}


def register(subparsers) -> None:
    parser = subparsers.add_parser("routing-check", help="simulate ordered routing without running any detector")
    parser.add_argument("--overview", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--out", type=Path)
    parser.set_defaults(handler=run)


def _load_entries(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"routing manifest not found: {path}")
    data = load_yaml(path)
    entries = data.get("images")
    if not isinstance(entries, list) or not entries:
        raise ValueError("routing manifest must contain a non-empty images list")
    normalized = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not str(entry.get("image", "")).strip():
            raise ValueError(f"routing images[{index}] requires image path")
        expected = entry.get("expected_route")
        if expected is not None and str(expected) not in VALID_EXPECTED_ROUTES:
            raise ValueError(f"unsupported expected_route at images[{index}]: {expected}")
        image = Path(str(entry["image"]))
        if not image.is_absolute():
            image = path.parent / image
        normalized.append({"image": image.resolve(), "expected_route": expected})
    return normalized


def _annotate_route(image, route: str, zone: str | None, pending_before: bool, pending_after: bool):
    import cv2

    canvas = image.copy()
    text = f"route={route} zone={zone or '-'} pending={pending_before}->{pending_after}"
    cv2.rectangle(canvas, (0, 0), (min(canvas.shape[1], 1200), 52), (255, 255, 255), -1)
    cv2.putText(canvas, text, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return canvas


def run(args: argparse.Namespace) -> int:
    context = create_context("routing_check", args.config, args.out)
    reference = build_reference_map(context, args.overview)
    entries = _load_entries(args.manifest)
    estimator = make_aruco_estimator(context)
    overview_builder = make_overview_builder(context)
    router = ImageRouter()
    pending = False
    trace = []
    all_expected_match = True
    annotated_dir = context.out_dir / "annotated"
    for index, entry in enumerate(entries, start=1):
        path: Path = entry["image"]
        _, image = load_processed_image(context, path)
        markers = estimator.detect_markers(image)
        is_overview = overview_builder.is_overview(markers)
        pending_before = pending
        first_route = router.route(is_overview=is_overview, facility_closeup_pending=pending)
        zone = None
        registration = None
        if first_route is ImageRoute.OVERVIEW:
            actual = "overview"
            view = annotate_aruco(image, markers, overview_builder.expected_aruco_ids)
        elif first_route is ImageRoute.FACILITY_CLOSEUP:
            actual = "facility_closeup"
            pending = False
            view = image
        else:
            item = register_low_image(context, reference, path)
            registration = item.geo.to_dict()
            zone = item.center_zone
            if not item.geo.ok:
                actual = "ignored_geo_failure"
            elif zone and zone.startswith("FA-"):
                actual = "facility_position"
                pending = True
            elif zone and zone.startswith(("RW-", "TW-")):
                actual = "low_alt_hazards"
            else:
                actual = "ignored_outside"
            view = image
        expected = entry.get("expected_route")
        matches = expected is None or str(expected) == actual
        all_expected_match = all_expected_match and matches
        annotated = _annotate_route(view, actual, zone, pending_before, pending)
        annotated_path = save(annotated_dir / f"{index:03d}_{path.stem}.jpg", annotated)
        trace.append(
            {
                "index": index,
                "image": str(path),
                "expected_route": expected,
                "actual_route": actual,
                "matches_expected": matches,
                "detected_marker_ids": sorted(marker.marker_id for marker in markers),
                "center_zone": zone,
                "pending_before": pending_before,
                "pending_after": pending,
                "registration": registration,
                "annotated": str(annotated_path),
            }
        )
    report = save_result(
        context,
        {
            "ok": all_expected_match,
            "reference_overview": str(reference.source_path),
            "manifest": str(Path(args.manifest).resolve()),
            "detectors_executed": False,
            "routes": trace,
            "mismatch_count": sum(not item["matches_expected"] for item in trace),
        },
    )
    print(f"routing images={len(trace)} mismatches={sum(not item['matches_expected'] for item in trace)}")
    print(f"annotated: {annotated_dir}")
    print(f"report: {report}")
    return 0 if all_expected_match else 1
