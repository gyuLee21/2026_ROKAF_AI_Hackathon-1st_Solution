"""고고도 기준 map과 저고도 사진의 SIFT 정합 독립 점검.

입력 경로:
- ``--overview``: ArUco 4개가 보이는 고고도 기준 사진.
- ``--low-alt``: 같은 경기장의 실제 저고도 사진.
- ``--config``: 실제 camera profile, field map, SIFT/MAGSAC threshold가 있는 YAML.

출력 경로:
- 기준 BEV, 저고도 입력, SIFT match 연결선, 전체 map footprint/중심 표시 사진.
- ``result.json``에 match/inlier/error, world 중심 좌표와 zone을 기록한다.

확인 목적:
- 저고도 사진이 전체 map의 어디에 대응되는지, 품질 threshold를 통과하는지,
  중심 좌표가 어느 RW/TW/FA 구역으로 반환되는지 명확히 확인한다.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import GeoMatchResult
from bda_pipeline.vision.low_alt_registration import LowAltRegistrar
from bda_pipeline.vision.map_geometry import transform_point
from field_workbench.common import ReferenceMap, WorkbenchContext, build_reference_map, create_context, load_processed_image, save_result
from field_workbench.visualization import draw_low_projection, overlay_zones, save


@dataclass
class RegistrationRun:
    reference: ReferenceMap
    low_path: Path
    low_raw: np.ndarray
    low_image: np.ndarray
    geo: GeoMatchResult
    center_world_cm: tuple[float, float] | None
    center_zone: str | None


def register(subparsers) -> None:
    parser = subparsers.add_parser("registration-check", help="show SIFT registration and low-alt position on full map")
    parser.add_argument("--overview", required=True, type=Path)
    parser.add_argument("--low-alt", required=True, type=Path)
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--out", type=Path)
    parser.set_defaults(handler=run)


def register_low_image(
    context: WorkbenchContext,
    reference: ReferenceMap,
    low_path: str | Path,
) -> RegistrationRun:
    path = Path(low_path).resolve()
    raw, image = load_processed_image(context, path)
    registrar = LowAltRegistrar(
        context.config.get("event_pipeline", {}).get("registration", {}),
        logger=context.logger,
    )
    geo = registrar.estimate(path.stem, image, reference.map_features, reference.overview)
    world = None
    zone = None
    if geo.ok and geo.h_low_to_world_cm is not None:
        h, w = image.shape[:2]
        world = transform_point(geo.h_low_to_world_cm, (w / 2.0, h / 2.0))
        zone = context.zone_mapper.point_to_zone(*world)
    return RegistrationRun(reference, path, raw, image, geo, world, zone)


def draw_sift_matches(low_image: np.ndarray, reference: ReferenceMap, config: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    import cv2

    cfg = config.get("event_pipeline", {}).get("registration", {})
    low_gray = cv2.cvtColor(low_image, cv2.COLOR_BGR2GRAY) if low_image.ndim == 3 else low_image
    sift = cv2.SIFT_create(nfeatures=int(cfg.get("low_sift_nfeatures", 4000)))
    low_keypoints, low_descriptors = sift.detectAndCompute(low_gray, None)
    if low_descriptors is None or not low_keypoints:
        return low_image.copy(), {"good_matches": 0, "visual_inliers": 0, "reason": "no_low_alt_features"}
    matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 50})
    raw_matches = matcher.knnMatch(low_descriptors.astype(np.float32), reference.map_features.descriptors, k=2)
    ratio = float(cfg.get("lowe_ratio", 0.75))
    good = [pair[0] for pair in raw_matches if len(pair) >= 2 and pair[0].distance < ratio * pair[1].distance]
    mask = [0] * len(good)
    if len(good) >= 4:
        src = np.float32([low_keypoints[m.queryIdx].pt for m in good]).reshape(-1, 2)
        dst = np.float32([reference.map_features.keypoints[m.trainIdx].pt for m in good]).reshape(-1, 2)
        method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        _, inlier_mask = cv2.findHomography(src, dst, method, float(cfg.get("ransac_reproj_threshold_px", 4.0)))
        if inlier_mask is not None:
            mask = [int(value) for value in inlier_mask.reshape(-1)]
    limit = min(len(good), 150)
    rendered = cv2.drawMatches(
        low_image,
        low_keypoints,
        reference.bev,
        reference.map_features.keypoints,
        good[:limit],
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(0, 0, 255),
        matchesMask=mask[:limit],
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return rendered, {"good_matches": len(good), "visual_inliers": sum(mask)}


def save_registration_artifacts(
    context: WorkbenchContext,
    item: RegistrationRun,
) -> tuple[dict[str, str], dict[str, Any]]:
    reference_zones = overlay_zones(
        item.reference.bev,
        context.config["field_map"],
        item.reference.overview.scale_px_per_cm,
    )
    reference_path = save(context.out_dir / "01_reference_bev_zones.jpg", reference_zones)
    low_path = save(context.out_dir / "02_low_alt_preprocessed.jpg", item.low_image)
    matches, visual_metrics = draw_sift_matches(item.low_image, item.reference, context.config)
    match_path = save(context.out_dir / "03_sift_inlier_matches.jpg", matches)
    artifacts = {"reference_bev": str(reference_path), "low_alt": str(low_path), "sift_matches": str(match_path)}
    if item.geo.ok and item.geo.h_low_to_bev_px is not None:
        label = f"{item.center_zone or 'OUTSIDE'} {item.center_world_cm}"
        projection = draw_low_projection(reference_zones, item.geo.h_low_to_bev_px, item.low_image.shape, label)
        artifacts["map_projection"] = str(save(context.out_dir / "04_low_alt_on_full_map.jpg", projection))
    return artifacts, visual_metrics


def run(args: argparse.Namespace) -> int:
    context = create_context("registration_check", args.config, args.out)
    reference = build_reference_map(context, args.overview)
    item = register_low_image(context, reference, args.low_alt)
    artifacts, visual_metrics = save_registration_artifacts(context, item)
    report = save_result(
        context,
        {
            "ok": item.geo.ok,
            "overview": str(reference.source_path),
            "low_alt": str(item.low_path),
            "registration": item.geo.to_dict(),
            "visual_match_metrics": visual_metrics,
            "center_world_cm": item.center_world_cm,
            "center_zone": item.center_zone,
            "artifacts": artifacts,
        },
    )
    if item.geo.ok:
        print(f"PASS center_world_cm={item.center_world_cm} zone={item.center_zone}")
        print(f"map projection: {artifacts.get('map_projection')}")
    else:
        print(f"FAILED registration reason={item.geo.reason}; inspect {artifacts['sift_matches']}")
    print(f"report: {report}")
    return 0 if item.geo.ok else 1
