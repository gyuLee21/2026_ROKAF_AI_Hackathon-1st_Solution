"""고고도 사진의 ArUco 인식과 BEV 평면화 독립 점검.

입력 경로:
- ``--image data/.../overview.jpg``에 실제 고고도 사진 한 장을 넣는다.
- ``--config configs/venue.yaml``에 camera profile, ArUco ID, field map을 지정한다.

출력 경로:
- ``01_original.jpg``, ``02_preprocessed.jpg``, ``03_aruco_markers.jpg``
- ``04_bev_zones.jpg``, ``05_before_after.jpg``, ``result.json``

확인 목적:
- 예상 ArUco 4개가 올바른 ID와 위치로 잡히는지, 누락 ID가 무엇인지,
  고고도 사진이 전체 RW/TW/FA map으로 올바르게 평면화되는지 눈으로 확인한다.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from bda_pipeline.detectors.factory import make_overview_fire_classifier
from field_workbench.common import create_context, load_processed_image, make_aruco_estimator, make_overview_builder, save_result
from field_workbench.visualization import (
    annotate_aruco,
    labeled_image_grid,
    overlay_facility_rois,
    overlay_zones,
    save,
    side_by_side,
)


_GENERATED_FILES = (
    "01_original.jpg",
    "02_preprocessed.jpg",
    "03_aruco_markers.jpg",
    "04_bev_zones.jpg",
    "05_before_after.jpg",
    "06_facility_rois.jpg",
    "07_facility_crops.jpg",
    "result.json",
)

_GENERATED_DIRS = ("bev", "facility_crops")


def _clear_previous_outputs(out_dir: Path) -> None:
    """Remove only artifacts owned by overview-check from a prior run."""
    for name in _GENERATED_FILES:
        (out_dir / name).unlink(missing_ok=True)
    for dirname in _GENERATED_DIRS:
        generated_dir = out_dir / dirname
        if generated_dir.is_symlink():
            generated_dir.unlink()
        elif generated_dir.is_dir():
            shutil.rmtree(generated_dir)


def register(subparsers) -> None:
    parser = subparsers.add_parser("overview-check", help="annotate ArUco markers and compare overview with BEV")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--out", type=Path)
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    context = create_context("overview_check", args.config, args.out)
    _clear_previous_outputs(context.out_dir)
    raw, image = load_processed_image(context, args.image)
    estimator = make_aruco_estimator(context)
    builder = make_overview_builder(context)
    markers = estimator.detect_markers(image)
    expected = builder.expected_aruco_ids
    detected = sorted(marker.marker_id for marker in markers)
    missing = sorted(set(expected) - set(detected))

    original_path = save(context.out_dir / "01_original.jpg", raw)
    preprocessed_path = save(context.out_dir / "02_preprocessed.jpg", image)
    marker_path = save(context.out_dir / "03_aruco_markers.jpg", annotate_aruco(image, markers, expected))
    valid = builder.is_overview(markers)
    payload = {
        "ok": False,
        "input": str(Path(args.image).resolve()),
        "expected_marker_ids": expected,
        "detected_marker_ids": detected,
        "missing_marker_ids": missing,
        "marker_count": len(markers),
        "map_boundary_reference": (
            "marker_outer_corners" if builder.use_marker_corners else "marker_centers"
        ),
        "artifacts": {
            "original": str(original_path),
            "preprocessed": str(preprocessed_path),
            "aruco_markers": str(marker_path),
        },
    }
    if not valid:
        payload["failure_reason"] = "expected ArUco markers were not all detected"
        report = save_result(context, payload)
        print(f"FAILED missing markers={missing}; inspect {marker_path}")
        print(f"report: {report}")
        return 1

    overview, bev = builder.build(
        image_id=Path(args.image).stem,
        image=image,
        markers=markers,
        out_dir=context.out_dir / "bev",
        map_version=1,
    )
    if overview is None or bev is None:
        raise RuntimeError("ArUco was detected but BEV creation failed")
    zone_image = overlay_zones(bev, context.config["field_map"], overview.scale_px_per_cm)
    bev_path = save(context.out_dir / "04_bev_zones.jpg", zone_image)
    compare_path = save(
        context.out_dir / "05_before_after.jpg",
        side_by_side(annotate_aruco(image, markers, expected), zone_image, "OVERVIEW + ArUco", "BEV + ZONES"),
    )
    # Construct the same classifier wrapper as the main event pipeline, then
    # use its deterministic cropper without loading or running model weights.
    fire_classifier = make_overview_fire_classifier(context.config, context.logger)
    crops = fire_classifier.cropper.extract(
        bev,
        source_overview_id=Path(args.image).stem,
        map_version=overview.map_version,
    )
    roi_path = save(
        context.out_dir / "06_facility_rois.jpg",
        overlay_facility_rois(bev, crops),
    )
    crop_dir = context.out_dir / "facility_crops"
    crop_paths = {
        crop.zone: save(crop_dir / f"{crop.zone}.jpg", crop.image)
        for crop in crops
    }
    crop_grid_path = save(
        context.out_dir / "07_facility_crops.jpg",
        labeled_image_grid([(crop.zone, crop.image) for crop in crops]),
    )
    payload.update(
        {
            "ok": True,
            "overview": overview.to_dict(),
            "reprojection_error_cm": overview.reprojection_error,
            "sharpness": overview.sharpness,
            "artifacts": {
                **payload["artifacts"],
                "bev_zones": str(bev_path),
                "before_after": str(compare_path),
                "facility_rois": str(roi_path),
                "facility_crop_grid": str(crop_grid_path),
                "facility_crops": {
                    zone: str(path) for zone, path in crop_paths.items()
                },
            },
            "facility_crop_metadata": [crop.to_dict() for crop in crops],
        }
    )
    report = save_result(context, payload)
    print(f"PASS markers={detected} reprojection_error={overview.reprojection_error}")
    print(f"compare: {compare_path}")
    print(f"report: {report}")
    return 0
