"""CLI for checkerboard camera calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bda_pipeline.calibration.camera_calibrator import (
    calibrate_checkerboard_camera,
    find_calibration_images,
)
from bda_pipeline.calibration.camera_profile import save_camera_profile


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calibrate a camera profile from checkerboard images.")
    parser.add_argument("--images", type=Path, default=Path("data/calibration/dji_neo2/raw"))
    parser.add_argument("--out", type=Path, default=Path("configs/camera/optional_profile.yaml"))
    parser.add_argument("--camera-name", default="dji_neo2")
    parser.add_argument("--board-width", type=int, default=9, help="Checkerboard inner corner count along width.")
    parser.add_argument("--board-height", type=int, default=6, help="Checkerboard inner corner count along height.")
    parser.add_argument("--square-size-mm", type=float, default=25.0)
    parser.add_argument("--min-images", type=int, default=15)
    parser.add_argument("--debug-dir", type=Path, default=Path("data/calibration/dji_neo2/debug"))
    parser.add_argument("--report-dir", type=Path, default=Path("data/calibration/dji_neo2/reports"))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    image_paths = find_calibration_images(args.images)
    if args.dry_run:
        print(json.dumps({"image_count": len(image_paths), "images": [str(p) for p in image_paths]}, indent=2))
        return 0

    profile = calibrate_checkerboard_camera(
        image_paths=image_paths,
        camera_name=args.camera_name,
        board_width=args.board_width,
        board_height=args.board_height,
        square_size_mm=args.square_size_mm,
        min_images=args.min_images,
        debug_dir=args.debug_dir,
    )
    save_camera_profile(profile, args.out)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_dir / f"{args.camera_name}_calibration_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(profile.to_dict(), f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"camera profile written: {args.out}")
    print(f"calibration report written: {report_path}")
    print(f"reprojection_error: {profile.reprojection_error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
