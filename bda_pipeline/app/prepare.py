"""Pre-competition preparation checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bda_pipeline.app.calibrate_camera import main as calibrate_camera_main
from bda_pipeline.calibration.camera_calibrator import find_calibration_images
from bda_pipeline.calibration.camera_profile import camera_profile_exists


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run pre-competition preparation checks.")
    parser.add_argument("--camera-name", default="dji_neo2")
    parser.add_argument("--profile", type=Path, default=Path("configs/camera/optional_profile.yaml"))
    parser.add_argument("--calibration-images", type=Path, default=Path("data/calibration/dji_neo2/raw"))
    parser.add_argument("--board-width", type=int, default=9)
    parser.add_argument("--board-height", type=int, default=6)
    parser.add_argument("--square-size-mm", type=float, default=25.0)
    parser.add_argument("--min-images", type=int, default=15)
    parser.add_argument("--force-calibration", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    image_paths = find_calibration_images(args.calibration_images) if args.calibration_images.exists() else []
    profile_exists = camera_profile_exists(args.profile)
    summary = {
        "camera_name": args.camera_name,
        "profile": str(args.profile),
        "profile_exists": profile_exists,
        "calibration_images": str(args.calibration_images),
        "calibration_image_count": len(image_paths),
        "min_images": args.min_images,
    }
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0

    if profile_exists and not args.force_calibration:
        print(json.dumps({**summary, "action": "profile_exists_skip_calibration"}, indent=2))
        return 0
    if len(image_paths) < args.min_images:
        print(json.dumps({**summary, "action": "missing_calibration_images"}, indent=2))
        return 1

    return calibrate_camera_main(
        [
            "--images",
            str(args.calibration_images),
            "--out",
            str(args.profile),
            "--camera-name",
            args.camera_name,
            "--board-width",
            str(args.board_width),
            "--board-height",
            str(args.board_height),
            "--square-size-mm",
            str(args.square_size_mm),
            "--min-images",
            str(args.min_images),
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
