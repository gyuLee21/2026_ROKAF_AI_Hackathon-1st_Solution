"""CLI for applying a camera profile to an image folder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bda_pipeline.calibration.camera_profile import load_camera_profile
from bda_pipeline.calibration.undistort import iter_image_files, undistort_image_folder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Undistort an image folder with a stored camera profile.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/undistorted/dji_neo2"))
    parser.add_argument("--profile", type=Path, default=Path("configs/camera/optional_profile.yaml"))
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    image_paths = iter_image_files(args.input, recursive=args.recursive)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "input": str(args.input),
                    "output": str(args.output),
                    "profile": str(args.profile),
                    "image_count": len(image_paths),
                    "images": [str(p) for p in image_paths],
                },
                indent=2,
            )
        )
        return 0

    profile = load_camera_profile(args.profile)
    written = undistort_image_folder(
        input_dir=args.input,
        output_dir=args.output,
        profile=profile,
        recursive=args.recursive,
        overwrite=args.overwrite,
    )
    print(f"undistorted images written: {len(written)}")
    print(f"output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

