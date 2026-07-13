"""Generate lossless YOLO26 low-altitude UXO training images."""

from __future__ import annotations

import argparse
from pathlib import Path

from synthgen.generator import SyntheticDatasetGenerator


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate non-overlapping UXO composites on low-altitude drone backgrounds."
    )
    parser.add_argument(
        "--config",
        default="configs/low_alt_uxo.yaml",
        help="Config path. Relative paths are resolved from this generator directory.",
    )
    parser.add_argument("--count", type=int, default=None, help="Temporarily override generation.image_count.")
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate backgrounds, cutouts, masks, and config without generating images.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    generator = SyntheticDatasetGenerator(config_path, expected_task="uxo")
    report = generator.preflight()
    print(report.to_text())
    if args.preflight_only:
        return 0
    summary = generator.run(count_override=args.count)
    print(summary.to_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
