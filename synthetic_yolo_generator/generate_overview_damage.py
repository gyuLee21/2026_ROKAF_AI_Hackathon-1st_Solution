"""Generate lossless YOLO26 overview-damage training images."""

from __future__ import annotations

import argparse
from pathlib import Path

from synthgen.generator import SyntheticDatasetGenerator


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate fire-at-fixed-slots and non-overlapping crater composites."
    )
    parser.add_argument(
        "--config",
        default="configs/overview_damage.yaml",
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
    generator = SyntheticDatasetGenerator(config_path, expected_task="overview_damage")
    report = generator.preflight()
    print(report.to_text())
    if args.preflight_only:
        return 0
    summary = generator.run(count_override=args.count)
    print(summary.to_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
