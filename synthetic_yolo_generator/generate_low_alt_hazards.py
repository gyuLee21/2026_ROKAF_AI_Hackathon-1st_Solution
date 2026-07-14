"""Generate lossless YOLO26 low-altitude UXO and crater training images."""

from __future__ import annotations

import argparse
from pathlib import Path

from synthgen.generator import SyntheticDatasetGenerator


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate balanced low-altitude hazard composites.")
    parser.add_argument("--config", default="configs/low_alt_hazards.yaml")
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    generator = SyntheticDatasetGenerator(config_path, expected_task="low_alt_hazards")
    print(generator.preflight().to_text())
    if args.preflight_only:
        return 0
    print(generator.run(count_override=args.count).to_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
