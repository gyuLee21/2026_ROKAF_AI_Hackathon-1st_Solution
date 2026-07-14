"""CLI for venue overview-fire recall validation."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from bda_pipeline.core.config_loader import load_all_configs
from bda_pipeline.core.time_utils import timestamp_for_path
from bda_pipeline.diagnostics.overview_fire_validation import OverviewFireValidator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate overview fire recall with mission-equivalent preprocessing"
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--min-recall", type=float, default=0.99)
    parser.add_argument("--min-precision", type=float, default=0.95)
    parser.add_argument("--max-uncertain-rate", type=float, default=0.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_all_configs(args.config)
    config.setdefault("pipeline", {})["dummy_if_model_missing"] = False
    out_dir = args.out or Path("runs/fire_validation") / timestamp_for_path()
    logger = logging.getLogger("bda_pipeline.overview_fire_validation")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        report = OverviewFireValidator(config, out_dir, logger).run(
            args.manifest,
            min_recall=args.min_recall,
            min_precision=args.min_precision,
            max_uncertain_rate=args.max_uncertain_rate,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"fire validation configuration error: {exc}")
        return 2
    print(
        "fire validation "
        f"recall={report['recall']:.4f} precision={report['precision']:.4f} "
        f"passed={report['passed']} report={out_dir / 'fire_validation.json'}"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
