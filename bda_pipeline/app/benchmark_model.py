"""CLI for one-model mission-equivalent inference checks."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from bda_pipeline.core.config_loader import load_all_configs
from bda_pipeline.core.time_utils import timestamp_for_path
from bda_pipeline.diagnostics.model_benchmark import ModelBenchmark, collect_images


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark one detector with mission preprocessing")
    parser.add_argument(
        "--task",
        required=True,
        choices=[
            "overview_fire",
            "low_alt_hazards",
            "facility_building",
            "facility_condition",
            "facility_closeup",
        ],
    )
    parser.add_argument("--images", required=True, type=Path, help="Image file or directory")
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--out", type=Path, help="Output directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    images = collect_images(args.images)
    if not images:
        print(f"no supported images found: {args.images}")
        return 2
    config = load_all_configs(args.config)
    config.setdefault("pipeline", {})["dummy_if_model_missing"] = False
    out_dir = args.out or Path("runs/model_benchmarks") / f"{timestamp_for_path()}_{args.task}"
    logger = logging.getLogger("bda_pipeline.model_benchmark")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = ModelBenchmark(config, args.task, out_dir, logger).run(images)
    print(f"benchmark report: {out_dir / 'benchmark.json'}")
    return 0 if report["success_count"] == report["image_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
