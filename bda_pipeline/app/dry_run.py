"""Dry-run entrypoint."""

from __future__ import annotations

import argparse

from bda_pipeline.app.run_mission import main as run_mission_main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the BDA dummy pipeline.")
    parser.add_argument("--mission-code", default="TEST1234")
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--debug", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    forwarded = [
        "--mission-code",
        args.mission_code,
        "--config",
        args.config,
        "--source",
        "local",
        "--batch-mode",
        "--no-watch",
        "--max-images",
        "0",
        "--dry-run",
        "--skip-gemini",
        "--allow-dummy-models",
    ]
    if args.debug:
        forwarded.append("--debug")
    return run_mission_main(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
