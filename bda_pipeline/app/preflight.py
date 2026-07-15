"""Competition readiness preflight CLI."""

from __future__ import annotations

import argparse
import json

from bda_pipeline.core.config_loader import load_all_configs
from bda_pipeline.core.runtime_preflight import run_preflight


def _load_dotenv() -> None:
    """Load the same repository-local environment used by the mission runner."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        return


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate configuration, JSON contracts, models, native libraries, and CUDA."
    )
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--mission-code", help="Override the assigned eight-character mission code.")
    parser.add_argument(
        "--check-server-tcp",
        action="store_true",
        help="Open a TCP connection to the configured dashboard host without sending JSON.",
    )
    parser.add_argument("--skip-gemini", action="store_true")
    parser.add_argument("--json", action="store_true", help="Print a machine-readable report.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _load_dotenv()
    config = load_all_configs(args.config)
    if args.mission_code:
        config.setdefault("mission", {})["mission_code"] = args.mission_code
    gemini_enabled = bool(config.get("gemini", {}).get("enabled", False)) and not args.skip_gemini
    report = run_preflight(
        config,
        operational=True,
        check_models=True,
        check_environment=True,
        require_gemini=gemini_enabled,
        check_server_tcp=args.check_server_tcp,
    )
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        for check in report.checks:
            print(f"[OK] {check}")
        for warning in report.warnings:
            print(f"[WARN] {warning}")
        for error in report.errors:
            print(f"[FAIL] {error}")
        print("\nPreflight passed." if report.ok else "\nPreflight failed. Do not send start.json.")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
