"""Two-confirmation operator launcher for a live BDA mission."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class StartContext:
    run_id: str
    mission_code: str
    start_path: Path
    log_path: Path
    sent_at_monotonic: float


def _confirm(prompt: str, input_fn: Callable[[str], str]) -> bool:
    while True:
        answer = input_fn(prompt).strip().lower()
        if answer in {"", "y", "yes", "c", "confirm"}:
            return True
        if answer in {"q", "quit", "n", "no"}:
            return False
        print("Enter=confirm, Q=cancel")


def send_start_only(
    config_path: str | Path,
    mission_code_override: str | None = None,
    run_id: str | None = None,
) -> StartContext:
    """Load only start-send dependencies; no pipeline/model/watcher is created."""
    from bda_pipeline.core.config_loader import load_config
    from bda_pipeline.core.logging_utils import log_operator, setup_logging
    from bda_pipeline.io.dashboard_client import DashboardClient, resolve_dashboard_json_url
    from bda_pipeline.io.json_store import atomic_write_json
    from bda_pipeline.reporting.schema_validator import SchemaValidator

    config = load_config(config_path)
    mission_code = str(mission_code_override or config["mission"]["mission_code"])
    current_run_id = run_id or datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    run_root = Path(config["paths"]["runs"]) / current_run_id
    log_path = run_root / "logs" / "pipeline.log"
    logger = setup_logging(log_path, concise_console=True)
    logger.info("staged launcher first confirmation accepted")

    payload = {"mission_code": mission_code}
    validator = SchemaValidator(Path(config.get("schema_dir", "configs/schemas")))
    validator.validate_payload("start.json", payload)
    start_path = atomic_write_json(Path(config["paths"]["ai_outbox"]) / "start.json", payload)

    server_cfg = config["server"]
    dashboard = DashboardClient(
        url=resolve_dashboard_json_url(server_cfg["dashboard_json_url"], mission_code),
        timeout_sec=int(server_cfg.get("timeout_sec", 10)),
        retry_count=int(server_cfg.get("retry_count", 3)),
        retry_sleep_sec=float(server_cfg.get("retry_sleep_sec", 1)),
        multipart_field=str(server_cfg.get("multipart_field", "file")),
        dry_run=False,
        sent_dir=Path(config["paths"]["sent"]),
        failed_dir=Path(config["paths"]["failed"]),
        logger=logger,
    )
    start_send_ok = dashboard.send_json_file(start_path)
    if not start_send_ok:
        logger.warning(
            "[SEND] start.json was not accepted; continuing because dashboard availability "
            "must not block local mission processing"
        )

    archive_json = run_root / "json"
    archive_json.mkdir(parents=True, exist_ok=True)
    shutil.copy2(start_path, archive_json / start_path.name)
    sent_at = time.monotonic()
    log_operator(
        logger,
        "[READY 1/2] start.json %s | mission=%s",
        "sent" if start_send_ok else "send failed; continuing",
        mission_code,
    )
    return StartContext(
        run_id=current_run_id,
        mission_code=mission_code,
        start_path=start_path,
        log_path=log_path,
        sent_at_monotonic=sent_at,
    )


def run_runtime(context: StartContext, config_path: str | Path) -> int:
    """Import and start the heavy mission runtime only after confirmation two."""
    from bda_pipeline.app.run_mission import build_parser, run_pipeline

    args = build_parser().parse_args(
        [
            "--config",
            str(config_path),
            "--mission-code",
            context.mission_code,
            "--event-mode",
            "--source",
            "local",
            "--watch",
            "--send",
            "--validate",
            "--use-gemini",
            "--start-already-sent",
            "--start-sent-monotonic",
            str(context.sent_at_monotonic),
            "--run-id",
            context.run_id,
            "--concise-console",
        ]
    )
    return run_pipeline(args)


def run_staged(
    config_path: str | Path,
    mission_code: str | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    start_sender: Callable[..., StartContext] = send_start_only,
    runtime_runner: Callable[[StartContext, str | Path], int] = run_runtime,
) -> int:
    print("=" * 64)
    print(" BDA LIVE MISSION - TWO STEP START")
    print(" Step 1 sends start.json only. No models or watcher are prepared.")
    print(" Step 2 prepares models and starts watching for new images.")
    print("=" * 64)
    if not _confirm("[WAIT 1/2] Press Enter to send start.json only (Q cancels): ", input_fn):
        print("[STOP] canceled before start.json")
        return 0

    context = start_sender(config_path, mission_code)
    if not _confirm("[WAIT 2/2] Press Enter to prepare models and watch images (Q stops): ", input_fn):
        print("[STOP] start.json was sent; runtime was not prepared")
        return 0

    print("[READY 2/2] confirmation accepted; starting runtime")
    return runtime_runner(context, config_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch a live mission with two operator confirmations.")
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--mission-code", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_staged(args.config, args.mission_code)
    except KeyboardInterrupt:
        print("\n[STOP] interrupted by operator")
        return 130
    except Exception as exc:
        logger = logging.getLogger("bda_pipeline")
        if logger.handlers:
            logger.exception("live mission failed: %s", exc)
        else:
            print(f"[ERROR] live mission failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
