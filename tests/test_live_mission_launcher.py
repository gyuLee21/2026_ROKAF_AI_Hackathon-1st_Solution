from __future__ import annotations

import logging
from pathlib import Path

from bda_pipeline.app.live_mission import StartContext, run_staged
from bda_pipeline.core.logging_utils import log_operator, setup_logging


def _context(tmp_path: Path) -> StartContext:
    return StartContext(
        run_id="test_run",
        mission_code="ZTK6YTZL",
        start_path=tmp_path / "start.json",
        log_path=tmp_path / "pipeline.log",
        sent_at_monotonic=123.0,
    )


def test_two_confirmations_keep_start_and_runtime_strictly_separate(tmp_path):
    events: list[str] = []
    answers = iter(["", ""])

    def input_fn(prompt: str) -> str:
        events.append("confirm_1" if "1/2" in prompt else "confirm_2")
        return next(answers)

    def start_sender(config_path, mission_code):
        events.append("send_start")
        return _context(tmp_path)

    def runtime_runner(context, config_path):
        events.append("prepare_and_run")
        return 7

    result = run_staged(
        "configs/mission.yaml",
        "ZTK6YTZL",
        input_fn=input_fn,
        start_sender=start_sender,
        runtime_runner=runtime_runner,
    )

    assert result == 7
    assert events == ["confirm_1", "send_start", "confirm_2", "prepare_and_run"]


def test_cancel_before_first_confirmation_does_nothing(tmp_path):
    called: list[str] = []

    result = run_staged(
        "configs/mission.yaml",
        input_fn=lambda prompt: "q",
        start_sender=lambda *args: called.append("send"),
        runtime_runner=lambda *args: called.append("runtime"),
    )

    assert result == 0
    assert called == []


def test_cancel_after_start_does_not_prepare_runtime(tmp_path):
    called: list[str] = []
    answers = iter(["", "q"])

    def start_sender(config_path, mission_code):
        called.append("send")
        return _context(tmp_path)

    result = run_staged(
        "configs/mission.yaml",
        input_fn=lambda prompt: next(answers),
        start_sender=start_sender,
        runtime_runner=lambda *args: called.append("runtime"),
    )

    assert result == 0
    assert called == ["send"]


def test_concise_console_hides_detail_but_file_keeps_it(tmp_path, capsys):
    log_path = tmp_path / "pipeline.log"
    logger = setup_logging(log_path, concise_console=True)

    logger.info("analysis-only detail")
    log_operator(logger, "[WATCH] operator line")
    logger.warning("important warning")
    for handler in logger.handlers:
        handler.flush()

    console = capsys.readouterr().err
    detail = log_path.read_text(encoding="utf-8")
    assert "analysis-only detail" not in console
    assert "[WATCH] operator line" in console
    assert "important warning" in console
    assert "analysis-only detail" in detail
    assert "[WATCH] operator line" in detail
    assert "important warning" in detail
