import threading
import logging
from types import SimpleNamespace

from bda_pipeline.pipeline.event_pipeline import EventMissionPipeline
from bda_pipeline.reporting.async_report import AsyncReportCoordinator, ReportResult


class _BlockingGenerator:
    def __init__(self):
        self.calls: list[int] = []
        self.started = threading.Event()
        self.release = threading.Event()

    def generate_from_summary(self, summary, mission_code, fallback):
        version = int(summary["version"])
        self.calls.append(version)
        if version == 1:
            self.started.set()
            assert self.release.wait(timeout=2.0)
        return f"report-{version}"


def test_async_report_keeps_active_request_and_only_latest_pending_snapshot():
    generator = _BlockingGenerator()
    coordinator = AsyncReportCoordinator(generator)  # type: ignore[arg-type]
    coordinator.submit(1, {"version": 1}, "TEST1234", "fallback-1")
    assert generator.started.wait(timeout=1.0)

    coordinator.submit(2, {"version": 2}, "TEST1234", "fallback-2")
    coordinator.submit(3, {"version": 3}, "TEST1234", "fallback-3")
    generator.release.set()

    assert coordinator.flush(2.0)
    results = coordinator.poll_results()
    assert [result.version for result in results] == [1, 3]
    assert [result.report for result in results] == ["report-1", "report-3"]
    assert generator.calls == [1, 3]
    assert coordinator.close()


class _FailingGenerator:
    def generate_from_summary(self, summary, mission_code, fallback):
        raise RuntimeError("network down")


def test_async_report_returns_valid_fallback_on_unexpected_failure():
    coordinator = AsyncReportCoordinator(_FailingGenerator())  # type: ignore[arg-type]
    coordinator.submit(1, {"version": 1}, "TEST1234", "validated fallback")

    assert coordinator.flush(1.0)
    result = coordinator.poll_results()[0]
    assert result.report == "validated fallback"
    assert result.error == "network down"
    assert coordinator.close()


def test_pipeline_discards_stale_gemini_result_and_applies_latest_only():
    pipeline = object.__new__(EventMissionPipeline)
    pipeline.report_coordinator = SimpleNamespace(
        poll_results=lambda: [
            ReportResult(1, "stale-report"),
            ReportResult(2, "latest-report"),
        ]
    )
    pipeline._latest_report_requested = 2
    pipeline.state = SimpleNamespace(report_text="validated-fallback")
    sent: list[set[str]] = []
    pipeline.changed_sender = SimpleNamespace(send_changed=lambda value: sent.append(set(value)))
    pipeline.logger = logging.getLogger("test_async_report_pipeline")

    applied = pipeline._drain_report_results()

    assert applied == 1
    assert pipeline.state.report_text == "latest-report"
    assert sent == [{"report.json"}]
