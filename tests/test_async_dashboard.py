import threading
import time
from pathlib import Path

from bda_pipeline.io.async_dashboard import AsyncDashboardDispatcher


class _BlockingDashboard:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls: list[tuple[str, bytes]] = []

    def send_json_bytes(self, filename: str, content: bytes) -> bool:
        self.started.set()
        self.release.wait(timeout=2)
        self.calls.append((filename, content))
        return True


def test_async_dispatcher_snapshots_bytes_and_prioritizes_scoring_json(tmp_path: Path):
    dashboard = _BlockingDashboard()
    dispatcher = AsyncDashboardDispatcher(dashboard)  # type: ignore[arg-type]
    blocker = tmp_path / "other.json"
    report = tmp_path / "report.json"
    crater = tmp_path / "crater_detect.json"
    blocker.write_bytes(b"blocker-v1")
    report.write_bytes(b"report-v1")
    crater.write_bytes(b"crater-v1")

    started = time.perf_counter()
    dispatcher.submit(blocker)
    assert time.perf_counter() - started < 0.2
    assert dashboard.started.wait(timeout=1)
    dispatcher.submit(report)
    dispatcher.submit(crater)
    crater.write_bytes(b"crater-v2")
    dashboard.release.set()

    assert dispatcher.flush(2)
    dispatcher.close()
    assert [name for name, _ in dashboard.calls] == [
        "other.json",
        "crater_detect.json",
        "report.json",
    ]
    assert dashboard.calls[1][1] == b"crater-v1"
