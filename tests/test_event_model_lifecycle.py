import logging
from types import SimpleNamespace

from bda_pipeline.pipeline.event_pipeline import EventMissionPipeline


class _Sender:
    pending_filenames: set[str] = set()

    def __init__(self):
        self.start_calls = 0

    def send_start_once(self):
        self.start_calls += 1
        return []

    def send_changed(self, filenames):
        return []

    def retry_pending(self):
        return []

    def flush(self, timeout_sec):
        return True

    def close(self):
        return None

    def upload_status(self, flushed):
        return {"flushed": flushed}


def test_offline_event_rehearsal_preloads_real_models(tmp_path):
    pipeline = object.__new__(EventMissionPipeline)
    pipeline.dry_run = True
    pipeline.config = {
        "pipeline": {"dummy_if_model_missing": False},
        "execution": {"mission_duration_sec": 0},
        "server": {"async_flush_timeout_sec": 0},
    }
    pipeline.changed_sender = _Sender()
    pipeline.state = SimpleNamespace(
        map_state=None,
        low_alt_hazards_observed=False,
        warnings=[],
        has_valid_map=lambda: False,
        to_mission_result=lambda: SimpleNamespace(to_dict=lambda: {}),
    )
    pipeline.archive = SimpleNamespace(
        root=tmp_path,
        save_json=lambda *args: None,
    )
    pipeline.timings = {}
    pipeline.processed_count = 0
    pipeline.logger = logging.getLogger("test_offline_preload")
    calls: list[str] = []
    pipeline._preload_models = lambda: calls.append("preload")
    pipeline._collect_once = lambda *args: []

    assert pipeline.run("local", max_images=0, latest_only=False, watch=False) == 1
    assert calls == ["preload"]


def test_explicit_dummy_event_rehearsal_skips_model_preload(tmp_path):
    pipeline = object.__new__(EventMissionPipeline)
    pipeline.dry_run = True
    pipeline.config = {
        "pipeline": {"dummy_if_model_missing": True},
        "execution": {"mission_duration_sec": 0},
        "server": {"async_flush_timeout_sec": 0},
    }
    pipeline.changed_sender = _Sender()
    pipeline.state = SimpleNamespace(
        map_state=None,
        low_alt_hazards_observed=False,
        warnings=[],
        has_valid_map=lambda: False,
        to_mission_result=lambda: SimpleNamespace(to_dict=lambda: {}),
    )
    pipeline.archive = SimpleNamespace(root=tmp_path, save_json=lambda *args: None)
    pipeline.timings = {}
    pipeline.processed_count = 0
    pipeline.logger = logging.getLogger("test_dummy_preload")
    calls: list[str] = []
    pipeline._preload_models = lambda: calls.append("preload")
    pipeline._collect_once = lambda *args: []

    assert pipeline.run("local", max_images=0, latest_only=False, watch=False) == 1
    assert calls == []


def test_staged_runtime_does_not_send_start_again(tmp_path):
    pipeline = object.__new__(EventMissionPipeline)
    pipeline.dry_run = True
    pipeline.config = {
        "pipeline": {"dummy_if_model_missing": True},
        "execution": {"mission_duration_sec": 0},
        "server": {"async_flush_timeout_sec": 0},
    }
    sender = _Sender()
    pipeline.changed_sender = sender
    pipeline.state = SimpleNamespace(
        map_state=None,
        low_alt_hazards_observed=False,
        warnings=[],
        has_valid_map=lambda: False,
        to_mission_result=lambda: SimpleNamespace(to_dict=lambda: {}),
    )
    pipeline.archive = SimpleNamespace(root=tmp_path, save_json=lambda *args: None)
    pipeline.timings = {}
    pipeline.processed_count = 0
    pipeline.logger = logging.getLogger("test_staged_start")
    pipeline._collect_once = lambda *args: []

    assert pipeline.run(
        "local",
        max_images=0,
        latest_only=False,
        watch=False,
        start_already_sent=True,
        mission_clock_started=123.0,
    ) == 1
    assert sender.start_calls == 0
