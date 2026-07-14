from pathlib import Path
from unittest.mock import Mock

from bda_pipeline.pipeline.changed_sender import ChangedJsonSender


def _make_sender(tmp_path: Path, send_results: list[bool]):
    state = Mock()
    state.to_mission_result.return_value = Mock()
    builder = Mock()
    builder.build_all.return_value = {
        "uxo_count.json": {"mission_code": "TEST1234", "uxo_count": 1}
    }
    validator = Mock()
    dashboard = Mock()
    dashboard.send_json_file.side_effect = send_results
    archive = Mock()
    sender = ChangedJsonSender(
        state=state,
        builder=builder,
        validator=validator,
        dashboard=dashboard,
        outbox=tmp_path / "outbox",
        archive=archive,
    )
    return sender, dashboard


def test_failed_json_send_stays_pending_until_success(tmp_path: Path):
    sender, dashboard = _make_sender(tmp_path, [False, True])

    sender.send_changed({"uxo_count.json"})
    assert sender.pending_filenames == {"uxo_count.json"}
    assert "uxo_count.json" not in sender.last_hashes

    sender.retry_pending()
    assert sender.pending_filenames == set()
    assert "uxo_count.json" in sender.last_hashes
    assert dashboard.send_json_file.call_count == 2


def test_successful_payload_is_not_sent_again(tmp_path: Path):
    sender, dashboard = _make_sender(tmp_path, [True])

    sender.send_changed({"uxo_count.json"})
    sender.send_changed({"uxo_count.json"})

    assert dashboard.send_json_file.call_count == 1


def test_async_sender_flushes_without_blocking_state_update(tmp_path: Path):
    state = Mock()
    state.to_mission_result.return_value = Mock()
    builder = Mock()
    builder.build_all.return_value = {
        "uxo_count.json": {"mission_code": "TEST1234", "uxo_count": 1}
    }
    dashboard = Mock()
    dashboard.send_json_bytes.return_value = True
    sender = ChangedJsonSender(
        state=state,
        builder=builder,
        validator=Mock(),
        dashboard=dashboard,
        outbox=tmp_path / "outbox",
        archive=Mock(),
        async_send=True,
    )

    sender.send_changed({"uxo_count.json"})
    assert sender.flush(1)
    sender.close()

    assert dashboard.send_json_bytes.call_count == 1
    assert sender.pending_filenames == set()
    assert "uxo_count.json" in sender.last_hashes


def test_report_auto_send_is_suppressed_until_low_alt_baseline_exists(tmp_path: Path):
    state = Mock()
    state.low_alt_hazards_observed = False
    state.to_mission_result.return_value = Mock()
    builder = Mock()
    builder.build_all.return_value = {
        "facility_status.json": {"mission_code": "TEST1234", "facility_status": []},
        "report.json": {"mission_code": "TEST1234", "report": "ready"},
    }
    dashboard = Mock()
    dashboard.send_json_file.return_value = True
    sender = ChangedJsonSender(
        state=state,
        builder=builder,
        validator=Mock(),
        dashboard=dashboard,
        outbox=tmp_path / "outbox",
        archive=Mock(),
        send_report_on_change=True,
    )

    first = sender.send_changed({"facility_status.json"})
    assert [path.name for path in first] == ["facility_status.json"]

    state.low_alt_hazards_observed = True
    second = sender.send_changed({"facility_status.json"})
    assert [path.name for path in second] == ["report.json"]
