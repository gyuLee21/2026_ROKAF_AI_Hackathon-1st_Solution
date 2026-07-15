from pathlib import Path
from unittest.mock import Mock, patch

import json
import logging

from bda_pipeline.io.dashboard_client import DashboardClient, resolve_dashboard_json_url
from bda_pipeline.io.json_store import atomic_write_json


def test_dashboard_url_resolves_official_mission_path():
    assert resolve_dashboard_json_url(
        "http://192.168.250.2:8080/{mission_code}",
        "ZTK6YTZL",
    ) == "http://192.168.250.2:8080/ZTK6YTZL"
    assert resolve_dashboard_json_url(
        "http://192.168.250.2:8080/<MISSION_CODE>",
        "ZTK6YTZL",
    ) == "http://192.168.250.2:8080/ZTK6YTZL"


def test_dashboard_client_dry_run_does_not_post(tmp_path: Path):
    path = atomic_write_json(tmp_path / "start.json", {"mission_code": "TEST1234"})
    client = DashboardClient("http://example.test/dashboard_json", dry_run=True)
    with patch("bda_pipeline.io.dashboard_client.requests.post") as post:
        assert client.send_json_file(path) is True
        post.assert_not_called()


def test_dashboard_client_dry_run_does_not_mark_payload_as_sent(tmp_path: Path):
    path = atomic_write_json(tmp_path / "start.json", {"mission_code": "TEST1234"})
    sent_dir = tmp_path / "sent"
    client = DashboardClient(
        "http://example.test/dashboard_json",
        dry_run=True,
        sent_dir=sent_dir,
    )

    assert client.send_json_file(path) is True
    assert not (sent_dir / "start.json").exists()


def test_dashboard_client_posts_multipart(tmp_path: Path):
    path = atomic_write_json(tmp_path / "start.json", {"mission_code": "TEST1234"})
    response = Mock()
    response.status_code = 200
    response.raise_for_status.return_value = None
    client = DashboardClient("http://example.test/dashboard_json", dry_run=False, retry_count=1)

    with patch("bda_pipeline.io.dashboard_client.requests.post", return_value=response) as post:
        assert client.send_json_file(path) is True
        _, kwargs = post.call_args
        assert kwargs["timeout"] == 10
        assert "file" in kwargs["files"]
        assert kwargs["files"]["file"][0] == "start.json"
        assert kwargs["files"]["file"][2] == "application/json"


def test_dashboard_client_uses_configured_multipart_field(tmp_path: Path):
    path = atomic_write_json(tmp_path / "start.json", {"mission_code": "TEST1234"})
    response = Mock(status_code=200, text="ok")
    response.raise_for_status.return_value = None
    client = DashboardClient(
        "http://example.test/dashboard_json",
        dry_run=False,
        retry_count=1,
        multipart_field="payload",
    )

    with patch("bda_pipeline.io.dashboard_client.requests.post", return_value=response) as post:
        assert client.send_json_file(path) is True
        assert "payload" in post.call_args.kwargs["files"]


def test_dashboard_client_retries_failure(tmp_path: Path):
    path = atomic_write_json(tmp_path / "start.json", {"mission_code": "TEST1234"})
    client = DashboardClient(
        "http://example.test/dashboard_json",
        dry_run=False,
        retry_count=2,
        retry_sleep_sec=0,
    )
    with patch("bda_pipeline.io.dashboard_client.requests.post", side_effect=RuntimeError("boom")) as post:
        assert client.send_json_file(path) is False
        assert post.call_count == 2


def test_dashboard_client_rejects_http_200_ignored_response(tmp_path: Path, caplog):
    path = atomic_write_json(tmp_path / "start.json", {"mission_code": "TEST1234"})
    sent_dir = tmp_path / "sent"
    failed_dir = tmp_path / "failed"
    response = Mock(
        status_code=200,
        text=json.dumps(
            {
                "ok": True,
                "saved": {
                    "ignored": True,
                    "reason": "a different team is selected",
                },
            }
        ),
    )
    response.raise_for_status.return_value = None
    client = DashboardClient(
        "http://example.test/dashboard_json",
        dry_run=False,
        retry_count=1,
        sent_dir=sent_dir,
        failed_dir=failed_dir,
    )

    caplog.set_level(logging.INFO)
    with patch("bda_pipeline.io.dashboard_client.requests.post", return_value=response):
        assert client.send_json_file(path) is False

    assert not (sent_dir / "start.json").exists()
    assert (failed_dir / "start.json").exists()
    visible_failures = [record.message for record in caplog.records if record.levelno >= logging.WARNING]
    assert visible_failures == ["[SEND] start.json failed after 1 attempts; continuing"]


def test_dashboard_client_rejects_http_200_ok_false_response(tmp_path: Path):
    path = atomic_write_json(tmp_path / "report.json", {"mission_code": "TEST1234"})
    response = Mock(status_code=200, text=json.dumps({"ok": False, "message": "invalid report"}))
    response.raise_for_status.return_value = None
    client = DashboardClient("http://example.test/dashboard_json", dry_run=False, retry_count=1)

    with patch("bda_pipeline.io.dashboard_client.requests.post", return_value=response):
        assert client.send_json_file(path) is False
