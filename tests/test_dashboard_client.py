from pathlib import Path
from unittest.mock import Mock, patch

from bda_pipeline.io.dashboard_client import DashboardClient
from bda_pipeline.io.json_store import atomic_write_json


def test_dashboard_client_dry_run_does_not_post(tmp_path: Path):
    path = atomic_write_json(tmp_path / "start.json", {"mission_code": "TEST1234"})
    client = DashboardClient("http://example.test/dashboard_json", dry_run=True)
    with patch("bda_pipeline.io.dashboard_client.requests.post") as post:
        assert client.send_json_file(path) is True
        post.assert_not_called()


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

