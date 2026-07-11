import json
from pathlib import Path

from bda_pipeline.app.prepare import main as prepare_main
from bda_pipeline.app.undistort_images import main as undistort_images_main


def test_prepare_dry_run_reports_missing_profile(tmp_path, capsys):
    image_dir = tmp_path / "calibration"
    image_dir.mkdir()
    profile = tmp_path / "profile.yaml"

    exit_code = prepare_main(
        [
            "--profile",
            str(profile),
            "--calibration-images",
            str(image_dir),
            "--dry-run",
        ]
    )
    output = capsys.readouterr().out

    assert exit_code == 0
    assert '"profile_exists": false' in output
    assert '"calibration_image_count": 0' in output


def test_prepare_returns_failure_when_profile_missing_and_no_images(tmp_path, capsys):
    image_dir = tmp_path / "calibration"
    image_dir.mkdir()
    profile = tmp_path / "profile.yaml"

    exit_code = prepare_main(["--profile", str(profile), "--calibration-images", str(image_dir)])
    output = capsys.readouterr().out

    assert exit_code == 1
    assert "missing_calibration_images" in output


def test_undistort_images_dry_run_lists_images(tmp_path, capsys):
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    (input_dir / "a.jpg").write_bytes(b"not a real image")

    exit_code = undistort_images_main(["--input", str(input_dir), "--dry-run"])
    output = capsys.readouterr().out
    payload = json.loads(output)

    assert exit_code == 0
    assert payload["image_count"] == 1
    assert payload["images"] == [str(Path(input_dir / "a.jpg"))]
