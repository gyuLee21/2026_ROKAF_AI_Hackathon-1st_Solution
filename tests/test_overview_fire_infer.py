from pathlib import Path
import os

import pytest

from field_workbench.overview_fire_infer import select_inference_images, timing_summary


def test_select_inference_images_deduplicates_and_keeps_latest(tmp_path: Path):
    first = tmp_path / "DJI_0001.JPG"
    second = tmp_path / "nested" / "DJI_0002.JPG"
    third = tmp_path / "DJI_0003.JPG"
    second.parent.mkdir()
    for path in (first, second, third):
        path.write_bytes(b"image")
    os.utime(first, ns=(1, 1))
    os.utime(second, ns=(2, 2))
    os.utime(third, ns=(3, 3))

    selected = select_inference_images([tmp_path, first], latest=2)

    assert [path.name for path in selected] == ["DJI_0002.JPG", "DJI_0003.JPG"]


def test_select_inference_images_rejects_nonpositive_latest(tmp_path: Path):
    (tmp_path / "image.jpg").write_bytes(b"image")

    with pytest.raises(ValueError, match="positive"):
        select_inference_images([tmp_path], latest=0)


def test_timing_summary_calculates_totals_and_percentiles():
    records = [
        {"timings": {key: float(index) for key in (
            "load_sec", "preprocess_sec", "aruco_detection_sec", "registration_sec",
            "bev_warp_sec", "crop_sec", "inference_sec", "output_sec", "total_sec",
        )}}
        for index in (1, 2, 10)
    ]

    summary = timing_summary(records)

    assert summary["total_sec"]["sum"] == pytest.approx(13.0)
    assert summary["total_sec"]["mean"] == pytest.approx(13.0 / 3.0)
    assert summary["total_sec"]["p50"] == pytest.approx(2.0)
    assert summary["total_sec"]["p95"] == pytest.approx(10.0)
