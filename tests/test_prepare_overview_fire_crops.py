import json
from pathlib import Path

import cv2
import numpy as np

from bda_pipeline.app.prepare_overview_fire_crops import OverviewFireCropDatasetPreparer
from bda_pipeline.core.config_loader import load_all_configs


def _config():
    config = load_all_configs("configs/mission.yaml")
    config["event_pipeline"]["map_scale_px_per_cm"] = 1
    config["event_pipeline"]["preprocessing"]["undistort_enabled"] = False
    return config


def _write_bev(path: Path, offset: int) -> None:
    yy, xx = np.indices((400, 500))
    image = np.stack(
        (
            (xx + offset) % 256,
            (yy * 3 + offset) % 256,
            (xx + yy + offset * 7) % 256,
        ),
        axis=2,
    ).astype(np.uint8)
    assert cv2.imwrite(str(path), image)


def test_overview_fire_crop_preparer_splits_by_group_and_labels_zones(tmp_path: Path):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    _write_bev(first, 11)
    _write_bev(second, 73)
    manifest = tmp_path / "sources.json"
    manifest.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "image": first.name,
                        "fire_labels": {"FA-01": "fire1", "FA-02": "fire2"},
                        "group_id": "capture-a",
                        "input_space": "bev",
                    },
                    {
                        "image": second.name,
                        "fire_labels": {"FA-01": "fire1", "FA-02": "fire2"},
                        "group_id": "capture-b",
                        "input_space": "bev",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    output_manifest = OverviewFireCropDatasetPreparer(_config()).prepare(
        manifest,
        tmp_path / "dataset",
        val_fraction=0.5,
        seed=42,
    )

    payload = json.loads(output_manifest.read_text(encoding="utf-8"))
    assert payload["classes"] == ["fire1", "fire2", "nonfire"]
    assert payload["crop_count"] == 12
    assert set(payload["group_splits"].values()) == {"train", "val"}
    for group_id in ("capture-a", "capture-b"):
        splits = {
            record["split"]
            for record in payload["records"]
            if record["group_id"] == group_id
        }
        assert len(splits) == 1
    fire1_records = [record for record in payload["records"] if record["label"] == "fire1"]
    fire2_records = [record for record in payload["records"] if record["label"] == "fire2"]
    assert {(record["source"], record["zone"]) for record in fire1_records} == {
        (str(first.resolve()), "FA-01"),
        (str(second.resolve()), "FA-01"),
    }
    assert {(record["source"], record["zone"]) for record in fire2_records} == {
        (str(first.resolve()), "FA-02"),
        (str(second.resolve()), "FA-02"),
    }
    assert all(Path(record["output"]).is_file() for record in payload["records"])


def test_overview_fire_empty_scene_creates_six_non_fire_crops(tmp_path: Path):
    positive = tmp_path / "positive.png"
    empty = tmp_path / "empty.png"
    _write_bev(positive, 5)
    _write_bev(empty, 99)
    manifest = tmp_path / "sources.json"
    manifest.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "image": positive.name,
                        "fire_labels": {"FA-01": "fire1", "FA-02": "fire2"},
                        "group_id": "positive",
                        "input_space": "bev",
                    },
                    {
                        "image": empty.name,
                        "fire_zones": [],
                        "group_id": "empty",
                        "input_space": "bev",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    output_manifest = OverviewFireCropDatasetPreparer(_config()).prepare(
        manifest,
        tmp_path / "dataset",
        val_fraction=0.0,
    )
    payload = json.loads(output_manifest.read_text(encoding="utf-8"))
    empty_records = [
        record for record in payload["records"] if record["group_id"] == "empty"
    ]

    assert len(empty_records) == 6
    assert {record["label"] for record in empty_records} == {"nonfire"}


def test_overview_fire_unlabeled_mode_keeps_zone_metadata_without_labels(tmp_path: Path):
    image = tmp_path / "overview.png"
    _write_bev(image, 19)
    manifest = tmp_path / "sources.json"
    manifest.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "image": image.name,
                        "group_id": "unlabeled-capture",
                        "input_space": "bev",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    output_manifest = OverviewFireCropDatasetPreparer(_config()).prepare(
        manifest,
        tmp_path / "dataset",
        labeled=False,
    )
    payload = json.loads(output_manifest.read_text(encoding="utf-8"))

    assert payload["mode"] == "unlabeled"
    assert [record["zone"] for record in payload["records"]] == [
        f"FA-{index:02d}" for index in range(1, 7)
    ]
    assert all(record["label"] is None for record in payload["records"])
