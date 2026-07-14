import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from bda_pipeline.app.prepare_facility_crops import FacilityCropDatasetPreparer
from bda_pipeline.core.config_loader import load_all_configs
from bda_pipeline.core.event_models import RawDetection


def _write_source_dataset(root: Path) -> None:
    for split in ("train", "val"):
        for class_name in ("damage", "normal"):
            path = root / split / class_name / f"{split}_{class_name}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            image = np.zeros((100, 120, 3), dtype=np.uint8)
            cv2.rectangle(image, (10, 20), (90, 80), (255, 255, 255), -1)
            assert cv2.imwrite(str(path), image)


def test_facility_crop_preparer_matches_largest_bbox_policy(tmp_path: Path):
    source = tmp_path / "raw"
    output = tmp_path / "prepared"
    _write_source_dataset(source)
    config = load_all_configs("configs/mission.yaml")
    config["event_pipeline"]["preprocessing"]["undistort_enabled"] = False
    detector = SimpleNamespace(
        predict_raw=lambda image, name: [
            RawDetection("building", 0.95, (50.0, 40.0, 70.0, 60.0)),
            RawDetection("building", 0.80, (10.0, 20.0, 90.0, 80.0)),
        ]
    )

    manifest_path = FacilityCropDatasetPreparer(config, detector).prepare(source, output)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["image_count"] == 4
    assert manifest["fallback_count"] == 0
    assert manifest["bbox_margin_ratio"] == 0.0
    assert manifest["records"][0]["selected_bbox"] == [10.0, 20.0, 90.0, 80.0]
    assert manifest["records"][0]["crop_bbox"] == [10.0, 20.0, 90.0, 80.0]
    crop = cv2.imread(str(output / "train" / "damage" / "train_damage.png"))
    assert crop.shape[:2] == (80, 80)
    assert manifest["classification_input_mode"] == "square_pad"
    assert manifest["records"][0]["classification_padding_ltrb"] == [0, 10, 0, 10]


def test_facility_crop_preparer_uses_center_fallback(tmp_path: Path):
    source = tmp_path / "raw"
    output = tmp_path / "prepared"
    _write_source_dataset(source)
    config = load_all_configs("configs/mission.yaml")
    config["event_pipeline"]["preprocessing"]["undistort_enabled"] = False
    detector = SimpleNamespace(predict_raw=lambda image, name: [])

    manifest_path = FacilityCropDatasetPreparer(config, detector).prepare(source, output)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["fallback_count"] == 4
    crop = cv2.imread(str(output / "val" / "normal" / "val_normal.png"))
    assert crop.shape[:2] == (72, 72)


def test_facility_crop_preparer_supports_unlabeled_two_stage_workflow(tmp_path: Path):
    source = tmp_path / "raw_closeups"
    source.mkdir()
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    assert cv2.imwrite(str(source / "closeup_01.jpg"), image)
    output = tmp_path / "crops_for_labeling"
    config = load_all_configs("configs/mission.yaml")
    config["event_pipeline"]["preprocessing"]["undistort_enabled"] = False
    detector = SimpleNamespace(
        predict_raw=lambda image, name: [
            RawDetection("building", 0.9, (10.0, 20.0, 90.0, 80.0))
        ]
    )

    manifest_path = FacilityCropDatasetPreparer(config, detector).prepare_unlabeled(
        source,
        output,
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["mode"] == "unlabeled"
    assert manifest["image_count"] == 1
    assert (output / "unlabeled" / "closeup_01.png").is_file()
    assert manifest["records"][0]["class_name"] is None
    assert manifest["records"][0]["split"] is None
