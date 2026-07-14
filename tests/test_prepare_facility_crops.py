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


def test_facility_crop_preparer_matches_center_nearest_runtime_policy(tmp_path: Path):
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
    assert manifest["source_image_count"] == 4
    assert manifest["crop_count"] == 4
    assert manifest["image_count"] == 4
    assert manifest["fallback_count"] == 0
    assert manifest["bbox_margin_ratio"] == 0.0
    assert manifest["selection_policy"] == "center_nearest"
    assert manifest["max_crops_per_image"] == 1
    assert manifest["records"][0]["selected_bbox"] == [50.0, 40.0, 70.0, 60.0]
    assert manifest["records"][0]["crop_bbox"] == [50.0, 40.0, 70.0, 60.0]
    assert manifest["records"][0]["selection_reason"] == "center_nearest"
    crop = cv2.imread(str(output / "train" / "damage" / "train_damage__crop01.png"))
    assert crop.shape[:2] == (20, 20)
    assert manifest["classification_input_mode"] == "square_pad"
    assert manifest["records"][0]["classification_padding_ltrb"] == [0, 0, 0, 0]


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
    crop = cv2.imread(str(output / "val" / "normal" / "val_normal__crop01.png"))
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
    assert manifest["source_image_count"] == 1
    assert manifest["crop_count"] == 1
    assert (output / "raw" / "closeup_01__crop01.png").is_file()
    assert not (output / "train").exists()
    assert not (output / "val").exists()
    assert not (output / "test").exists()
    assert manifest["records"][0]["class_name"] is None
    assert manifest["records"][0]["split"] is None


def test_unlabeled_output_flattens_source_splits_into_one_raw_folder(tmp_path: Path):
    source = tmp_path / "detector_dataset"
    for split in ("train", "valid", "test"):
        image_path = source / split / "images" / f"{split}.jpg"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(image_path), np.zeros((100, 120, 3), dtype=np.uint8))
    output = tmp_path / "dataset3_damage_only"
    config = load_all_configs("configs/mission.yaml")
    config["event_pipeline"]["preprocessing"]["undistort_enabled"] = False
    detector = SimpleNamespace(
        predict_raw=lambda image, name: [
            RawDetection("building", 0.80, (0.0, 0.0, 100.0, 90.0)),
            RawDetection("building", 0.97, (10.0, 10.0, 50.0, 50.0)),
        ]
    )

    manifest_path = FacilityCropDatasetPreparer(config, detector).prepare_unlabeled(
        source,
        output,
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["source_image_count"] == 3
    assert manifest["crop_count"] == 3
    outputs = sorted(path.relative_to(output).as_posix() for path in (output / "raw").glob("*.png"))
    assert outputs == [
        "raw/test__images__test__crop01.png",
        "raw/train__images__train__crop01.png",
        "raw/valid__images__valid__crop01.png",
    ]


def test_unlabeled_append_preserves_existing_crops_and_manifest_records(tmp_path: Path):
    first_source = tmp_path / "first"
    incoming_source = tmp_path / "incoming"
    first_source.mkdir()
    incoming_source.mkdir()
    assert cv2.imwrite(
        str(first_source / "existing.jpg"),
        np.zeros((100, 120, 3), dtype=np.uint8),
    )
    assert cv2.imwrite(
        str(incoming_source / "new.jpg"),
        np.zeros((100, 120, 3), dtype=np.uint8),
    )
    output = tmp_path / "dataset3_damage_only"
    config = load_all_configs("configs/mission.yaml")
    config["event_pipeline"]["preprocessing"]["undistort_enabled"] = False
    detector = SimpleNamespace(
        predict_raw=lambda image, name: [
            RawDetection("building", 0.9, (10.0, 20.0, 90.0, 80.0))
        ]
    )
    preparer = FacilityCropDatasetPreparer(config, detector)

    preparer.prepare_unlabeled(first_source, output)
    manifest_path = preparer.prepare_unlabeled(incoming_source, output, append=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["source_image_count"] == 2
    assert manifest["crop_count"] == 2
    assert manifest["sources"] == [str(first_source.resolve()), str(incoming_source.resolve())]
    assert (output / "raw" / "existing__crop01.png").is_file()
    assert (output / "raw" / "new__crop01.png").is_file()
