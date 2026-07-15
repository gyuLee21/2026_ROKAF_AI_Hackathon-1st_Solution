import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from bda_pipeline.core.config_loader import load_all_configs
from field_workbench import (
    low_alt_hazards_map_check,
    model_tools,
    overview_check,
    registration_check,
    routing_check,
    tile_low_alt_hazards,
    train,
)
from field_workbench.__main__ import build_parser
from field_workbench.tile_low_alt_hazards import PixelBox, clip_box_to_tile, tile_origins
from field_workbench.visualization import annotate_aruco, overlay_zones
from bda_pipeline.core.models import ArucoMarker


def test_workbench_cli_exposes_independent_commands():
    parser = build_parser()
    help_text = parser.format_help()

    for command in (
        "train",
        "model-check",
        "model-val",
        "overview-check",
        "overview-fire-prepare",
        "overview-fire-finalize",
        "overview-fire-compare",
        "overview-fire-infer",
        "registration-check",
        "low-alt-hazards-map-check",
        "routing-check",
        "tile-low-alt-hazards",
    ):
        assert command in help_text


def test_model_val_accepts_explicit_test_split():
    args = build_parser().parse_args(
        [
            "model-val",
            "--task",
            "facility_condition",
            "--data",
            "data/datasets/facility_condition",
            "--split",
            "test",
        ]
    )

    assert args.split == "test"


def test_each_workbench_command_documents_inputs_outputs_and_purpose():
    for module in (
        train,
        model_tools,
        overview_check,
        registration_check,
        low_alt_hazards_map_check,
        routing_check,
        tile_low_alt_hazards,
    ):
        assert module.__doc__ is not None
        assert "입력 경로" in module.__doc__
        assert "출력 경로" in module.__doc__
        assert "확인 목적" in module.__doc__


def test_workbench_cli_does_not_import_competition_or_server_orchestration():
    code = (
        "from field_workbench.__main__ import build_parser; build_parser(); import sys; "
        "blocked=['bda_pipeline.pipeline.event_pipeline','bda_pipeline.io.dashboard_client',"
        "'bda_pipeline.reporting.gemini_report_client']; "
        "print([name for name in blocked if name in sys.modules])"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
        check=True,
    )

    assert completed.stdout.strip() == "[]"


def test_model_check_records_real_inference_strategy():
    config = load_all_configs("configs/mission.yaml")

    assert (
        model_tools.inference_strategy(config, "overview_fire")["mode"]
        == "bev_facility_roi_batch_classification"
    )
    assert model_tools.inference_strategy(config, "low_alt_hazards")["mode"] == "sahi"
    assert model_tools.inference_strategy(config, "facility_building")["mode"] == "full_frame_building_detection"
    assert model_tools.inference_strategy(config, "facility_condition")["mode"] == "classification_crop"
    facility = model_tools.inference_strategy(config, "facility_closeup")
    assert facility["mode"] == "building_detect_center_nearest_crop_classify"
    assert facility["selection_policy"] == "center_nearest"
    assert facility["bbox_margin_ratio"] == 0.0
    assert facility["fallback_center_crop_ratio"] == 0.60


def test_overview_fire_classification_breakdown_collapses_both_fire_types():
    metrics = model_tools.classification_breakdown(
        ["fire1", "fire2", "nonfire"],
        ["fire1", "fire2", "nonfire", "nonfire"],
        ["fire1", "fire2", "nonfire", "fire1"],
        [0.9, 0.8, 0.95, 0.6],
    )

    assert metrics["confusion_matrix"]["rows_truth_columns_prediction"] == [
        [1, 0, 0],
        [0, 1, 0],
        [1, 0, 1],
    ]
    assert metrics["per_class"]["fire2"]["accuracy"] == 1.0
    assert metrics["collapsed_fire_status"] == {
        "true_positive": 2,
        "true_negative": 1,
        "false_positive": 1,
        "false_negative": 0,
        "precision": 2 / 3,
        "recall": 1.0,
        "f1": 0.8,
    }


def test_sahi_model_check_saves_tile_grid_but_full_frame_does_not(tmp_path: Path):
    image_path = tmp_path / "input.jpg"
    cv2.imwrite(str(image_path), np.zeros((100, 120, 3), dtype=np.uint8))
    config = {"event_pipeline": {"preprocessing": {"undistort_enabled": False}}}
    sahi = {"mode": "sahi", "tile": [64, 64], "overlap": [0.25, 0.25], "batch_size": 2}

    grid = model_tools._save_sahi_tile_grids(
        config,
        [image_path],
        tmp_path / "output",
        sahi,
        logging.getLogger("test_sahi_grid"),
    )
    no_grid = model_tools._save_sahi_tile_grids(
        config,
        [image_path],
        tmp_path / "full_frame",
        {"mode": "full_frame"},
        logging.getLogger("test_full_frame_grid"),
    )

    assert grid is not None
    assert (grid / "input_tile_grid.jpg").is_file()
    assert no_grid is None


def test_tile_origins_cover_last_image_edge():
    assert tile_origins(2500, 1024, 0.20)[-1] == 1476
    assert tile_origins(500, 1024, 0.20) == [0]


def test_clip_box_to_tile_clips_and_filters_visibility():
    box = PixelBox(2, 20.0, 20.0, 80.0, 80.0)

    clipped = clip_box_to_tile(box, 0, 0, 50, 50, 0.25)
    rejected = clip_box_to_tile(box, 0, 0, 50, 50, 0.26)

    assert clipped == (2, 0.7, 0.7, 0.6, 0.6)
    assert rejected is None


def test_tile_low_alt_hazards_creates_separate_dataset_and_clear_report(tmp_path: Path):
    source = tmp_path / "source"
    for split in ("train", "val"):
        image_dir = source / "images" / split
        label_dir = source / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.rectangle(image, (35, 35), (65, 65), (255, 255, 255), -1)
        cv2.imwrite(str(image_dir / f"{split}.jpg"), image)
        (label_dir / f"{split}.txt").write_text("2 0.5 0.5 0.3 0.3\n", encoding="utf-8")
    data_path = source / "data.yaml"
    data_path.write_text(
        yaml.safe_dump(
            {
                "path": str(source),
                "train": "images/train",
                "val": "images/val",
                "names": [
                    "cluster",
                    "dumb",
                    "missile",
                    "crater_small",
                    "crater_medium",
                    "crater_big",
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    original_label = (source / "labels/train/train.txt").read_text(encoding="utf-8")
    output = tmp_path / "tiled"
    args = argparse.Namespace(
        data=data_path,
        out=output,
        config="configs/mission.yaml",
        tile_width=64,
        tile_height=64,
        overlap_width=0.25,
        overlap_height=0.25,
        min_visibility=0.25,
        keep_empty=True,
        overwrite=False,
    )

    assert tile_low_alt_hazards.run(args) == 0

    assert (output / "data.yaml").is_file()
    assert (output / "tiling_report.json").is_file()
    assert list((output / "images/train").glob("*.jpg"))
    assert list((output / "labels/train").glob("*.txt"))
    assert list((output / "preview").glob("*.jpg"))
    report = json.loads((output / "tiling_report.json").read_text(encoding="utf-8"))
    assert report["tile_width"] == 64
    assert report["overlap_width_ratio"] == 0.25
    assert report["statistics"]["tiles_written"] > 0
    assert (source / "labels/train/train.txt").read_text(encoding="utf-8") == original_label


def test_workbench_visualizations_mark_aruco_and_zones():
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    marker = ArucoMarker(1, [(10, 10), (40, 10), (40, 40), (10, 40)], (25, 25))
    annotated = annotate_aruco(image, [marker], [1, 2, 3, 4])
    field_map = {
        "zones": {"runway": {"RW-01": [[0, 0], [10, 0], [10, 10], [0, 10]]}}
    }
    zones = overlay_zones(image, field_map, 2.0)

    assert annotated.shape == image.shape
    assert zones.shape == image.shape
    assert np.any(annotated != image)
    assert np.any(zones != image)


def test_overview_check_writes_marker_bev_and_before_after_artifacts(tmp_path: Path):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    image = np.full((800, 1000, 3), 255, dtype=np.uint8)
    placements = {
        1: (60, 60),
        2: (860, 60),
        3: (60, 660),
        4: (860, 660),
    }
    for marker_id, (x, y) in placements.items():
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, 80)
        image[y : y + 80, x : x + 80] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    image_path = tmp_path / "overview.jpg"
    cv2.imwrite(str(image_path), image)
    config_path = tmp_path / "workbench.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "extends": str((Path.cwd() / "configs/mission.yaml").resolve()),
                "event_pipeline": {
                    "preprocessing": {"undistort_enabled": False, "required": False},
                    "map_scale_px_per_cm": 1,
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "overview_result"
    out_dir.mkdir()
    (out_dir / "04_bev_zones.jpg").write_bytes(b"stale")
    stale_bev_dir = out_dir / "bev"
    stale_bev_dir.mkdir()
    (stale_bev_dir / "stale.jpg").write_bytes(b"stale")
    stale_crop_dir = out_dir / "facility_crops"
    stale_crop_dir.mkdir()
    (stale_crop_dir / "stale.jpg").write_bytes(b"stale")
    args = argparse.Namespace(image=image_path, config=str(config_path), out=out_dir)

    assert overview_check.run(args) == 0

    assert (out_dir / "03_aruco_markers.jpg").is_file()
    assert (out_dir / "04_bev_zones.jpg").is_file()
    assert (out_dir / "05_before_after.jpg").is_file()
    assert (out_dir / "06_facility_rois.jpg").is_file()
    assert (out_dir / "07_facility_crops.jpg").is_file()
    assert not (stale_bev_dir / "stale.jpg").exists()
    assert not (stale_crop_dir / "stale.jpg").exists()
    crop_paths = [out_dir / "facility_crops" / f"FA-{index:02d}.jpg" for index in range(1, 7)]
    assert all(path.is_file() for path in crop_paths)
    assert all(cv2.imread(str(path)).shape[:2] == (120, 120) for path in crop_paths)
    report = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert report["detected_marker_ids"] == [1, 2, 3, 4]
    assert report["map_boundary_reference"] == "marker_outer_corners"
    assert [item["zone"] for item in report["facility_crop_metadata"]] == [
        "FA-01",
        "FA-02",
        "FA-03",
        "FA-04",
        "FA-05",
        "FA-06",
    ]
    assert all(item["padding_ltrb"] == [0, 20, 0, 20] for item in report["facility_crop_metadata"])
