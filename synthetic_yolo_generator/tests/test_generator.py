from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from synthgen.generator import SyntheticDatasetGenerator
from synthgen.image_ops import alpha_bbox, bbox_to_yolo


def _write_background(path: Path, width: int = 320, height: int = 240) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:height, 0:width]
    rgb = np.stack(
        (
            (xx % 256).astype(np.uint8),
            (yy % 256).astype(np.uint8),
            ((xx + yy) % 256).astype(np.uint8),
        ),
        axis=2,
    )
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG", compress_level=0)


def _write_cutout(path: Path, variant: int, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGBA", (52, 44), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    inset = 4 + variant
    if variant % 2:
        draw.ellipse((inset, 6, 48 - inset, 38), fill=(*color, 255))
    else:
        draw.rounded_rectangle((inset, 7, 48 - inset, 37), radius=5, fill=(*color, 255))
    image.save(path, format="PNG", compress_level=0)


def _class_config(class_id: int, role: str, cutout_dir: str, fit: tuple[float, float]):
    return {
        "id": class_id,
        "role": role,
        "cutout_dir": cutout_dir,
        "base_fit_box_norm": list(fit),
    }


def _build_root(tmp_path: Path, task: str, count: int = 5) -> Path:
    root = tmp_path / task
    config_dir = root / "configs"
    config_dir.mkdir(parents=True)
    if task == "low_alt_hazards":
        classes = {
            "cluster": _class_config(0, "random", "datasets/source/low/cutouts/cluster", (0.08, 0.08)),
            "dumb": _class_config(1, "random", "datasets/source/low/cutouts/dumb", (0.08, 0.08)),
            "missile": _class_config(2, "random", "datasets/source/low/cutouts/missile", (0.11, 0.06)),
            "crater_small": _class_config(3, "random", "datasets/source/low/cutouts/crater_small", (0.12, 0.12)),
            "crater_medium": _class_config(4, "random", "datasets/source/low/cutouts/crater_medium", (0.16, 0.16)),
            "crater_big": _class_config(5, "random", "datasets/source/low/cutouts/crater_big", (0.20, 0.20)),
        }
        backgrounds = "datasets/source/low/backgrounds"
        masks = "datasets/source/low/masks"
        output = "datasets/yolo26/low_alt_hazards"
        prefix = "test_low_alt_hazards"
        fixed_slots = None
    else:
        classes = {
            "fire": _class_config(0, "fixed", "datasets/source/overview/cutouts/fire", (0.05, 0.07)),
        }
        backgrounds = "datasets/source/overview/backgrounds"
        masks = "datasets/source/overview/masks"
        output = "datasets/yolo26/overview_fire"
        prefix = "test_overview"
        fixed_slots = {
            "include_empty_combination": True,
            "min_slots": 0,
            "max_slots": 6,
            "center_tolerance_px": 0.51,
            "classification_roi_size_norm": [0.16, 0.20],
            "slots": [
                {"slot_id": "FA-01", "center_norm": [0.16, 0.10]},
                {"slot_id": "FA-02", "center_norm": [0.50, 0.10]},
                {"slot_id": "FA-03", "center_norm": [0.84, 0.10]},
                {"slot_id": "FA-04", "center_norm": [0.16, 0.90]},
                {"slot_id": "FA-05", "center_norm": [0.50, 0.90]},
                {"slot_id": "FA-06", "center_norm": [0.84, 0.90]},
            ],
        }

    config = {
        "task": task,
        "seed": 123,
        "generation": {
            "image_count": count,
            "random_objects_per_image": 5 if task == "low_alt_hazards" else 0,
            "require_all_random_classes": False,
            **(
                {"scene_types": ["empty", "uxo_only", "crater_only", "mixed"]}
                if task == "low_alt_hazards"
                else {}
            ),
            "max_attempts_per_object": 100,
            "max_attempts_per_image": 30,
        },
        "split": {"val_fraction": 0.2},
        "quality": {
            "strict_lossless": True,
            "output_format": "png",
            "png_compress_level": 0,
            "alpha_threshold": 8,
            "scale_min": 0.9,
            "scale_max": 1.1,
            "verify_unchanged_background_pixels": True,
        },
        "variants": {
            "min_variants_per_class": 3,
            "balance_usage": True,
            "prefer_unique_within_image": True,
        },
        "paths": {"backgrounds": backgrounds, "masks": masks, "output": output},
        "backgrounds": {
            "extensions": ["png"],
            "allowed_region": (
                {"mode": "full_image"}
                if task == "low_alt_hazards"
                else {
                    "mode": "normalized_polygons",
                    "polygons": [[[0, 0.2], [1, 0.2], [1, 0.8], [0, 0.8]]],
                }
            ),
        },
        "classes": classes,
        "output": {
            "prefix": prefix,
            "save_preview": True,
            "save_metadata": True,
            "save_rejected_reason": True,
            "overwrite": False,
            "yolo_decimal_places": 8,
        },
    }
    if fixed_slots is not None:
        config["fixed_slots"] = fixed_slots
    config_path = config_dir / f"{task}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    background_dir = root / backgrounds
    masks_dir = root / masks
    masks_dir.mkdir(parents=True, exist_ok=True)
    _write_background(background_dir / "background_01.png")
    _write_background(background_dir / "background_02.png")
    colors = (
        (230, 70, 40),
        (60, 210, 80),
        (40, 90, 230),
        (255, 170, 30),
        (170, 70, 220),
        (50, 190, 190),
    )
    for class_index, (class_name, class_cfg) in enumerate(classes.items()):
        cutout_dir = root / class_cfg["cutout_dir"]
        for variant in range(3):
            _write_cutout(
                cutout_dir / f"{class_name}_{variant + 1:02d}.png",
                variant,
                colors[class_index],
            )
    return config_path


def _assert_yolo_dataset(output: Path, expected_images: int, expected_objects: int | None) -> None:
    images = sorted((output / "images").glob("*/*.png"))
    labels = sorted((output / "labels").glob("*/*.txt"))
    metadata = sorted((output / "metadata").glob("*/*.json"))
    assert len(images) == expected_images
    assert len(labels) == expected_images
    assert len(metadata) == expected_images
    assert {path.stem for path in images} == {path.stem for path in labels}
    assert (output / "data.yaml").is_file()
    assert (output / "dataset_manifest.json").is_file()
    for label_path in labels:
        lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line]
        if expected_objects is not None:
            assert len(lines) == expected_objects
        for line in lines:
            values = line.split()
            assert len(values) == 5
            assert int(values[0]) >= 0
            coords = [float(value) for value in values[1:]]
            assert all(0.0 <= value <= 1.0 for value in coords)
            assert coords[2] > 0 and coords[3] > 0


def test_low_alt_generator_writes_balanced_six_class_yolo_images(tmp_path: Path):
    config_path = _build_root(tmp_path, "low_alt_hazards", count=8)
    generator = SyntheticDatasetGenerator(config_path, expected_task="low_alt_hazards")
    summary = generator.run()
    assert summary.accepted == 8
    assert summary.train == 6
    assert summary.val == 2
    _assert_yolo_dataset(summary.output_dir, expected_images=8, expected_objects=None)
    metadata = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((summary.output_dir / "metadata").glob("*/*.json"))
    ]
    assert {item["scene_type"] for item in metadata} == {
        "empty",
        "uxo_only",
        "crater_only",
        "mixed",
    }
    assert any(item["objects"] == [] for item in metadata)
    for item in metadata:
        labels = {obj["class_name"] for obj in item["objects"]}
        if item["scene_type"] == "uxo_only":
            assert labels <= {"cluster", "dumb", "missile"}
        elif item["scene_type"] == "crater_only":
            assert labels <= {"crater_small", "crater_medium", "crater_big"}
        elif item["scene_type"] == "mixed":
            assert labels & {"cluster", "dumb", "missile"}
            assert labels & {"crater_small", "crater_medium", "crater_big"}

    by_background: dict[str, set[str]] = {}
    for item in metadata:
        by_background.setdefault(item["background"], set()).add(item["split"])
    assert all(len(splits) == 1 for splits in by_background.values())


def test_overview_generator_places_only_fixed_fire_and_balances_empty_images(tmp_path: Path):
    config_path = _build_root(tmp_path, "overview_fire", count=6)
    generator = SyntheticDatasetGenerator(config_path, expected_task="overview_fire")
    summary = generator.run()
    assert summary.accepted == 6
    scenes = sorted((summary.output_dir / "scenes").glob("*/*.png"))
    assert len(scenes) == 6
    assert not list((summary.output_dir / "labels").glob("*/*.txt"))
    assert not (summary.output_dir / "data.yaml").exists()
    scene_manifest = json.loads(
        (summary.output_dir / "scene_manifest.json").read_text(encoding="utf-8")
    )
    assert len(scene_manifest["images"]) == 6
    assert all(item["input_space"] == "bev" for item in scene_manifest["images"])
    assert all((summary.output_dir / item["image"]).is_file() for item in scene_manifest["images"])
    assert any(item["fire_zones"] == [] for item in scene_manifest["images"])
    assert any(item["fire_zones"] for item in scene_manifest["images"])
    metadata_paths = sorted((summary.output_dir / "metadata").glob("*/*.json"))
    combinations: set[str] = set()
    for path in metadata_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        fixed_objects = [obj for obj in payload["objects"] if obj["placement_type"] == "fixed"]
        assert all(obj["class_name"] == "fire" and obj["class_id"] == 0 for obj in fixed_objects)
        combinations.add(payload["fixed_combination"])
    assert "EMPTY" in combinations
    assert any(value != "EMPTY" for value in combinations)
    by_background: dict[str, set[str]] = {}
    for item in scene_manifest["images"]:
        by_background.setdefault(item["group_id"], set()).add(item["split"])
    assert all(len(splits) == 1 for splits in by_background.values())


def test_alpha_bbox_ignores_transparent_padding():
    alpha = np.zeros((20, 30), dtype=np.uint8)
    alpha[5:11, 7:19] = 255
    assert alpha_bbox(alpha, 8) == (7, 5, 19, 11)
    assert bbox_to_yolo((7, 5, 19, 11), 30, 20) == (13 / 30, 8 / 20, 12 / 30, 6 / 20)
