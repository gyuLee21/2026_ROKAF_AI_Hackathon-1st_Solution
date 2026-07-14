"""Configuration loading and validation for the independent generator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a generator configuration is incomplete or unsafe."""


@dataclass(frozen=True)
class ClassSpec:
    name: str
    class_id: int
    role: str
    cutout_dir: Path
    base_fit_box_norm: tuple[float, float]


@dataclass(frozen=True)
class GeneratorConfig:
    path: Path
    root: Path
    raw: dict[str, Any]
    task: str
    classes: tuple[ClassSpec, ...]
    backgrounds_dir: Path
    masks_dir: Path
    output_dir: Path

    @property
    def random_classes(self) -> tuple[ClassSpec, ...]:
        return tuple(spec for spec in self.classes if spec.role == "random")

    @property
    def fixed_classes(self) -> tuple[ClassSpec, ...]:
        return tuple(spec for spec in self.classes if spec.role == "fixed")


def _require_mapping(value: Any, source: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{source} must be a mapping")
    return value


def _positive_int(value: Any, source: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{source} must be an integer") from exc
    if result <= 0:
        raise ConfigError(f"{source} must be greater than zero")
    return result


def _nonnegative_int(value: Any, source: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{source} must be an integer") from exc
    if result < 0:
        raise ConfigError(f"{source} cannot be negative")
    return result


def _unit_pair(value: Any, source: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError(f"{source} must contain exactly two numbers")
    try:
        pair = (float(value[0]), float(value[1]))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{source} must contain numbers") from exc
    if not all(0.0 < item <= 1.0 for item in pair):
        raise ConfigError(f"{source} values must be in the range (0, 1]")
    return pair


def resolve_from_root(root: Path, raw_path: Any, source: str) -> Path:
    if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
        raise ConfigError(f"{source} must be a non-empty path")
    path = Path(str(raw_path))
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def load_generator_config(path: str | Path, expected_task: str | None = None) -> GeneratorConfig:
    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"generator config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    raw = _require_mapping(raw, str(config_path))

    # The shipped configs live at <root>/configs/*.yaml. This also makes temporary
    # test roots and copied standalone folders resolve paths consistently.
    root = config_path.parent.parent.resolve()
    task = str(raw.get("task", "")).strip()
    if task not in {"overview_fire", "low_alt_hazards"}:
        raise ConfigError("task must be either 'overview_fire' or 'low_alt_hazards'")
    if expected_task is not None and task != expected_task:
        raise ConfigError(f"expected task '{expected_task}', but config declares '{task}'")

    generation = _require_mapping(raw.get("generation"), "generation")
    image_count = _positive_int(generation.get("image_count"), "generation.image_count")
    objects_per_image = _nonnegative_int(
        generation.get("random_objects_per_image"), "generation.random_objects_per_image"
    )
    _positive_int(generation.get("max_attempts_per_object", 100), "generation.max_attempts_per_object")
    _positive_int(generation.get("max_attempts_per_image", 50), "generation.max_attempts_per_image")

    split = _require_mapping(raw.get("split", {}), "split")
    val_fraction = float(split.get("val_fraction", 0.2))
    if not 0.0 <= val_fraction < 1.0:
        raise ConfigError("split.val_fraction must be in the range [0, 1)")
    if image_count > 1 and val_fraction > 0 and round(image_count * val_fraction) < 1:
        raise ConfigError("split.val_fraction is too small to create a validation image")

    quality = _require_mapping(raw.get("quality"), "quality")
    if bool(quality.get("strict_lossless", True)) and str(quality.get("output_format", "png")).lower() != "png":
        raise ConfigError("strict_lossless requires quality.output_format: png")
    alpha_threshold = int(quality.get("alpha_threshold", 8))
    if not 1 <= alpha_threshold <= 255:
        raise ConfigError("quality.alpha_threshold must be between 1 and 255")
    scale_min = float(quality.get("scale_min", 0.9))
    scale_max = float(quality.get("scale_max", 1.1))
    if scale_min <= 0 or scale_max < scale_min:
        raise ConfigError("quality scale range is invalid")
    compress_level = int(quality.get("png_compress_level", 0))
    if not 0 <= compress_level <= 9:
        raise ConfigError("quality.png_compress_level must be between 0 and 9")

    paths = _require_mapping(raw.get("paths"), "paths")
    backgrounds_dir = resolve_from_root(root, paths.get("backgrounds"), "paths.backgrounds")
    masks_dir = resolve_from_root(root, paths.get("masks"), "paths.masks")
    output_dir = resolve_from_root(root, paths.get("output"), "paths.output")

    classes_raw = _require_mapping(raw.get("classes"), "classes")
    class_specs: list[ClassSpec] = []
    for class_name, value in classes_raw.items():
        class_cfg = _require_mapping(value, f"classes.{class_name}")
        role = str(class_cfg.get("role", "")).strip().lower()
        if role not in {"random", "fixed"}:
            raise ConfigError(f"classes.{class_name}.role must be random or fixed")
        try:
            class_id = int(class_cfg["id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"classes.{class_name}.id must be an integer") from exc
        if class_id < 0:
            raise ConfigError(f"classes.{class_name}.id cannot be negative")
        class_specs.append(
            ClassSpec(
                name=str(class_name),
                class_id=class_id,
                role=role,
                cutout_dir=resolve_from_root(
                    root, class_cfg.get("cutout_dir"), f"classes.{class_name}.cutout_dir"
                ),
                base_fit_box_norm=_unit_pair(
                    class_cfg.get("base_fit_box_norm"), f"classes.{class_name}.base_fit_box_norm"
                ),
            )
        )

    if not class_specs:
        raise ConfigError("at least one class is required")
    ids = sorted(spec.class_id for spec in class_specs)
    if ids != list(range(len(ids))):
        raise ConfigError(f"class IDs must be contiguous from 0; found {ids}")
    if len(set(ids)) != len(ids):
        raise ConfigError("class IDs must be unique")
    expected_classes = {
        "overview_fire": ["fire"],
        "low_alt_hazards": [
            "cluster",
            "dumb",
            "missile",
            "crater_small",
            "crater_medium",
            "crater_big",
        ],
    }
    actual_classes = [spec.name for spec in sorted(class_specs, key=lambda item: item.class_id)]
    if actual_classes != expected_classes[task]:
        raise ConfigError(
            f"{task} class order mismatch: expected={expected_classes[task]}, actual={actual_classes}"
        )

    random_specs = [spec for spec in class_specs if spec.role == "random"]
    fixed_specs = [spec for spec in class_specs if spec.role == "fixed"]
    if bool(generation.get("require_all_random_classes", True)) and objects_per_image < len(random_specs):
        raise ConfigError(
            "random_objects_per_image must be at least the number of random classes when all are required"
        )
    if task == "overview_fire":
        if len(fixed_specs) != 1 or fixed_specs[0].name != "fire" or random_specs:
            raise ConfigError("overview_fire requires exactly one fixed fire class and no random classes")
        if objects_per_image != 0:
            raise ConfigError("overview_fire random_objects_per_image must be zero")
        _validate_fixed_slots(raw.get("fixed_slots"))
    else:
        if fixed_specs or len(random_specs) != 6:
            raise ConfigError("low_alt_hazards requires six random classes and no fixed classes")
        if objects_per_image <= 0:
            raise ConfigError("low_alt_hazards random_objects_per_image must be greater than zero")
        scene_types = generation.get(
            "scene_types", ["empty", "uxo_only", "crater_only", "mixed"]
        )
        if not isinstance(scene_types, list) or set(scene_types) != {
            "empty",
            "uxo_only",
            "crater_only",
            "mixed",
        }:
            raise ConfigError(
                "low_alt_hazards generation.scene_types must contain empty, uxo_only, crater_only, and mixed"
            )

    background_cfg = _require_mapping(raw.get("backgrounds", {}), "backgrounds")
    _validate_allowed_region(background_cfg.get("allowed_region", {"mode": "full_image"}))
    output = _require_mapping(raw.get("output"), "output")
    if not str(output.get("prefix", "")).strip():
        raise ConfigError("output.prefix is required")
    decimal_places = int(output.get("yolo_decimal_places", 8))
    if not 6 <= decimal_places <= 12:
        raise ConfigError("output.yolo_decimal_places must be between 6 and 12")

    return GeneratorConfig(
        path=config_path,
        root=root,
        raw=raw,
        task=task,
        classes=tuple(sorted(class_specs, key=lambda item: item.class_id)),
        backgrounds_dir=backgrounds_dir,
        masks_dir=masks_dir,
        output_dir=output_dir,
    )


def _validate_fixed_slots(value: Any) -> None:
    cfg = _require_mapping(value, "fixed_slots")
    _unit_pair(
        cfg.get("classification_roi_size_norm", [0.16, 0.20]),
        "fixed_slots.classification_roi_size_norm",
    )
    slots = cfg.get("slots")
    if not isinstance(slots, list) or len(slots) != 6:
        raise ConfigError("fixed_slots.slots must contain exactly six slots")
    seen: set[str] = set()
    for index, slot in enumerate(slots, start=1):
        item = _require_mapping(slot, f"fixed_slots.slots[{index}]")
        slot_id = str(item.get("slot_id", "")).strip()
        if not slot_id or slot_id in seen:
            raise ConfigError("fixed slot IDs must be non-empty and unique")
        seen.add(slot_id)
        center = item.get("center_norm")
        if not isinstance(center, (list, tuple)) or len(center) != 2:
            raise ConfigError(f"slot {slot_id} center_norm must contain two values")
        if not all(0.0 <= float(value) <= 1.0 for value in center):
            raise ConfigError(f"slot {slot_id} center_norm values must be in [0, 1]")
    min_slots = int(cfg.get("min_slots", 1))
    max_slots = int(cfg.get("max_slots", 6))
    if not 0 <= min_slots <= max_slots <= 6:
        raise ConfigError("fixed slot min/max values must satisfy 0 <= min <= max <= 6")
    if not bool(cfg.get("include_empty_combination", False)) and min_slots == 0:
        raise ConfigError("min_slots cannot be zero when the empty combination is disabled")


def _validate_allowed_region(value: Any) -> None:
    cfg = _require_mapping(value, "backgrounds.allowed_region")
    mode = str(cfg.get("mode", "")).strip().lower()
    if mode not in {"full_image", "normalized_polygons"}:
        raise ConfigError("allowed_region.mode must be full_image or normalized_polygons")
    if mode == "normalized_polygons":
        polygons = cfg.get("polygons")
        if not isinstance(polygons, list) or not polygons:
            raise ConfigError("normalized_polygons mode requires at least one polygon")
        for polygon in polygons:
            if not isinstance(polygon, list) or len(polygon) < 3:
                raise ConfigError("each allowed polygon must contain at least three points")
            for point in polygon:
                if not isinstance(point, (list, tuple)) or len(point) != 2:
                    raise ConfigError("allowed polygon points must contain x and y")
                if not all(0.0 <= float(value) <= 1.0 for value in point):
                    raise ConfigError("allowed polygon coordinates must be in [0, 1]")
