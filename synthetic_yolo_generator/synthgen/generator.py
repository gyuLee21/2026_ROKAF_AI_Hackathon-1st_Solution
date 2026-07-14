"""End-to-end synthetic image generation and validation."""

from __future__ import annotations

import itertools
import json
import os
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from .assets import CutoutAsset, CutoutLibrary
from .config import ClassSpec, GeneratorConfig, load_generator_config
from .image_ops import (
    BackgroundImage,
    RenderedCutout,
    bbox_to_yolo,
    compose_rgb,
    draw_preview,
    load_background,
    make_allowed_mask,
    render_cutout,
    save_png,
)


class CandidateRejected(RuntimeError):
    """Raised when a candidate image cannot satisfy all placement rules."""


@dataclass(frozen=True)
class Placement:
    class_spec: ClassSpec
    asset: CutoutAsset
    rendered: RenderedCutout
    canvas_xy: tuple[int, int]
    bbox: tuple[int, int, int, int]
    placement_type: str
    slot_id: str | None
    requested_center: tuple[float, float]
    actual_center: tuple[float, float]
    fit_box: tuple[int, int]
    attempts: int


@dataclass(frozen=True)
class PreflightReport:
    task: str
    backgrounds: int
    variants_by_class: dict[str, int]
    warnings: tuple[str, ...]

    def to_text(self) -> str:
        variants = ", ".join(f"{name}={count}" for name, count in self.variants_by_class.items())
        lines = [
            f"[preflight] task={self.task}",
            f"[preflight] backgrounds={self.backgrounds}",
            f"[preflight] cutout_variants: {variants}",
        ]
        lines.extend(f"[preflight warning] {warning}" for warning in self.warnings)
        return "\n".join(lines)


@dataclass(frozen=True)
class GenerationSummary:
    task: str
    accepted: int
    rejected: int
    train: int
    val: int
    output_dir: Path

    def to_text(self) -> str:
        return (
            f"[complete] task={self.task} accepted={self.accepted} rejected={self.rejected} "
            f"train={self.train} val={self.val} output={self.output_dir}"
        )


class SyntheticDatasetGenerator:
    """Generate low-alt YOLO labels or overview scenes for shared ROI cropping."""

    def __init__(self, config_path: str | Path, expected_task: str | None = None):
        self.config: GeneratorConfig = load_generator_config(config_path, expected_task)
        self.raw = self.config.raw
        self.generation_cfg = self.raw["generation"]
        self.quality_cfg = self.raw["quality"]
        self.variant_cfg = self.raw.get("variants", {})
        self.background_cfg = self.raw.get("backgrounds", {})
        self.output_cfg = self.raw["output"]
        self.alpha_threshold = int(self.quality_cfg.get("alpha_threshold", 8))
        self.scale_min = float(self.quality_cfg.get("scale_min", 0.9))
        self.scale_max = float(self.quality_cfg.get("scale_max", 1.1))
        self.compress_level = int(self.quality_cfg.get("png_compress_level", 0))
        self.master_rng = random.Random(int(self.raw.get("seed", 42)))
        self.backgrounds: tuple[Path, ...] = ()
        self.library: CutoutLibrary | None = None
        self.background_usage: Counter[str] = Counter()
        self.class_usage: Counter[str] = Counter()
        self.combination_usage: Counter[str] = Counter()
        self.scene_usage: Counter[str] = Counter()
        self.background_splits: dict[Path, str] = {}
        self._preflight_report: PreflightReport | None = None
        self._reject_count = 0
        self.scene_manifest_entries: list[dict[str, Any]] = []

    def preflight(self) -> PreflightReport:
        if self._preflight_report is not None:
            return self._preflight_report
        self._assert_paths_inside_root()
        if not self.config.backgrounds_dir.is_dir():
            raise FileNotFoundError(f"background directory not found: {self.config.backgrounds_dir}")
        if not self.config.masks_dir.is_dir():
            raise FileNotFoundError(f"mask directory not found: {self.config.masks_dir}")

        extensions = {
            f".{str(value).lower().lstrip('.')}"
            for value in self.background_cfg.get("extensions", ["png", "jpg", "jpeg"])
        }
        self.backgrounds = tuple(
            sorted(
                path
                for path in self.config.backgrounds_dir.iterdir()
                if path.is_file() and path.suffix.lower() in extensions
            )
        )
        if not self.backgrounds:
            raise ValueError(
                f"no background images found in {self.config.backgrounds_dir}; "
                f"supported extensions={sorted(extensions)}"
            )
        val_fraction = float(self.raw.get("split", {}).get("val_fraction", 0.2))
        if val_fraction > 0 and len(self.backgrounds) < 2:
            raise ValueError(
                "at least two source backgrounds are required when validation is enabled; "
                "train/val are split by original background capture"
            )
        # Decode every source once now so a corrupt image cannot fail halfway
        # through a long generation run.
        for background_path in self.backgrounds:
            load_background(background_path)

        self.library = CutoutLibrary(
            classes=self.config.classes,
            alpha_threshold=self.alpha_threshold,
            min_variants=int(self.variant_cfg.get("min_variants_per_class", 3)),
            prefer_unique_within_image=bool(
                self.variant_cfg.get("prefer_unique_within_image", True)
            ),
            balance_usage=bool(self.variant_cfg.get("balance_usage", True)),
        )
        variants = {
            class_name: len(assets)
            for class_name, assets in self.library.assets_by_class.items()
        }
        warnings: list[str] = []
        allowed_mode = str(
            self.background_cfg.get("allowed_region", {}).get("mode", "full_image")
        ).lower()
        if self.config.task == "low_alt_hazards" and allowed_mode == "full_image":
            masks = [path for path in self.config.masks_dir.glob("*.png") if path.is_file()]
            if not masks:
                warnings.append(
                    "Low-altitude hazard placement currently allows the full image. Add a same-stem PNG mask "
                    "(white=allowed, black=forbidden) for runway/taxiway-only placement."
                )
        if self.config.task == "overview_fire":
            warnings.append(
                "Default FA/RW/TW geometry assumes a field-aligned top-view/BEV background."
            )
        self._preflight_report = PreflightReport(
            task=self.config.task,
            backgrounds=len(self.backgrounds),
            variants_by_class=variants,
            warnings=tuple(warnings),
        )
        return self._preflight_report

    def run(self, count_override: int | None = None) -> GenerationSummary:
        self.preflight()
        assert self.library is not None
        target = int(
            self.generation_cfg["image_count"] if count_override is None else count_override
        )
        if target <= 0:
            raise ValueError("generation count must be greater than zero")
        self._prepare_output()

        val_fraction = float(self.raw.get("split", {}).get("val_fraction", 0.2))
        val_count = int(round(target * val_fraction))
        if target > 1 and val_fraction > 0:
            val_count = max(1, val_count)
        val_count = min(val_count, max(0, target - 1))
        train_count = target - val_count
        self._assign_background_splits(val_fraction)
        max_image_attempts = int(self.generation_cfg.get("max_attempts_per_image", 50))

        accepted = 0
        for output_index in range(1, target + 1):
            last_error: Exception | None = None
            for candidate_attempt in range(1, max_image_attempts + 1):
                candidate_seed = self.master_rng.getrandbits(63)
                rng = random.Random(candidate_seed)
                try:
                    split = "train" if output_index <= train_count else "val"
                    candidate = self._build_candidate(rng, candidate_seed, split)
                    self._write_candidate(candidate, output_index, split)
                    self._commit_candidate(candidate)
                    accepted += 1
                    print(
                        f"[generated] {accepted}/{target} split={split} "
                        f"background={candidate['background'].path.name}"
                    )
                    break
                except CandidateRejected as exc:
                    last_error = exc
                    self._reject_count += 1
                    self._write_rejection(output_index, candidate_attempt, candidate_seed, str(exc))
            else:
                raise RuntimeError(
                    f"failed to generate output {output_index} after {max_image_attempts} candidates: "
                    f"{last_error}"
                )

        self._write_data_yaml()
        self._write_manifest(accepted, train_count, val_count)
        self._final_audit(target, train_count, val_count)
        return GenerationSummary(
            task=self.config.task,
            accepted=accepted,
            rejected=self._reject_count,
            train=train_count,
            val=val_count,
            output_dir=self.config.output_dir,
        )

    def _assert_paths_inside_root(self) -> None:
        root = self.config.root
        for label, path in (
            ("backgrounds", self.config.backgrounds_dir),
            ("masks", self.config.masks_dir),
            ("output", self.config.output_dir),
            *((f"cutouts.{spec.name}", spec.cutout_dir) for spec in self.config.classes),
        ):
            try:
                path.relative_to(root)
            except ValueError as exc:
                raise ValueError(
                    f"{label} must stay inside the independent generator root {root}: {path}"
                ) from exc

    def _prepare_output(self) -> None:
        output = self.config.output_dir
        image_root = "scenes" if self.config.task == "overview_fire" else "images"
        paths = [
            output / image_root / "train",
            output / image_root / "val",
            output / "metadata" / "train",
            output / "metadata" / "val",
            output / "previews" / "train",
            output / "previews" / "val",
            output / "rejected",
        ]
        if self.config.task != "overview_fire":
            paths.extend((output / "labels" / "train", output / "labels" / "val"))
        for path in paths:
            path.mkdir(parents=True, exist_ok=True)
        existing = list((output / image_root).glob("*/*.png"))
        if existing and not bool(self.output_cfg.get("overwrite", False)):
            raise FileExistsError(
                f"output already contains generated PNG files. Move or clear it first: {output}"
            )

    def _assign_background_splits(self, val_fraction: float) -> None:
        backgrounds = list(self.backgrounds)
        if len(backgrounds) < 2 and val_fraction > 0:
            raise ValueError("at least two source backgrounds are required for leakage-free train/val splits")
        rng = random.Random(int(self.raw.get("seed", 42)) ^ 0x5A17)
        rng.shuffle(backgrounds)
        val_backgrounds = 0
        if val_fraction > 0 and len(backgrounds) > 1:
            val_backgrounds = max(1, int(round(len(backgrounds) * val_fraction)))
            val_backgrounds = min(val_backgrounds, len(backgrounds) - 1)
        val_set = set(backgrounds[:val_backgrounds])
        self.background_splits = {
            path: "val" if path in val_set else "train" for path in backgrounds
        }

    def _select_background(self, rng: random.Random, split: str) -> Path:
        eligible = [path for path in self.backgrounds if self.background_splits.get(path) == split]
        if not eligible:
            raise CandidateRejected(f"no source background assigned to split={split}")
        minimum = min(self.background_usage[str(path)] for path in eligible)
        choices = [
            path for path in eligible if self.background_usage[str(path)] == minimum
        ]
        return rng.choice(choices)

    def _build_candidate(self, rng: random.Random, seed: int, split: str) -> dict[str, Any]:
        assert self.library is not None
        background_path = self._select_background(rng, split)
        background = load_background(background_path)
        allowed_mask, allowed_mask_path = make_allowed_mask(
            background.width,
            background.height,
            self.background_cfg.get("allowed_region", {"mode": "full_image"}),
            self.config.masks_dir,
            background_path.stem,
        )
        if not np.any(allowed_mask):
            raise CandidateRejected(f"allowed region is empty for {background_path.name}")

        tentative_assets: Counter[str] = Counter()
        tentative_classes: Counter[str] = Counter()
        used_assets: set[str] = set()
        placements: list[Placement] = []
        combo_key: str | None = None
        scene_type = "overview_fire"

        if self.config.task == "overview_fire":
            combo = self._choose_fixed_combination(rng)
            combo_key = "+".join(slot["slot_id"] for slot in combo) or "EMPTY"
            scene_type = "fire" if combo else "empty"
            fixed_spec = self.config.fixed_classes[0]
            for slot in combo:
                asset = self.library.choose(
                    fixed_spec.name, rng, used_assets, tentative_assets
                )
                rendered, fit_box = self._render_asset_for_class(
                    fixed_spec, asset, background, rng
                )
                center = (
                    float(slot["center_norm"][0]) * background.width,
                    float(slot["center_norm"][1]) * background.height,
                )
                placement = self._placement_at_center(
                    fixed_spec,
                    asset,
                    rendered,
                    center,
                    fit_box,
                    placement_type="fixed",
                    slot_id=str(slot["slot_id"]),
                    attempts=1,
                    image_size=(background.width, background.height),
                )
                placements.append(placement)
                tentative_classes[fixed_spec.name] += 1

        if self.config.task == "low_alt_hazards":
            scene_type = self._choose_scene_type(rng)
        random_specs = self._random_class_sequence(rng, scene_type)
        occupancy = np.zeros((background.height, background.width), dtype=bool)
        random_placements: list[Placement] = []
        for spec in random_specs:
            asset = self.library.choose(spec.name, rng, used_assets, tentative_assets)
            rendered, fit_box = self._render_asset_for_class(spec, asset, background, rng)
            placement = self._place_random(
                spec,
                asset,
                rendered,
                fit_box,
                background,
                allowed_mask,
                occupancy,
                random_placements,
                rng,
            )
            random_placements.append(placement)
            placements.append(placement)
            tentative_classes[spec.name] += 1
            self._add_to_occupancy(occupancy, placement)

        composite, changed_mask = compose_rgb(background.rgb, placements)
        self._validate_candidate(
            background,
            composite,
            changed_mask,
            placements,
            random_placements,
            allowed_mask,
            expected_random_count=len(random_specs),
            required_random_classes={spec.name for spec in random_specs}
            if bool(self.generation_cfg.get("require_all_random_classes", False))
            else set(),
        )
        return {
            "seed": seed,
            "background": background,
            "allowed_mask_path": allowed_mask_path,
            "placements": placements,
            "random_placements": random_placements,
            "composite": composite,
            "changed_mask": changed_mask,
            "tentative_assets": tentative_assets,
            "tentative_classes": tentative_classes,
            "combo_key": combo_key,
            "scene_type": scene_type,
        }

    def _render_asset_for_class(
        self,
        spec: ClassSpec,
        asset: CutoutAsset,
        background: BackgroundImage,
        rng: random.Random,
    ) -> tuple[RenderedCutout, tuple[int, int]]:
        fit_box = (
            max(1, int(round(spec.base_fit_box_norm[0] * background.width))),
            max(1, int(round(spec.base_fit_box_norm[1] * background.height))),
        )
        random_scale = rng.uniform(self.scale_min, self.scale_max)
        return (
            render_cutout(asset.rgba, fit_box, random_scale, self.alpha_threshold),
            fit_box,
        )

    def _placement_at_center(
        self,
        spec: ClassSpec,
        asset: CutoutAsset,
        rendered: RenderedCutout,
        center: tuple[float, float],
        fit_box: tuple[int, int],
        placement_type: str,
        slot_id: str | None,
        attempts: int,
        image_size: tuple[int, int],
    ) -> Placement:
        local_x0, local_y0, local_x1, local_y1 = rendered.local_bbox
        local_center = ((local_x0 + local_x1) / 2.0, (local_y0 + local_y1) / 2.0)
        x = int(round(center[0] - local_center[0]))
        y = int(round(center[1] - local_center[1]))
        image_w, image_h = image_size
        if x < 0 or y < 0 or x + rendered.width > image_w or y + rendered.height > image_h:
            raise CandidateRejected(
                f"{placement_type} object does not fit image: class={spec.name}, center={center}"
            )
        bbox = (
            x + local_x0,
            y + local_y0,
            x + local_x1,
            y + local_y1,
        )
        actual_center = ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
        return Placement(
            class_spec=spec,
            asset=asset,
            rendered=rendered,
            canvas_xy=(x, y),
            bbox=bbox,
            placement_type=placement_type,
            slot_id=slot_id,
            requested_center=center,
            actual_center=actual_center,
            fit_box=fit_box,
            attempts=attempts,
        )

    def _place_random(
        self,
        spec: ClassSpec,
        asset: CutoutAsset,
        rendered: RenderedCutout,
        fit_box: tuple[int, int],
        background: BackgroundImage,
        allowed_mask: np.ndarray,
        occupancy: np.ndarray,
        existing: list[Placement],
        rng: random.Random,
    ) -> Placement:
        max_attempts = int(self.generation_cfg.get("max_attempts_per_object", 100))
        for attempt in range(1, max_attempts + 1):
            center = (float(rng.randrange(background.width)), float(rng.randrange(background.height)))
            try:
                placement = self._placement_at_center(
                    spec,
                    asset,
                    rendered,
                    center,
                    fit_box,
                    placement_type="random",
                    slot_id=None,
                    attempts=attempt,
                    image_size=(background.width, background.height),
                )
            except CandidateRejected:
                continue
            x, y = placement.canvas_xy
            h, w = rendered.collision_mask.shape
            allowed_roi = allowed_mask[y : y + h, x : x + w]
            if np.any(rendered.collision_mask & ~allowed_roi):
                continue
            if self._bbox_might_overlap(placement.bbox, existing):
                occupancy_roi = occupancy[y : y + h, x : x + w]
                if np.any(rendered.collision_mask & occupancy_roi):
                    continue
            return placement
        raise CandidateRejected(
            f"could not place class '{spec.name}' after {max_attempts} attempts"
        )

    @staticmethod
    def _bbox_might_overlap(
        bbox: tuple[int, int, int, int], existing: list[Placement]
    ) -> bool:
        x0, y0, x1, y1 = bbox
        for item in existing:
            ax0, ay0, ax1, ay1 = item.bbox
            if x0 < ax1 and x1 > ax0 and y0 < ay1 and y1 > ay0:
                return True
        return False

    @staticmethod
    def _add_to_occupancy(occupancy: np.ndarray, placement: Placement) -> None:
        x, y = placement.canvas_xy
        h, w = placement.rendered.collision_mask.shape
        occupancy[y : y + h, x : x + w] |= placement.rendered.collision_mask

    def _choose_scene_type(self, rng: random.Random) -> str:
        scene_types = list(
            self.generation_cfg.get(
                "scene_types", ["empty", "uxo_only", "crater_only", "mixed"]
            )
        )
        minimum = min(self.scene_usage[scene_type] for scene_type in scene_types)
        return rng.choice(
            [scene_type for scene_type in scene_types if self.scene_usage[scene_type] == minimum]
        )

    def _random_class_sequence(self, rng: random.Random, scene_type: str) -> list[ClassSpec]:
        if self.config.task == "overview_fire" or scene_type == "empty":
            return []
        all_specs = list(self.config.random_classes)
        uxo_specs = [spec for spec in all_specs if spec.name in {"cluster", "dumb", "missile"}]
        crater_specs = [spec for spec in all_specs if spec.name.startswith("crater_")]
        if scene_type == "uxo_only":
            specs = uxo_specs
        elif scene_type == "crater_only":
            specs = crater_specs
        elif scene_type == "mixed":
            specs = all_specs
        else:
            raise CandidateRejected(f"unsupported low-altitude scene type: {scene_type}")

        target = int(self.generation_cfg["random_objects_per_image"])
        if scene_type == "mixed":
            target = max(target, 2)
        sequence: list[ClassSpec] = []
        local: Counter[str] = Counter()
        if bool(self.generation_cfg.get("require_all_random_classes", True)):
            sequence.extend(specs)
            local.update(spec.name for spec in specs)
        elif scene_type == "mixed":
            selected_uxo = rng.choice(uxo_specs)
            selected_crater = rng.choice(crater_specs)
            sequence.extend((selected_uxo, selected_crater))
            local.update((selected_uxo.name, selected_crater.name))
        while len(sequence) < target:
            effective = {
                spec.name: self.class_usage[spec.name] + local[spec.name] for spec in specs
            }
            minimum = min(effective.values())
            candidates = [spec for spec in specs if effective[spec.name] == minimum]
            selected = rng.choice(candidates)
            sequence.append(selected)
            local[selected.name] += 1
        rng.shuffle(sequence)
        return sequence

    def _fixed_combinations(self) -> list[tuple[dict[str, Any], ...]]:
        cfg = self.raw["fixed_slots"]
        slots = list(cfg["slots"])
        minimum = int(cfg.get("min_slots", 1))
        maximum = int(cfg.get("max_slots", len(slots)))
        include_empty = bool(cfg.get("include_empty_combination", False))
        combinations: list[tuple[dict[str, Any], ...]] = []
        if include_empty and minimum == 0:
            combinations.append(())
        for size in range(max(1, minimum), maximum + 1):
            combinations.extend(itertools.combinations(slots, size))
        return combinations

    def _choose_fixed_combination(self, rng: random.Random) -> tuple[dict[str, Any], ...]:
        combinations = self._fixed_combinations()
        if not combinations:
            raise CandidateRejected("no valid fixed-slot combinations")
        presence_minimum = min(self.scene_usage["empty"], self.scene_usage["fire"])
        presence_choices = [
            scene_type
            for scene_type in ("empty", "fire")
            if self.scene_usage[scene_type] == presence_minimum
        ]
        selected_presence = rng.choice(presence_choices)
        combinations = [
            combo
            for combo in combinations
            if (selected_presence == "fire") == bool(combo)
        ]
        keyed = [
            ("+".join(slot["slot_id"] for slot in combo) or "EMPTY", combo)
            for combo in combinations
        ]
        minimum = min(self.combination_usage[key] for key, _ in keyed)
        choices = [combo for key, combo in keyed if self.combination_usage[key] == minimum]
        return rng.choice(choices)

    def _validate_candidate(
        self,
        background: BackgroundImage,
        composite: np.ndarray,
        changed_mask: np.ndarray,
        placements: list[Placement],
        random_placements: list[Placement],
        allowed_mask: np.ndarray,
        expected_random_count: int,
        required_random_classes: set[str],
    ) -> None:
        if len(random_placements) != expected_random_count:
            raise CandidateRejected(
                "random placement count mismatch: "
                f"expected={expected_random_count}, actual={len(random_placements)}"
            )
        if required_random_classes:
            present = {placement.class_spec.name for placement in random_placements}
            missing = required_random_classes - present
            if missing:
                raise CandidateRejected(f"required random classes missing: {sorted(missing)}")

        occupancy = np.zeros((background.height, background.width), dtype=bool)
        for placement in placements:
            x0, y0, x1, y1 = placement.bbox
            if not (0 <= x0 < x1 <= background.width and 0 <= y0 < y1 <= background.height):
                raise CandidateRejected(f"bbox outside image: {placement.bbox}")
            yolo = bbox_to_yolo(placement.bbox, background.width, background.height)
            if any(not 0.0 <= value <= 1.0 for value in yolo) or yolo[2] <= 0 or yolo[3] <= 0:
                raise CandidateRejected(f"invalid YOLO bbox: {yolo}")
            if placement.placement_type == "fixed":
                tolerance = float(self.raw["fixed_slots"].get("center_tolerance_px", 0.51))
                dx = abs(placement.actual_center[0] - placement.requested_center[0])
                dy = abs(placement.actual_center[1] - placement.requested_center[1])
                if dx > tolerance or dy > tolerance:
                    raise CandidateRejected(
                        f"fixed center mismatch slot={placement.slot_id}, error=({dx:.3f},{dy:.3f})"
                    )
                roi_size = self.raw["fixed_slots"].get(
                    "classification_roi_size_norm", [0.16, 0.20]
                )
                roi_width = float(roi_size[0]) * background.width
                roi_height = float(roi_size[1]) * background.height
                roi = (
                    placement.requested_center[0] - roi_width / 2.0,
                    placement.requested_center[1] - roi_height / 2.0,
                    placement.requested_center[0] + roi_width / 2.0,
                    placement.requested_center[1] + roi_height / 2.0,
                )
                if not (
                    placement.bbox[0] < roi[2]
                    and placement.bbox[2] > roi[0]
                    and placement.bbox[1] < roi[3]
                    and placement.bbox[3] > roi[1]
                ):
                    raise CandidateRejected(
                        f"fixed fire does not intersect classification ROI slot={placement.slot_id}"
                    )

        for placement in random_placements:
            x, y = placement.canvas_xy
            h, w = placement.rendered.collision_mask.shape
            mask = placement.rendered.collision_mask
            if np.any(mask & ~allowed_mask[y : y + h, x : x + w]):
                raise CandidateRejected(f"random object outside allowed region: {placement.class_spec.name}")
            if np.any(mask & occupancy[y : y + h, x : x + w]):
                raise CandidateRejected("random alpha masks overlap")
            occupancy[y : y + h, x : x + w] |= mask

        if bool(self.quality_cfg.get("verify_unchanged_background_pixels", True)):
            if not np.array_equal(composite[~changed_mask], background.rgb[~changed_mask]):
                raise CandidateRejected("background pixels changed outside the composited alpha masks")

    def _write_candidate(self, candidate: dict[str, Any], index: int, split: str) -> None:
        background: BackgroundImage = candidate["background"]
        placements: list[Placement] = candidate["placements"]
        composite: np.ndarray = candidate["composite"]
        prefix = str(self.output_cfg["prefix"])
        stem = f"{prefix}_{index:06d}"
        output = self.config.output_dir
        image_root = "scenes" if self.config.task == "overview_fire" else "images"
        image_path = output / image_root / split / f"{stem}.png"
        label_path = output / "labels" / split / f"{stem}.txt"
        metadata_path = output / "metadata" / split / f"{stem}.json"
        preview_path = output / "previews" / split / f"{stem}_preview.png"
        decimal_places = int(self.output_cfg.get("yolo_decimal_places", 8))

        label_lines: list[str] = []
        objects: list[dict[str, Any]] = []
        for placement in placements:
            yolo = bbox_to_yolo(placement.bbox, background.width, background.height)
            label_lines.append(
                f"{placement.class_spec.class_id} "
                + " ".join(f"{value:.{decimal_places}f}" for value in yolo)
            )
            relative_cutout = str(placement.asset.path.relative_to(self.config.root)).replace("\\", "/")
            obj: dict[str, Any] = {
                "class_id": placement.class_spec.class_id,
                "class_name": placement.class_spec.name,
                "cutout_file": relative_cutout,
                "placement_type": placement.placement_type,
                "scale": placement.rendered.scale,
                "source_size_px": list(placement.rendered.source_size),
                "rendered_size_px": list(placement.rendered.rendered_size),
                "fit_box_px": list(placement.fit_box),
                "bbox_xyxy_exclusive_px": list(placement.bbox),
                "yolo_xywh_normalized": list(yolo),
                "requested_center_px": list(placement.requested_center),
                "actual_center_px": list(placement.actual_center),
                "placement_attempts": placement.attempts,
            }
            if placement.slot_id is not None:
                obj["slot_id"] = placement.slot_id
            objects.append(obj)

        allowed_mask_path: Path | None = candidate["allowed_mask_path"]
        metadata = {
            "schema_version": 1,
            "task": self.config.task,
            "image": str(image_path.relative_to(self.config.root)).replace("\\", "/"),
            "label": (
                None
                if self.config.task == "overview_fire"
                else str(label_path.relative_to(self.config.root)).replace("\\", "/")
            ),
            "split": split,
            "background": str(background.path.relative_to(self.config.root)).replace("\\", "/"),
            "allowed_mask": (
                str(allowed_mask_path.relative_to(self.config.root)).replace("\\", "/")
                if allowed_mask_path is not None
                else None
            ),
            "seed": candidate["seed"],
            "width": background.width,
            "height": background.height,
            "output_format": "png",
            "png_compress_level": self.compress_level,
            "alpha_threshold": self.alpha_threshold,
            "bbox_convention": "xyxy_exclusive",
            "fixed_combination": candidate["combo_key"],
            "scene_type": candidate["scene_type"],
            "objects": objects,
        }

        temp_paths = {
            "image": image_path.with_name(image_path.name + ".tmp"),
            "metadata": metadata_path.with_name(metadata_path.name + ".tmp"),
            "preview": preview_path.with_name(preview_path.name + ".tmp"),
        }
        if self.config.task != "overview_fire":
            temp_paths["label"] = label_path.with_name(label_path.name + ".tmp")
        try:
            save_png(
                temp_paths["image"],
                composite,
                self.compress_level,
                icc_profile=background.icc_profile,
            )
            with Image.open(temp_paths["image"]) as verify_image:
                restored = np.asarray(verify_image.convert("RGB"), dtype=np.uint8)
            if restored.shape != composite.shape or not np.array_equal(restored, composite):
                raise CandidateRejected("saved PNG failed lossless pixel round-trip validation")
            if self.config.task != "overview_fire":
                temp_paths["label"].write_text("\n".join(label_lines) + "\n", encoding="utf-8")
            if bool(self.output_cfg.get("save_metadata", True)):
                temp_paths["metadata"].write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            if bool(self.output_cfg.get("save_preview", True)):
                draw_preview(composite, placements).save(
                    temp_paths["preview"],
                    format="PNG",
                    compress_level=self.compress_level,
                    optimize=False,
                )

            os.replace(temp_paths["image"], image_path)
            if self.config.task != "overview_fire":
                os.replace(temp_paths["label"], label_path)
            if bool(self.output_cfg.get("save_metadata", True)):
                os.replace(temp_paths["metadata"], metadata_path)
            if bool(self.output_cfg.get("save_preview", True)):
                os.replace(temp_paths["preview"], preview_path)
            if self.config.task == "overview_fire":
                self.scene_manifest_entries.append(
                    {
                        "image": str(image_path.relative_to(output)).replace("\\", "/"),
                        "fire_zones": sorted(
                            placement.slot_id
                            for placement in placements
                            if placement.slot_id is not None
                        ),
                        "group_id": str(background.path.relative_to(self.config.root)).replace(
                            "\\", "/"
                        ),
                        "input_space": "bev",
                        "split": split,
                    }
                )
        finally:
            for temp_path in temp_paths.values():
                if temp_path.exists():
                    temp_path.unlink()

    def _commit_candidate(self, candidate: dict[str, Any]) -> None:
        assert self.library is not None
        self.library.commit(candidate["tentative_assets"])
        self.class_usage.update(candidate["tentative_classes"])
        background: BackgroundImage = candidate["background"]
        self.background_usage[str(background.path)] += 1
        if candidate["combo_key"] is not None:
            self.combination_usage[str(candidate["combo_key"])] += 1
        self.scene_usage[str(candidate["scene_type"])] += 1

    def _write_rejection(
        self, output_index: int, attempt: int, seed: int, reason: str
    ) -> None:
        if not bool(self.output_cfg.get("save_rejected_reason", True)):
            return
        rejected_dir = self.config.output_dir / "rejected"
        rejected_dir.mkdir(parents=True, exist_ok=True)
        path = rejected_dir / f"candidate_{output_index:06d}_{attempt:03d}.json"
        payload = {
            "task": self.config.task,
            "output_index": output_index,
            "candidate_attempt": attempt,
            "seed": seed,
            "reason": reason,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _write_data_yaml(self) -> None:
        if self.config.task == "overview_fire":
            path = self.config.output_dir / "scene_manifest.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "task": "overview_fire",
                        "images": self.scene_manifest_entries,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            return
        payload = {
            "path": self.config.output_dir.as_posix(),
            "train": "images/train",
            "val": "images/val",
            "names": {spec.class_id: spec.name for spec in self.config.classes},
        }
        path = self.config.output_dir / "data.yaml"
        path.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )

    def _write_manifest(self, accepted: int, train: int, val: int) -> None:
        assert self.library is not None
        payload = {
            "schema_version": 1,
            "task": self.config.task,
            "config": str(self.config.path.relative_to(self.config.root)).replace("\\", "/"),
            "seed": int(self.raw.get("seed", 42)),
            "accepted": accepted,
            "rejected_candidates": self._reject_count,
            "splits": {"train": train, "val": val},
            "image_format": "png",
            "png_compress_level": self.compress_level,
            "classes": {spec.class_id: spec.name for spec in self.config.classes},
            "class_object_usage": dict(sorted(self.class_usage.items())),
            "cutout_variant_usage": self.library.usage_by_relative_path(self.config.root),
            "background_usage": {
                str(Path(path).relative_to(self.config.root)).replace("\\", "/"): count
                for path, count in sorted(self.background_usage.items())
            },
            "fixed_combination_usage": dict(sorted(self.combination_usage.items())),
            "scene_usage": dict(sorted(self.scene_usage.items())),
            "background_splits": {
                str(path.relative_to(self.config.root)).replace("\\", "/"): split
                for path, split in sorted(self.background_splits.items(), key=lambda item: str(item[0]))
            },
        }
        path = self.config.output_dir / "dataset_manifest.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _final_audit(self, target: int, train: int, val: int) -> None:
        output = self.config.output_dir
        expected = {"train": train, "val": val}
        image_root = "scenes" if self.config.task == "overview_fire" else "images"
        for split, expected_count in expected.items():
            images = sorted((output / image_root / split).glob("*.png"))
            metadata = sorted((output / "metadata" / split).glob("*.json"))
            labels = sorted((output / "labels" / split).glob("*.txt"))
            if len(images) != expected_count or (
                self.config.task != "overview_fire" and len(labels) != expected_count
            ):
                raise RuntimeError(
                    f"final pair count mismatch split={split}: images={len(images)}, "
                    f"labels={len(labels)}, expected={expected_count}"
                )
            if bool(self.output_cfg.get("save_metadata", True)) and len(metadata) != expected_count:
                raise RuntimeError(
                    f"final metadata count mismatch split={split}: {len(metadata)} != {expected_count}"
                )
            if self.config.task != "overview_fire" and (
                {path.stem for path in images} != {path.stem for path in labels}
            ):
                raise RuntimeError(f"image/label stems do not match for split={split}")
        total = sum(
            len(list((output / image_root / split).glob("*.png")))
            for split in ("train", "val")
        )
        if total != target:
            raise RuntimeError(f"final accepted image count mismatch: {total} != {target}")
        if self.config.task == "overview_fire":
            manifest = self.config.output_dir / "scene_manifest.json"
            if not manifest.is_file() or len(self.scene_manifest_entries) != target:
                raise RuntimeError("overview fire scene manifest count mismatch")
