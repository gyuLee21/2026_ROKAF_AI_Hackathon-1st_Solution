"""Build the per-zone overview fire classification dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any

from bda_pipeline.core.config_loader import load_all_configs
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.vision.aruco_homography import (
    ArucoHomographyEstimator,
    detect_expected_markers,
)
from bda_pipeline.vision.facility_roi import FacilityRoiCropper
from bda_pipeline.vision.overview_map import OverviewMapBuilder
from bda_pipeline.vision.preprocess import ImagePreprocessor, load_image, save_image


class OverviewFireCropDatasetPreparer:
    def __init__(
        self,
        config: dict[str, Any],
        *,
        logger: logging.Logger | None = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("bda_pipeline.prepare_overview_fire_crops")
        event_cfg = config.get("event_pipeline", {})
        model_cfg = config.get("model_paths", {}).get("models", {}).get("overview_fire", {})
        fire_cfg = event_cfg.get("overview_fire", {})
        raw_roi_size = fire_cfg.get("roi_size_cm", [80, 80])
        if not isinstance(raw_roi_size, (list, tuple)) or len(raw_roi_size) != 2:
            raise ValueError("overview_fire.roi_size_cm must contain two values")
        self.cropper = FacilityRoiCropper(
            config["field_map"],
            scale_px_per_cm=float(event_cfg.get("map_scale_px_per_cm", 10)),
            roi_size_cm=(float(raw_roi_size[0]), float(raw_roi_size[1])),
            roi_overrides=fire_cfg.get("roi_overrides", {}),
            input_mode=str(model_cfg.get("input_mode", "square_pad")),
            pad_value=int(model_cfg.get("pad_value", 114)),
        )
        self.preprocessor = ImagePreprocessor(
            event_cfg.get("preprocessing", {}),
            logger=self.logger,
        )
        overview_cfg = event_cfg.get("overview", {})
        use_marker_corners = bool(overview_cfg.get("use_marker_corners", True))
        self.overview_builder = OverviewMapBuilder(
            field_map=config["field_map"],
            scale_px_per_cm=float(event_cfg.get("map_scale_px_per_cm", 10)),
            expected_aruco_ids=list(overview_cfg.get("expected_aruco_ids", [1, 2, 3, 4])),
            min_expected_markers=int(overview_cfg.get("min_expected_markers", 4)),
            use_marker_corners=use_marker_corners,
            logger=self.logger,
        )
        homography_cfg = config.get("homography", {})
        self.aruco = ArucoHomographyEstimator(
            field_map=config["field_map"],
            dictionary_name=homography_cfg.get("aruco_dictionary", "DICT_4X4_50"),
            min_markers=int(homography_cfg.get("min_markers", 4)),
            cache_file=Path(homography_cfg.get("cache_file", "data/archive/homography_cache.json")),
            use_marker_corners=use_marker_corners,
            logger=self.logger,
        )

    @staticmethod
    def _load_entries(manifest_path: Path, *, labeled: bool) -> list[dict[str, Any]]:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = raw.get("images") if isinstance(raw, dict) else None
        if not isinstance(entries, list) or not entries:
            raise ValueError("overview fire crop manifest must contain a non-empty images list")
        normalized: list[dict[str, Any]] = []
        for index, item in enumerate(entries):
            if not isinstance(item, dict):
                raise ValueError(f"images[{index}] must be an object")
            raw_image = item.get("image")
            group_id = str(item.get("group_id", "")).strip()
            input_space = str(item.get("input_space", "")).strip().lower()
            if not isinstance(raw_image, str) or not raw_image.strip():
                raise ValueError(f"images[{index}].image must be a path string")
            if not group_id:
                raise ValueError(f"images[{index}].group_id must not be empty")
            if input_space not in {"raw_overview", "bev"}:
                raise ValueError(
                    f"images[{index}].input_space must be raw_overview or bev"
                )
            image = Path(raw_image)
            if not image.is_absolute():
                image = manifest_path.parent / image
            image = image.resolve()
            if not image.is_file():
                raise FileNotFoundError(f"overview fire source image not found: {image}")
            raw_fire_labels = item.get("fire_labels")
            raw_fire_zones = item.get("fire_zones")
            if raw_fire_labels is None:
                if labeled and not isinstance(raw_fire_zones, list):
                    raise ValueError(
                        f"images[{index}] requires fire_labels or legacy fire_zones"
                    )
                if raw_fire_zones is not None and (
                    not isinstance(raw_fire_zones, list)
                    or not all(isinstance(zone, str) for zone in raw_fire_zones)
                ):
                    raise ValueError(f"images[{index}].fire_zones must be a string list")
                fire_labels = {str(zone): "fire1" for zone in (raw_fire_zones or [])}
            else:
                if not isinstance(raw_fire_labels, dict):
                    raise ValueError(f"images[{index}].fire_labels must be an object")
                fire_labels = {
                    str(zone): str(label).strip().lower()
                    for zone, label in raw_fire_labels.items()
                }
                invalid_labels = sorted(
                    label for label in fire_labels.values() if label not in {"fire1", "fire2"}
                )
                if invalid_labels:
                    raise ValueError(
                        f"images[{index}].fire_labels has invalid values: {invalid_labels}"
                    )
            normalized.append(
                {
                    "image": image,
                    "group_id": group_id,
                    "input_space": input_space,
                    "fire_labels": fire_labels,
                }
            )
        return normalized

    @staticmethod
    def _assign_splits(
        entries: list[dict[str, Any]],
        *,
        val_fraction: float,
        seed: int,
        labeled: bool,
    ) -> dict[str, str | None]:
        if not 0.0 <= val_fraction < 1.0:
            raise ValueError("val_fraction must be in [0, 1)")
        groups = sorted({str(item["group_id"]) for item in entries})
        if not labeled:
            return {group: None for group in groups}
        if val_fraction > 0 and len(groups) < 2:
            raise ValueError("at least two group_id values are required for train/val splitting")
        rng = random.Random(seed)
        rng.shuffle(groups)
        val_count = 0
        if val_fraction > 0:
            val_count = max(1, int(round(len(groups) * val_fraction)))
            val_count = min(val_count, len(groups) - 1)
        val_groups = set(groups[:val_count])
        return {group: "val" if group in val_groups else "train" for group in groups}

    def _to_bev(self, entry: dict[str, Any]):
        image = load_image(entry["image"])
        if entry["input_space"] == "bev":
            return image
        image = self.preprocessor.process(image)
        markers = detect_expected_markers(
            image,
            self.aruco,
            self.overview_builder.expected_aruco_ids,
            minimum_expected=self.overview_builder.min_expected_markers,
        )
        if not self.overview_builder.is_overview(markers):
            raise RuntimeError(
                f"raw overview requires all configured ArUco markers: {entry['image']}"
            )
        homography = self.overview_builder.estimate_observation_homography(
            markers,
            tuple(image.shape[:2]),
        )
        if homography is None:
            raise RuntimeError(f"failed to estimate overview homography: {entry['image']}")
        bev = self.overview_builder.warp_observation_to_bev(image, homography)
        if bev is None:
            raise RuntimeError(f"failed to warp overview to BEV: {entry['image']}")
        return bev

    def prepare(
        self,
        manifest_path: Path,
        out_dir: Path,
        *,
        labeled: bool = True,
        val_fraction: float = 0.20,
        seed: int = 42,
        overwrite: bool = False,
    ) -> Path:
        manifest_path = manifest_path.resolve()
        out_dir = out_dir.resolve()
        entries = self._load_entries(manifest_path, labeled=labeled)
        valid_zones = set(self.cropper.facility_zones)
        for entry in entries:
            unexpected = set(entry["fire_labels"]) - valid_zones
            if unexpected:
                raise ValueError(
                    f"unknown fire zones for {entry['image']}: {sorted(unexpected)}"
                )
        group_splits = self._assign_splits(
            entries,
            val_fraction=val_fraction,
            seed=seed,
            labeled=labeled,
        )
        records: list[dict[str, Any]] = []
        hashes_by_split: dict[str, set[str]] = {"train": set(), "val": set()}
        class_counts: dict[str, dict[str, int]] = {
            "train": {"fire1": 0, "fire2": 0, "nonfire": 0},
            "val": {"fire1": 0, "fire2": 0, "nonfire": 0},
        }
        for image_index, entry in enumerate(entries, start=1):
            bev = self._to_bev(entry)
            crops = self.cropper.extract(
                bev,
                source_overview_id=entry["image"].stem,
                map_version=0,
            )
            split = group_splits[str(entry["group_id"])]
            for crop in crops:
                label = entry["fire_labels"].get(crop.zone, "nonfire")
                stem = f"{image_index:06d}_{entry['image'].stem}__{crop.zone}.png"
                relative = (
                    Path("unlabeled") / stem
                    if not labeled
                    else Path(str(split)) / label / stem
                )
                output_path = out_dir / relative
                if output_path.exists() and not overwrite:
                    raise FileExistsError(
                        f"overview fire crop already exists: {output_path}; use --overwrite"
                    )
                if not save_image(output_path, crop.image):
                    raise RuntimeError(f"failed to save overview fire crop: {output_path}")
                digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
                if labeled:
                    assert split in {"train", "val"}
                    other = "val" if split == "train" else "train"
                    if digest in hashes_by_split[other]:
                        raise ValueError(
                            f"identical crop leaked across train/val: {output_path}"
                        )
                    hashes_by_split[split].add(digest)
                    class_counts[split][label] += 1
                records.append(
                    {
                        "source": str(entry["image"]),
                        "input_space": entry["input_space"],
                        "group_id": entry["group_id"],
                        "split": split,
                        "zone": crop.zone,
                        "crop_index": crop.crop_index,
                        "label": label if labeled else None,
                        "output": str(output_path),
                        "world_bbox_cm": list(crop.world_bbox_cm),
                        "bev_bbox_xyxy": list(crop.bev_bbox_xyxy),
                        "padding_ltrb": list(crop.padding_ltrb),
                        "sha256": digest,
                    }
                )
        if labeled:
            required_splits = ["train", "val"] if val_fraction > 0 else ["train"]
            for split in required_splits:
                missing = [label for label, count in class_counts[split].items() if count == 0]
                if missing:
                    raise ValueError(
                        f"overview fire dataset has empty classes in {split}: {missing}"
                    )
        payload = {
            "tool": "bda_pipeline.app.prepare_overview_fire_crops",
            "mode": "labeled" if labeled else "unlabeled",
            "source_manifest": str(manifest_path),
            "output": str(out_dir),
            "classes": ["fire1", "fire2", "nonfire"],
            "roi_size_cm": list(self.cropper.roi_size_cm),
            "scale_px_per_cm": self.cropper.scale_px_per_cm,
            "input_mode": self.cropper.input_mode,
            "pad_value": self.cropper.pad_value,
            "val_fraction": val_fraction if labeled else None,
            "seed": seed,
            "group_splits": group_splits,
            "class_counts": class_counts if labeled else None,
            "crop_count": len(records),
            "records": records,
        }
        return atomic_write_json(out_dir / "crop_manifest.json", payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create mission-equivalent FA-01..FA-06 fire classification crops"
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/datasets/overview_fire"))
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--mode", choices=("labeled", "unlabeled"), default="labeled")
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_all_configs(args.config)
    preparer = OverviewFireCropDatasetPreparer(config)
    manifest = preparer.prepare(
        args.manifest,
        args.out,
        labeled=args.mode == "labeled",
        val_fraction=args.val_fraction,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(f"overview fire classification crops: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
