"""Prepare facility condition classification crops from labeled close-up folders."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from bda_pipeline.core.config_loader import load_all_configs
from bda_pipeline.detectors.facility_crop import (
    crop_image_by_bbox,
    expand_bbox_with_margin,
    make_center_crop_bbox,
    select_largest_building_bbox,
)
from bda_pipeline.detectors.factory import make_facility_building_detector
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.vision.preprocess import ImagePreprocessor, load_image, save_image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _ordered_condition_classes(config: dict[str, Any]) -> list[str]:
    values = config.get("class_map", {}).get("facility_condition", {}).get("classes", {})
    indexed = {int(key): str(value) for key, value in values.items()}
    if sorted(indexed) != list(range(len(indexed))):
        raise ValueError("facility_condition class IDs must be contiguous from zero")
    return [indexed[index] for index in range(len(indexed))]


class FacilityCropDatasetPreparer:
    def __init__(
        self,
        config: dict[str, Any],
        building_detector,
        *,
        preprocessor: ImagePreprocessor | None = None,
        logger: logging.Logger | None = None,
    ):
        self.config = config
        self.building_detector = building_detector
        self.logger = logger or logging.getLogger("bda_pipeline.prepare_facility_crops")
        self.preprocessor = preprocessor or ImagePreprocessor(
            config.get("event_pipeline", {}).get("preprocessing", {}),
            logger=self.logger,
        )
        closeup_cfg = config.get("event_pipeline", {}).get("facility_closeup", {})
        self.margin_ratio = float(closeup_cfg.get("bbox_margin_ratio", 0.10))
        self.fallback_mode = str(closeup_cfg.get("fallback_mode", "center_crop")).strip().lower()
        self.fallback_ratio = float(closeup_cfg.get("fallback_center_crop_ratio", 0.60))
        self.class_names = _ordered_condition_classes(config)

    def prepare(self, source: Path, out_dir: Path, *, overwrite: bool = False) -> Path:
        source = source.resolve()
        out_dir = out_dir.resolve()
        if source == out_dir:
            raise ValueError("source and output classification dataset paths must differ")
        records: list[dict[str, Any]] = []
        for split in ("train", "val"):
            for class_name in self.class_names:
                class_source = source / split / class_name
                if not class_source.is_dir():
                    raise FileNotFoundError(f"missing source classification folder: {class_source}")
                images = sorted(
                    path
                    for path in class_source.rglob("*")
                    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                )
                if not images:
                    raise FileNotFoundError(f"no source images found: {class_source}")
                for image_path in images:
                    relative = image_path.relative_to(class_source).with_suffix(".png")
                    output_path = out_dir / split / class_name / relative
                    if output_path.exists() and not overwrite:
                        raise FileExistsError(
                            f"prepared crop already exists: {output_path}; use --overwrite to replace"
                        )
                    records.append(
                        self._prepare_one(
                            image_path=image_path,
                            output_path=output_path,
                            split=split,
                            class_name=class_name,
                        )
                    )
        payload = {
            "tool": "bda_pipeline.app.prepare_facility_crops",
            "source": str(source),
            "output": str(out_dir),
            "classes": self.class_names,
            "bbox_margin_ratio": self.margin_ratio,
            "fallback_mode": self.fallback_mode,
            "fallback_center_crop_ratio": self.fallback_ratio,
            "image_count": len(records),
            "fallback_count": sum(bool(record["fallback_used"]) for record in records),
            "records": records,
        }
        return atomic_write_json(out_dir / "crop_manifest.json", payload)

    def _prepare_one(
        self,
        *,
        image_path: Path,
        output_path: Path,
        split: str,
        class_name: str,
    ) -> dict[str, Any]:
        image = self.preprocessor.process(load_image(image_path))
        height, width = image.shape[:2]
        candidates = self.building_detector.predict_raw(image, image_path.name)
        selection = select_largest_building_bbox(candidates, width, height)
        if selection is None:
            selected_bbox = None
            crop_bbox = (
                (0.0, 0.0, float(width), float(height))
                if self.fallback_mode == "full_frame"
                else make_center_crop_bbox(width, height, self.fallback_ratio)
            )
        else:
            _, selected_bbox = selection
            crop_bbox = expand_bbox_with_margin(
                selected_bbox,
                self.margin_ratio,
                width,
                height,
            )
        crop = crop_image_by_bbox(image, crop_bbox)
        if not save_image(output_path, crop):
            raise RuntimeError(f"failed to save facility classification crop: {output_path}")
        return {
            "source": str(image_path),
            "output": str(output_path),
            "split": split,
            "class_name": class_name,
            "building_candidate_count": len(candidates),
            "building_candidates": [candidate.to_dict() for candidate in candidates],
            "selected_bbox": selected_bbox,
            "crop_bbox": crop_bbox,
            "fallback_used": selection is None,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create normal/damage classification crops with the operational "
            "undistort, largest-building, and margin policy."
        )
    )
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", default="data/datasets/facility_condition", type=Path)
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logger = logging.getLogger("bda_pipeline.prepare_facility_crops")
    config = load_all_configs(args.config)
    config.setdefault("pipeline", {})["dummy_if_model_missing"] = False
    detector = make_facility_building_detector(config, logger)
    detector.warmup()
    manifest = FacilityCropDatasetPreparer(config, detector, logger=logger).prepare(
        args.source,
        args.out,
        overwrite=args.overwrite,
    )
    print(f"facility classification crops: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
