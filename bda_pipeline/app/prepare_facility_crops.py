"""Extract facility crops before manual normal/damage classification labeling."""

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
    pad_image_to_square,
    select_center_nearest_building_bbox,
)
from bda_pipeline.detectors.factory import make_facility_building_detector
from bda_pipeline.io.json_store import atomic_write_json, read_json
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
        self.margin_ratio = float(closeup_cfg.get("bbox_margin_ratio", 0.0))
        self.fallback_mode = str(closeup_cfg.get("fallback_mode", "center_crop")).strip().lower()
        self.fallback_ratio = float(closeup_cfg.get("fallback_center_crop_ratio", 0.60))
        self.class_names = _ordered_condition_classes(config)
        condition_cfg = config.get("model_paths", {}).get("models", {}).get(
            "facility_condition", {}
        )
        self.input_mode = str(condition_cfg.get("input_mode", "square_pad")).strip().lower()
        self.pad_value = int(condition_cfg.get("pad_value", 114))
        if self.input_mode not in {"square_pad", "raw"}:
            raise ValueError("facility_condition input_mode must be square_pad or raw")
        if not 0 <= self.pad_value <= 255:
            raise ValueError("facility_condition pad_value must be between 0 and 255")

    def prepare(self, source: Path, out_dir: Path, *, overwrite: bool = False) -> Path:
        """Backward-compatible labeled-folder preparation entry point."""
        return self.prepare_labeled(source, out_dir, overwrite=overwrite)

    def prepare_labeled(self, source: Path, out_dir: Path, *, overwrite: bool = False) -> Path:
        """Prepare crops when full-frame inputs already have split/class folders."""
        source = source.resolve()
        out_dir = out_dir.resolve()
        self._validate_paths(source, out_dir)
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
                    records.extend(
                        self._prepare_image(
                            image_path=image_path,
                            output_dir=out_dir / split / class_name / relative.parent,
                            output_stem=relative.stem,
                            split=split,
                            class_name=class_name,
                            overwrite=overwrite,
                        )
                    )
        return self._write_manifest(
            source=source,
            out_dir=out_dir,
            mode="labeled",
            records=records,
        )

    def prepare_unlabeled(
        self,
        source: Path,
        out_dir: Path,
        *,
        overwrite: bool = False,
        append: bool = False,
    ) -> Path:
        """Extract reviewable crops before a human assigns normal/damage labels."""
        source = source.resolve()
        out_dir = out_dir.resolve()
        self._validate_paths(source, out_dir)
        manifest_path = out_dir / "crop_manifest.json"
        existing_records: list[dict[str, Any]] = []
        manifest_sources: list[str] = []
        if append and manifest_path.is_file():
            existing_manifest = read_json(manifest_path)
            if existing_manifest.get("mode") != "unlabeled":
                raise ValueError("can only append to an unlabeled facility crop manifest")
            existing_records = list(existing_manifest.get("records", []))
            manifest_sources = [
                str(value)
                for value in existing_manifest.get(
                    "sources",
                    [existing_manifest.get("source")],
                )
                if value
            ]
        if source.is_file():
            images = [source] if source.suffix.lower() in IMAGE_SUFFIXES else []
            relative_root = source.parent
        elif source.is_dir():
            images = sorted(
                path
                for path in source.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
            relative_root = source
        else:
            raise FileNotFoundError(f"facility close-up source not found: {source}")
        if not images:
            raise FileNotFoundError(f"no facility close-up images found: {source}")

        records: list[dict[str, Any]] = []
        for image_path in images:
            relative = image_path.relative_to(relative_root).with_suffix(".png")
            flattened_stem = "__".join(relative.with_suffix("").parts)
            records.extend(
                self._prepare_image(
                    image_path=image_path,
                    output_dir=out_dir / "raw",
                    output_stem=flattened_stem,
                    split=None,
                    class_name=None,
                    overwrite=overwrite,
                )
            )
        source_text = str(source)
        if source_text not in manifest_sources:
            manifest_sources.append(source_text)
        return self._write_manifest(
            source=source,
            out_dir=out_dir,
            mode="unlabeled",
            records=existing_records + records,
            sources=manifest_sources,
        )

    @staticmethod
    def _validate_paths(source: Path, out_dir: Path) -> None:
        if source == out_dir:
            raise ValueError("source and output classification crop paths must differ")
        if source.is_dir() and out_dir.is_relative_to(source):
            raise ValueError("output must not be inside the source directory")

    def _write_manifest(
        self,
        *,
        source: Path,
        out_dir: Path,
        mode: str,
        records: list[dict[str, Any]],
        sources: list[str] | None = None,
    ) -> Path:
        manifest_sources = sources or [str(source)]
        payload = {
            "tool": "bda_pipeline.app.prepare_facility_crops",
            "mode": mode,
            "source": manifest_sources[0],
            "sources": manifest_sources,
            "output": str(out_dir),
            "classes": self.class_names,
            "bbox_margin_ratio": self.margin_ratio,
            "fallback_mode": self.fallback_mode,
            "fallback_center_crop_ratio": self.fallback_ratio,
            "selection_policy": "center_nearest",
            "classification_input_mode": self.input_mode,
            "classification_pad_value": self.pad_value,
            "max_crops_per_image": 1,
            "source_image_count": len({record["source"] for record in records}),
            "crop_count": len(records),
            "image_count": len(records),
            "fallback_count": sum(bool(record["fallback_used"]) for record in records),
            "records": records,
        }
        return atomic_write_json(out_dir / "crop_manifest.json", payload)

    def _prepare_image(
        self,
        *,
        image_path: Path,
        output_dir: Path,
        output_stem: str,
        split: str | None,
        class_name: str | None,
        overwrite: bool,
    ) -> list[dict[str, Any]]:
        image = self.preprocessor.process(load_image(image_path))
        height, width = image.shape[:2]
        candidates = self.building_detector.predict_raw(image, image_path.name)
        selection = select_center_nearest_building_bbox(candidates, width, height)
        if selection is None:
            crop_bbox = (
                (0.0, 0.0, float(width), float(height))
                if self.fallback_mode == "full_frame"
                else make_center_crop_bbox(width, height, self.fallback_ratio)
            )
            prepared = [(None, None, crop_bbox, "fallback")]
        else:
            detection, selected_bbox = selection
            prepared = [
                (
                    detection,
                    selected_bbox,
                    expand_bbox_with_margin(
                        selected_bbox,
                        self.margin_ratio,
                        width,
                        height,
                    ),
                    "center_nearest",
                )
            ]

        records: list[dict[str, Any]] = []
        for crop_index, (detection, selected_bbox, crop_bbox, selection_reason) in enumerate(
            prepared,
            start=1,
        ):
            output_path = output_dir / f"{output_stem}__crop{crop_index:02d}.png"
            if output_path.exists() and not overwrite:
                raise FileExistsError(
                    f"prepared crop already exists: {output_path}; use --overwrite to replace"
                )
            crop = crop_image_by_bbox(image, crop_bbox)
            if self.input_mode == "square_pad":
                classification_input, padding = pad_image_to_square(crop, self.pad_value)
            else:
                classification_input, padding = crop, (0, 0, 0, 0)
            if not save_image(output_path, classification_input):
                raise RuntimeError(
                    f"failed to save facility classification crop: {output_path}"
                )
            records.append(
                {
                    "source": str(image_path),
                    "output": str(output_path),
                    "split": split,
                    "class_name": class_name,
                    "crop_index": crop_index,
                    "selection_reason": selection_reason,
                    "selected_confidence": (
                        float(detection.confidence) if detection is not None else None
                    ),
                    "building_candidate_count": len(candidates),
                    "building_candidates": [candidate.to_dict() for candidate in candidates],
                    "selected_bbox": selected_bbox,
                    "crop_bbox": crop_bbox,
                    "raw_crop_shape_hw": list(crop.shape[:2]),
                    "classification_input_shape_hw": list(classification_input.shape[:2]),
                    "classification_padding_ltrb": list(padding),
                    "fallback_used": detection is None,
                }
            )
        return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract the single center-nearest building used by mission inference "
            "into a flat raw folder for classification labeling."
        )
    )
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument(
        "--mode",
        choices=("unlabeled", "labeled"),
        default="unlabeled",
        help=(
            "unlabeled: extract crops first, then label them; labeled: preserve an "
            "existing train/val/damage|normal folder contract"
        ),
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--append",
        action="store_true",
        help="append new unlabeled crops to the existing raw folder and manifest",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logger = logging.getLogger("bda_pipeline.prepare_facility_crops")
    config = load_all_configs(args.config)
    config.setdefault("pipeline", {})["dummy_if_model_missing"] = False
    detector = make_facility_building_detector(config, logger)
    detector.warmup()
    preparer = FacilityCropDatasetPreparer(
        config,
        detector,
        logger=logger,
    )
    if args.mode == "unlabeled":
        out_dir = args.out or Path("data/labeling/dataset3_damage_only")
        manifest = preparer.prepare_unlabeled(
            args.source,
            out_dir,
            overwrite=args.overwrite,
            append=args.append,
        )
    else:
        if args.append:
            raise ValueError("--append is only supported with --mode unlabeled")
        out_dir = args.out or Path("data/datasets/facility_condition")
        manifest = preparer.prepare_labeled(args.source, out_dir, overwrite=args.overwrite)
    print(f"facility classification crops: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
