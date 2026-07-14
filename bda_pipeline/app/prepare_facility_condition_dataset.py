"""Build a reproducible facility damage/normal classification dataset."""

from __future__ import annotations

import argparse
import hashlib
import random
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.vision.preprocess import load_image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CLASS_NAMES = ("damage", "normal")
SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class LabeledImage:
    path: Path
    class_name: str
    sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable_path(path: Path) -> str:
    """Prefer repository-relative POSIX paths in persisted manifests."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _discover_labeled_images(source: Path) -> list[LabeledImage]:
    source = source.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"facility condition import folder not found: {source}")

    records: list[LabeledImage] = []
    seen_hashes: dict[str, Path] = {}
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative_parts = path.relative_to(source).parts[:-1]
        labels = [name for name in CLASS_NAMES if name in relative_parts]
        if len(labels) != 1:
            raise ValueError(
                "every imported image must be below exactly one damage/normal folder: "
                f"{path}"
            )
        # Fail before replacing the current dataset when an export contains a corrupt image.
        load_image(path)
        digest = _sha256(path)
        if digest in seen_hashes:
            raise ValueError(
                f"duplicate image content in facility condition import: {seen_hashes[digest]} and {path}"
            )
        seen_hashes[digest] = path
        records.append(LabeledImage(path=path, class_name=labels[0], sha256=digest))

    counts = {name: sum(record.class_name == name for record in records) for name in CLASS_NAMES}
    missing = [name for name, count in counts.items() if count == 0]
    if missing:
        raise ValueError(f"facility condition import has empty classes: {', '.join(missing)}")
    return records


def _split_class(
    records: list[LabeledImage],
    *,
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> dict[str, list[LabeledImage]]:
    shuffled = sorted(records, key=lambda record: record.path.as_posix().lower())
    random.Random(seed).shuffle(shuffled)
    count = len(shuffled)
    train_count = round(count * train_ratio)
    val_count = round(count * val_ratio)
    if train_count <= 0 or val_count <= 0 or count - train_count - val_count <= 0:
        raise ValueError("each class must provide at least one train, val, and test image")
    return {
        "train": shuffled[:train_count],
        "val": shuffled[train_count : train_count + val_count],
        "test": shuffled[train_count + val_count :],
    }


def _validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(value <= 0 or value >= 1 for value in ratios):
        raise ValueError("train/val/test ratios must each be between zero and one")
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("train/val/test ratios must sum to one")


def prepare_facility_condition_dataset(
    source: Path,
    output: Path,
    *,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    replace: bool = False,
) -> Path:
    """Create a stratified split and atomically replace the previous dataset."""
    _validate_ratios(train_ratio, val_ratio, test_ratio)
    source = source.resolve()
    output = output.resolve()
    if source == output or output.is_relative_to(source):
        raise ValueError("facility condition output must not be inside its import source")

    records = _discover_labeled_images(source)
    by_class = {
        class_name: [record for record in records if record.class_name == class_name]
        for class_name in CLASS_NAMES
    }
    assignments: dict[str, dict[str, list[LabeledImage]]] = {}
    for class_index, class_name in enumerate(CLASS_NAMES):
        assignments[class_name] = _split_class(
            by_class[class_name],
            seed=seed + class_index,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(f".{output.name}.tmp-{uuid.uuid4().hex}")
    backup = output.with_name(f".{output.name}.backup-{uuid.uuid4().hex}")
    manifest_records: list[dict[str, Any]] = []
    try:
        for split in SPLIT_NAMES:
            for class_name in CLASS_NAMES:
                destination_dir = temp / split / class_name
                destination_dir.mkdir(parents=True, exist_ok=True)
                for record in assignments[class_name][split]:
                    destination = destination_dir / record.path.name
                    if destination.exists():
                        raise ValueError(f"duplicate imported filename: {record.path.name}")
                    shutil.copy2(record.path, destination)
                    manifest_records.append(
                        {
                            "source": _portable_path(record.path),
                            "output": _portable_path(
                                output / split / class_name / destination.name
                            ),
                            "class_name": class_name,
                            "split": split,
                            "sha256": record.sha256,
                        }
                    )

        split_counts = {
            split: {
                class_name: len(assignments[class_name][split])
                for class_name in CLASS_NAMES
            }
            for split in SPLIT_NAMES
        }
        manifest = {
            "tool": "bda_pipeline.app.prepare_facility_condition_dataset",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source": _portable_path(source),
            "output": _portable_path(output),
            "classes": list(CLASS_NAMES),
            "seed": seed,
            "ratios": {
                "train": train_ratio,
                "val": val_ratio,
                "test": test_ratio,
            },
            "image_count": len(records),
            "class_counts": {
                class_name: len(by_class[class_name]) for class_name in CLASS_NAMES
            },
            "split_counts": split_counts,
            "records": manifest_records,
        }
        atomic_write_json(temp / "dataset_manifest.json", manifest)

        if output.exists():
            if not replace:
                raise FileExistsError(
                    f"facility condition output already exists: {output}; use --replace"
                )
            output.rename(backup)
        temp.rename(output)
        if backup.exists():
            shutil.rmtree(backup)
    except Exception:
        if temp.exists():
            shutil.rmtree(temp)
        if backup.exists() and not output.exists():
            backup.rename(output)
        raise
    return output / "dataset_manifest.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import labeled damage/normal crops and create reproducible stratified splits."
    )
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/datasets/facility_condition"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--replace", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = prepare_facility_condition_dataset(
        args.source,
        args.out,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        replace=args.replace,
    )
    print(f"facility condition dataset: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
