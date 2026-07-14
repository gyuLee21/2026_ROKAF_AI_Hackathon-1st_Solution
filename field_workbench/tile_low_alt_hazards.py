"""저고도 통합 hazard YOLO dataset을 SAHI 크기에 맞춰 독립 tiling하는 명령.

입력 경로:
- ``--data data/datasets/low_alt_hazards/data.yaml``: 원본 YOLO dataset YAML.
- YAML이 가리키는 images/train, images/val 및 대응 labels 폴더를 읽는다.
- ``--config``의 ``event_pipeline.sahi_low_alt_hazards``를 기본 tile/overlap 값으로 사용한다.

출력 경로:
- ``--out data/datasets/low_alt_hazards_tiled``는 반드시 새 경로로 지정한다.
- images/<split>, labels/<split>, preview, data.yaml, tiling_report.json을 생성한다.

확인 목적:
- 원본 저고도 사진과 label을 수정하지 않고 SAHI 추론 tile과 같은 크기의
  학습 dataset을 만든다. 경계 bbox는 clipping하고 visibility 50% 이상만 유지한다.
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bda_pipeline.core.config_loader import load_all_configs, load_yaml
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.vision.preprocess import load_image, save_image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class PixelBox:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "tile-low-alt-hazards",
        help="create a separate tiled YOLO low-altitude hazard dataset",
    )
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--tile-width", type=int)
    parser.add_argument("--tile-height", type=int)
    parser.add_argument("--overlap-width", type=float)
    parser.add_argument("--overlap-height", type=float)
    parser.add_argument("--min-visibility", type=float, default=0.50)
    parser.add_argument("--keep-empty", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.set_defaults(handler=run)


def tile_origins(length: int, tile_size: int, overlap: float) -> list[int]:
    if length <= 0 or tile_size <= 0:
        raise ValueError("image length and tile size must be positive")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("tile overlap must be between 0 and 1")
    if length <= tile_size:
        return [0]
    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    origins = list(range(0, max(length - tile_size, 0) + 1, stride))
    last = length - tile_size
    if origins[-1] != last:
        origins.append(last)
    return origins


def clip_box_to_tile(
    box: PixelBox,
    tile_x: int,
    tile_y: int,
    tile_width: int,
    tile_height: int,
    min_visibility: float,
) -> tuple[int, float, float, float, float] | None:
    intersection_x1 = max(box.x1, float(tile_x))
    intersection_y1 = max(box.y1, float(tile_y))
    intersection_x2 = min(box.x2, float(tile_x + tile_width))
    intersection_y2 = min(box.y2, float(tile_y + tile_height))
    if intersection_x2 <= intersection_x1 or intersection_y2 <= intersection_y1:
        return None
    original_area = max((box.x2 - box.x1) * (box.y2 - box.y1), 1e-12)
    visible_area = (intersection_x2 - intersection_x1) * (intersection_y2 - intersection_y1)
    if visible_area / original_area < min_visibility:
        return None
    local_x1, local_y1 = intersection_x1 - tile_x, intersection_y1 - tile_y
    local_x2, local_y2 = intersection_x2 - tile_x, intersection_y2 - tile_y
    center_x = ((local_x1 + local_x2) / 2.0) / tile_width
    center_y = ((local_y1 + local_y2) / 2.0) / tile_height
    width = (local_x2 - local_x1) / tile_width
    height = (local_y2 - local_y1) / tile_height
    return box.class_id, center_x, center_y, width, height


def _parse_labels(path: Path, image_width: int, image_height: int) -> list[PixelBox]:
    if not path.is_file():
        return []
    boxes: list[PixelBox] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"detection label must have five values: {path}:{line_number}")
        class_id = int(parts[0])
        cx, cy, width, height = (float(value) for value in parts[1:])
        boxes.append(
            PixelBox(
                class_id,
                (cx - width / 2.0) * image_width,
                (cy - height / 2.0) * image_height,
                (cx + width / 2.0) * image_width,
                (cy + height / 2.0) * image_height,
            )
        )
    return boxes


def _dataset_root(data_path: Path, dataset: dict[str, Any]) -> Path:
    raw_root = Path(str(dataset.get("path", ".")))
    return raw_root.resolve() if raw_root.is_absolute() else (data_path.parent / raw_root).resolve()


def _split_images(data_path: Path, dataset: dict[str, Any], split: str) -> list[Path]:
    root = _dataset_root(data_path, dataset)
    raw = dataset.get(split)
    if raw is None:
        return []
    sources = raw if isinstance(raw, list) else [raw]
    images: list[Path] = []
    for source in sources:
        path = Path(str(source))
        path = path if path.is_absolute() else root / path
        if path.is_dir():
            images.extend(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        elif path.is_file() and path.suffix.lower() == ".txt":
            for line in path.read_text(encoding="utf-8").splitlines():
                item = Path(line.strip())
                if not item.is_absolute():
                    item = root / item
                if item.suffix.lower() in IMAGE_SUFFIXES:
                    images.append(item)
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            images.append(path)
        else:
            raise FileNotFoundError(f"dataset split path not found: {path}")
    return sorted(set(image.resolve() for image in images))


def _label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    image_indices = [index for index, part in enumerate(parts) if part.lower() == "images"]
    if not image_indices:
        raise ValueError(f"image path must contain an 'images' directory to locate labels: {image_path}")
    parts[image_indices[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def _prepare_output(output: Path, source_root: Path, overwrite: bool) -> None:
    resolved = output.resolve()
    if resolved == source_root.resolve() or resolved == Path.cwd().resolve():
        raise ValueError("output dataset must be separate from source dataset and workspace root")
    if resolved.exists() and any(resolved.iterdir()):
        if not overwrite:
            raise FileExistsError(f"output directory is not empty; use --overwrite explicitly: {resolved}")
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True, exist_ok=True)


def _preview(tile: np.ndarray, labels: list[tuple[int, float, float, float, float]]) -> np.ndarray:
    import cv2

    canvas = tile.copy()
    h, w = canvas.shape[:2]
    for class_id, cx, cy, bw, bh in labels:
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(canvas, str(class_id), (x1, max(y1 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return canvas


def run(args: argparse.Namespace) -> int:
    if not args.data.is_file():
        raise FileNotFoundError(f"YOLO data.yaml not found: {args.data}")
    dataset = load_yaml(args.data)
    if "names" not in dataset:
        raise ValueError("YOLO data.yaml must contain names")
    mission = load_all_configs(args.config)
    expected_classes = mission.get("class_map", {}).get("low_alt_hazards", {}).get("classes", {})
    expected_names = [str(expected_classes[key]) for key in sorted(expected_classes)]
    dataset_names = dataset["names"]
    if isinstance(dataset_names, dict):
        actual_names = [str(dataset_names[key]) for key in sorted(dataset_names)]
    else:
        actual_names = [str(value) for value in dataset_names]
    if actual_names != expected_names:
        raise ValueError(
            f"low-altitude hazards class order mismatch: expected={expected_names}, actual={actual_names}"
        )
    sahi = mission.get("event_pipeline", {}).get("sahi_low_alt_hazards", {})
    tile_width = int(args.tile_width or sahi.get("slice_width", 1024))
    tile_height = int(args.tile_height or sahi.get("slice_height", 1024))
    overlap_width = float(args.overlap_width if args.overlap_width is not None else sahi.get("overlap_width_ratio", 0.2))
    overlap_height = float(args.overlap_height if args.overlap_height is not None else sahi.get("overlap_height_ratio", 0.2))
    if not 0.0 <= args.min_visibility <= 1.0:
        raise ValueError("min_visibility must be between 0 and 1")
    source_root = _dataset_root(args.data.resolve(), dataset)
    output = args.out.resolve()
    _prepare_output(output, source_root, bool(args.overwrite))
    stats: dict[str, Any] = {"source_images": 0, "tiles_written": 0, "positive_tiles": 0, "empty_tiles": 0, "labels_written": 0, "splits": {}}
    preview_count = 0
    output_splits: dict[str, str] = {}
    for split in ("train", "val", "test"):
        images = _split_images(args.data.resolve(), dataset, split)
        if not images:
            continue
        output_splits[split] = f"images/{split}"
        split_stats = {"source_images": len(images), "tiles_written": 0, "labels_written": 0}
        for image_index, image_path in enumerate(images, start=1):
            image = load_image(image_path)
            image_height, image_width = image.shape[:2]
            boxes = _parse_labels(_label_path(image_path), image_width, image_height)
            for tile_y in tile_origins(image_height, tile_height, overlap_height):
                for tile_x in tile_origins(image_width, tile_width, overlap_width):
                    labels = [
                        clipped
                        for box in boxes
                        if (clipped := clip_box_to_tile(box, tile_x, tile_y, tile_width, tile_height, args.min_visibility)) is not None
                    ]
                    if not labels and not args.keep_empty:
                        continue
                    tile = np.zeros((tile_height, tile_width, 3), dtype=image.dtype)
                    crop = image[tile_y : min(tile_y + tile_height, image_height), tile_x : min(tile_x + tile_width, image_width)]
                    tile[: crop.shape[0], : crop.shape[1]] = crop
                    stem = f"{image_index:06d}_{image_path.stem}__x{tile_x}_y{tile_y}"
                    image_out = output / "images" / split / f"{stem}.jpg"
                    label_out = output / "labels" / split / f"{stem}.txt"
                    if not save_image(image_out, tile):
                        raise RuntimeError(f"failed to save tile: {image_out}")
                    label_out.parent.mkdir(parents=True, exist_ok=True)
                    label_out.write_text(
                        "".join(
                            f"{class_id} {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}\n"
                            for class_id, cx, cy, bw, bh in labels
                        ),
                        encoding="utf-8",
                    )
                    if preview_count < 12:
                        save_image(output / "preview" / f"{split}_{stem}.jpg", _preview(tile, labels))
                        preview_count += 1
                    stats["tiles_written"] += 1
                    stats["labels_written"] += len(labels)
                    stats["positive_tiles" if labels else "empty_tiles"] += 1
                    split_stats["tiles_written"] += 1
                    split_stats["labels_written"] += len(labels)
        stats["source_images"] += len(images)
        stats["splits"][split] = split_stats
    if not output_splits:
        raise ValueError("dataset contains no train/val/test images")
    tiled_yaml = {
        "path": str(output),
        **output_splits,
        "names": dataset["names"],
    }
    if "nc" in dataset:
        tiled_yaml["nc"] = dataset["nc"]
    (output / "data.yaml").write_text(
        yaml.safe_dump(tiled_yaml, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    report = {
        "tool": "field_workbench.tile_low_alt_hazards",
        "source_data_yaml": str(args.data.resolve()),
        "output_data_yaml": str((output / "data.yaml").resolve()),
        "source_dataset_root": str(source_root),
        "output_dataset_root": str(output),
        "tile_width": tile_width,
        "tile_height": tile_height,
        "overlap_width_ratio": overlap_width,
        "overlap_height_ratio": overlap_height,
        "min_visibility": args.min_visibility,
        "keep_empty": bool(args.keep_empty),
        "statistics": stats,
        "preview_dir": str((output / "preview").resolve()),
        "next_command": (
            "python -m field_workbench train --task low_alt_hazards "
            f"--data \"{output / 'data.yaml'}\""
        ),
    }
    report_path = atomic_write_json(output / "tiling_report.json", report)
    print(f"tiles={stats['tiles_written']} labels={stats['labels_written']}")
    print(f"dataset: {output / 'data.yaml'}")
    print(f"preview: {output / 'preview'}")
    print(f"report: {report_path}")
    return 0
