"""Export X-AnyLabeling/LabelMe shapes as class-organized RGBA PNG cutouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
CLASS_NAMES = {
    "cluster",
    "dumb",
    "missile",
    "crater_small",
    "crater_medium",
    "crater_big",
}


def _shape_mask(size: tuple[int, int], shape: dict) -> Image.Image:
    points = shape.get("points", [])
    if len(points) < 2:
        raise ValueError("shape must contain at least two points")
    xy = [(float(point[0]), float(point[1])) for point in points]
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    shape_type = str(shape.get("shape_type", "polygon") or "polygon")
    if shape_type == "rectangle":
        draw.rectangle([xy[0], xy[1]], fill=255)
    elif shape_type == "circle":
        center, edge = xy[0], xy[1]
        radius = ((edge[0] - center[0]) ** 2 + (edge[1] - center[1]) ** 2) ** 0.5
        draw.ellipse(
            [center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius],
            fill=255,
        )
    elif shape_type == "polygon":
        if len(xy) < 3:
            raise ValueError("polygon shape must contain at least three points")
        draw.polygon(xy, fill=255)
    else:
        raise ValueError(f"unsupported shape_type: {shape_type}")
    return mask


def export_annotation(
    annotation_path: Path,
    output_root: Path,
    *,
    padding: int = 4,
    overwrite: bool = False,
) -> list[Path]:
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    image_path = annotation_path.parent / str(payload.get("imagePath", ""))
    if not image_path.is_file():
        raise FileNotFoundError(f"source image not found: {image_path}")

    image = Image.open(image_path).convert("RGBA")
    written: list[Path] = []
    counters: dict[str, int] = {}
    for shape in payload.get("shapes", []):
        label = str(shape.get("label", "")).strip()
        if label not in CLASS_NAMES:
            raise ValueError(
                f"unsupported label {label!r} in {annotation_path.name}; "
                f"expected one of {sorted(CLASS_NAMES)}"
            )
        mask = _shape_mask(image.size, shape)
        bbox = mask.getbbox()
        if bbox is None:
            raise ValueError(f"empty shape for {label} in {annotation_path.name}")
        left = max(0, bbox[0] - padding)
        top = max(0, bbox[1] - padding)
        right = min(image.width, bbox[2] + padding)
        bottom = min(image.height, bbox[3] + padding)
        crop = image.crop((left, top, right, bottom))
        crop.putalpha(mask.crop((left, top, right, bottom)))

        counters[label] = counters.get(label, 0) + 1
        destination = output_root / label / (
            f"{annotation_path.stem}__{label}_{counters[label]:02d}.png"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and not overwrite:
            raise FileExistsError(f"output already exists: {destination}")
        crop.save(destination, format="PNG", compress_level=0)
        written.append(destination)
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--label-dir",
        type=Path,
        default=ROOT / "datasets/source/low_alt_hazards/cutout_labeling",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "datasets/source/low_alt_hazards/cutouts",
    )
    parser.add_argument("--padding", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    annotations = sorted(args.label_dir.glob("*.json"))
    if not annotations:
        raise FileNotFoundError(f"no X-AnyLabeling JSON files found in {args.label_dir}")
    written = []
    for annotation in annotations:
        written.extend(
            export_annotation(
                annotation,
                args.output,
                padding=max(0, args.padding),
                overwrite=args.overwrite,
            )
        )
    counts = {name: 0 for name in sorted(CLASS_NAMES)}
    for path in written:
        counts[path.parent.name] += 1
    print(f"exported {len(written)} RGBA cutouts to {args.output.resolve()}")
    for name, count in counts.items():
        print(f"  {name}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
