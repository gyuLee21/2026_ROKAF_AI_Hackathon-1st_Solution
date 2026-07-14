"""라벨링 완료된 원본 이미지를 SAHI 타일로 잘라 라벨 좌표를 재계산한다.

입력:
- ``--images-dir``: 라벨링에 사용한 원본 이미지 폴더 (기본 data/for_labeling).
- ``--labels-format {yolo,coco,labelme}`` + ``--labels-path``:
  - yolo: Roboflow/X-AnyLabeling의 표준 YOLO export 레이아웃을 가정한다.
    ``<labels-path>/<image_stem>.txt`` (class cx cy w h, 0~1 정규화) +
    같은 폴더의 ``data.yaml`` 또는 ``classes.txt``에서 클래스 이름을 읽는다.
  - coco: 단일 COCO json (``_annotations.coco.json`` 등)을 가정한다.
  - labelme: X-AnyLabeling이 라벨링 중 이미지 옆에 바로 저장하는
    ``<image_stem>.json``(라벨링 도구 자체 포맷)을 export 없이 직접 읽는다.
    ``.json``이 없는 이미지(아직 손 안 댄 이미지)는 건너뛴다. ``--labels-path``는
    클래스 이름→인덱스 순서를 정할 ``classes.txt``를 가리킨다.
  실제 export 파일을 받으면 ``load_yolo_labels``/``load_coco_labels``의
  경로 가정만 맞춰주면 된다 (TODO 표시).

출력:
- ``data/tiles/<image_stem>_tile_r{row}_c{col}.jpg``
- 같은 이름의 ``.txt`` (YOLO 정규화 좌표, 타일 기준)
- ``data/tiles/tiling_manifest.json`` (타일별 원본 이미지, 세션 ID,
  타일 픽셀 좌표, positive/negative 여부 기록)

타일링 자체는 SAHI(`sahi.slicing.slice_image`)를 그대로 사용한다 —
클리핑, 면적비율(min_area_ratio) 필터링을 이미 지원해서 직접 구현할
필요가 없었다. 다만 "네거티브 타일을 일정 비율만 유지"하는 로직은
SAHI에 없어서 별도로 구현했다.

기존 UXO SAHI 설정과 동일하게 slice=1024x1024, overlap=20%
(stride=819px)를 기본값으로 쓴다 (configs/mission.yaml
event_pipeline.sahi_low_alt_hazards 참고).
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import yaml
from sahi.slicing import slice_image
from sahi.utils.coco import CocoAnnotation


@dataclass
class ImageLabels:
    image_path: Path
    annotations: list[CocoAnnotation] = field(default_factory=list)


def session_id_from_filename(image_path: Path) -> str | None:
    # data/for_labeling 파일명 규칙: <session_id>_<kind>.jpg (build_labeling_export.py 참고)
    stem = image_path.stem
    if "_" in stem and stem.split("_")[0].startswith("session"):
        parts = stem.split("_")
        return "_".join(parts[:2]) if parts[1].isdigit() else parts[0]
    return None


def load_yolo_class_names(labels_path: Path) -> dict[int, str]:
    data_yaml = labels_path / "data.yaml"
    if data_yaml.is_file():
        data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        names = data.get("names")
        if isinstance(names, list):
            return {i: n for i, n in enumerate(names)}
        if isinstance(names, dict):
            return {int(k): v for k, v in names.items()}
    classes_txt = labels_path / "classes.txt"
    if classes_txt.is_file():
        lines = classes_txt.read_text(encoding="utf-8").splitlines()
        return {i: name.strip() for i, name in enumerate(lines) if name.strip()}
    raise FileNotFoundError(
        f"class name file not found under {labels_path} (expected data.yaml or classes.txt); "
        "TODO: point --labels-path at the export root once you share it"
    )


def load_yolo_labels(images_dir: Path, labels_path: Path) -> list[ImageLabels]:
    class_names = load_yolo_class_names(labels_path)
    results = []
    for image_path in sorted(images_dir.glob("*.jpg")):
        txt_path = labels_path / f"{image_path.stem}.txt"
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        annotations = []
        if txt_path.is_file():
            for line in txt_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                cls_id, cx, cy, bw, bh = (float(v) for v in line.split())
                cls_id = int(cls_id)
                box_w, box_h = bw * w, bh * h
                x1 = cx * w - box_w / 2
                y1 = cy * h - box_h / 2
                annotations.append(
                    CocoAnnotation.from_coco_bbox(
                        bbox=[x1, y1, box_w, box_h],
                        category_id=cls_id,
                        category_name=class_names.get(cls_id, str(cls_id)),
                    )
                )
        results.append(ImageLabels(image_path=image_path, annotations=annotations))
    return results


def load_coco_labels(images_dir: Path, labels_path: Path) -> list[ImageLabels]:
    coco = json.loads(labels_path.read_text(encoding="utf-8"))
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    results = []
    for img_meta in coco["images"]:
        image_path = images_dir / img_meta["file_name"]
        if not image_path.is_file():
            continue
        annotations = [
            CocoAnnotation.from_coco_bbox(
                bbox=ann["bbox"],
                category_id=ann["category_id"],
                category_name=categories[ann["category_id"]],
            )
            for ann in anns_by_image.get(img_meta["id"], [])
        ]
        results.append(ImageLabels(image_path=image_path, annotations=annotations))
    return results


def load_labelme_labels(images_dir: Path, labels_path: Path) -> list[ImageLabels]:
    class_names = load_yolo_class_names(labels_path)
    name_to_id = {name: idx for idx, name in class_names.items()}

    results = []
    for json_path in sorted(images_dir.glob("*.json")):
        if json_path.name == "export_manifest.json":
            continue
        image_path = images_dir / f"{json_path.stem}.jpg"
        if not image_path.is_file():
            continue
        data = json.loads(json_path.read_text(encoding="utf-8"))
        annotations = []
        for shape in data.get("shapes", []):
            if shape.get("shape_type") != "rectangle":
                continue
            (x1, y1), (x2, y2) = shape["points"]
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            label = shape["label"]
            if label not in name_to_id:
                raise ValueError(f"unknown label '{label}' in {json_path} (not in classes.txt)")
            annotations.append(
                CocoAnnotation.from_coco_bbox(
                    bbox=[x1, y1, x2 - x1, y2 - y1],
                    category_id=name_to_id[label],
                    category_name=label,
                )
            )
        results.append(ImageLabels(image_path=image_path, annotations=annotations))
    return results


def tile_one_image(
    item: ImageLabels,
    out_dir: Path,
    tile_size: int,
    overlap_ratio: float,
    min_area_ratio: float,
) -> list[dict]:
    stride = int(round(tile_size * (1 - overlap_ratio)))
    result = slice_image(
        image=str(item.image_path),
        coco_annotation_list=item.annotations,
        slice_height=tile_size,
        slice_width=tile_size,
        overlap_height_ratio=overlap_ratio,
        overlap_width_ratio=overlap_ratio,
        min_area_ratio=min_area_ratio,
        auto_slice_resolution=False,
    )

    session_id = session_id_from_filename(item.image_path) or "unknown_session"
    stem = item.image_path.stem
    manifest_rows = []
    for sliced in result.sliced_image_list:
        start_x, start_y = sliced.starting_pixel
        row = start_y // stride
        col = start_x // stride
        tile_name = f"{stem}_tile_r{row}_c{col}"
        tile_h, tile_w = sliced.image.shape[:2]

        coco_anns = sliced.coco_image.annotations
        yolo_lines = []
        for ann in coco_anns:
            x, y, bw, bh = ann.bbox
            cx = (x + bw / 2) / tile_w
            cy = (y + bh / 2) / tile_h
            yolo_lines.append(f"{ann.category_id} {cx:.6f} {cy:.6f} {bw / tile_w:.6f} {bh / tile_h:.6f}")

        manifest_rows.append(
            {
                "tile_file": f"{tile_name}.jpg",
                "source_image": str(item.image_path),
                "session_id": session_id,
                "tile_x": int(start_x),
                "tile_y": int(start_y),
                "tile_w": int(tile_w),
                "tile_h": int(tile_h),
                "num_annotations": len(coco_anns),
                "is_negative": len(coco_anns) == 0,
                "_image": sliced.image,
                "_yolo_lines": yolo_lines,
                "_tile_name": tile_name,
            }
        )
    return manifest_rows


def write_tiles(rows: list[dict], out_dir: Path, negative_ratio: float, seed: int) -> list[dict]:
    positives = [r for r in rows if not r["is_negative"]]
    negatives = [r for r in rows if r["is_negative"]]

    rng = random.Random(seed)
    rng.shuffle(negatives)
    keep_negative_count = int(round(len(positives) * negative_ratio))
    kept_negatives = negatives[:keep_negative_count]

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for row in positives + kept_negatives:
        cv2.imwrite(str(out_dir / row["tile_file"]), row["_image"])
        (out_dir / f"{row['_tile_name']}.txt").write_text("\n".join(row["_yolo_lines"]), encoding="utf-8")
        manifest.append({k: v for k, v in row.items() if not k.startswith("_")})

    print(
        f"kept {len(positives)} positive tiles + {len(kept_negatives)}/{len(negatives)} "
        f"negative tiles (negative_ratio={negative_ratio})"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="tile labeled images and remap label coordinates")
    parser.add_argument("--images-dir", type=Path, default=Path("data/for_labeling"))
    parser.add_argument("--labels-format", choices=["yolo", "coco", "labelme"], required=True)
    parser.add_argument("--labels-path", type=Path, required=True, help="YOLO export root dir, or COCO json file")
    parser.add_argument("--out-dir", type=Path, default=Path("data/tiles"))
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--overlap-ratio", type=float, default=0.20)
    parser.add_argument("--min-area-ratio", type=float, default=0.20)
    parser.add_argument("--negative-ratio", type=float, default=0.30, help="kept negative tiles per positive tile")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.labels_format == "yolo":
        items = load_yolo_labels(args.images_dir, args.labels_path)
    elif args.labels_format == "labelme":
        items = load_labelme_labels(args.images_dir, args.labels_path)
    else:
        items = load_coco_labels(args.images_dir, args.labels_path)

    all_rows: list[dict] = []
    for item in items:
        all_rows.extend(
            tile_one_image(item, args.out_dir, args.tile_size, args.overlap_ratio, args.min_area_ratio)
        )

    manifest = write_tiles(all_rows, args.out_dir, args.negative_ratio, args.seed)
    (args.out_dir / "tiling_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"total tiles written: {len(manifest)} -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
