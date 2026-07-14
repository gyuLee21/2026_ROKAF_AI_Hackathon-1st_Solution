"""data/tiles/(타일 라벨)에서 원본 이미지 좌표계로 역변환해서 labelme json을 복구한다.

배경: auto_label_remaining.py --overwrite가 버그로 인해 아직 라벨링 안 한 이미지뿐
아니라 이미 사람이 라벨링한 이미지까지 전부 모델 예측으로 덮어썼다. data/tiles/의
타일 라벨은 그 사고 이전(사람이 라벨링한 상태)에 생성된 것이라 원본 복구에 쓸 수 있다.

방식: 각 타일의 YOLO 정규화 좌표를 tile_x/tile_y/tile_w/tile_h로 원본 픽셀 좌표계로
역변환하고, 타일 간 20% overlap 때문에 같은 물체가 여러 타일에 걸쳐 중복 등장하는 걸
같은 클래스+근접 중심좌표 기준으로 묶어서 그중 면적이 가장 큰(=가장 안 잘린) 박스만
대표값으로 남긴다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TILES_DIR = Path("data/tiles")
LABELS_DIR = Path("data/for_labeling")


def load_tile_boxes(manifest: list[dict], class_names: list[str]) -> dict[str, list[dict]]:
    by_image: dict[str, list[dict]] = {}
    for row in manifest:
        source = Path(row["source_image"]).name  # e.g. session_03_frame_0002.jpg
        txt_path = TILES_DIR / Path(row["tile_file"]).with_suffix(".txt")
        if not txt_path.exists():
            continue
        tile_x, tile_y = row["tile_x"], row["tile_y"]
        tile_w, tile_h = row["tile_w"], row["tile_h"]
        for line in txt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls_id, cx, cy, bw, bh = line.split()
            cls_id = int(cls_id)
            cx, cy, bw, bh = float(cx), float(cy), float(bw), float(bh)
            abs_cx = tile_x + cx * tile_w
            abs_cy = tile_y + cy * tile_h
            abs_w = bw * tile_w
            abs_h = bh * tile_h
            x1, y1 = abs_cx - abs_w / 2, abs_cy - abs_h / 2
            x2, y2 = abs_cx + abs_w / 2, abs_cy + abs_h / 2
            by_image.setdefault(source, []).append(
                {
                    "label": class_names[cls_id],
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "area": abs_w * abs_h,
                    "cx": abs_cx,
                    "cy": abs_cy,
                }
            )
    return by_image


def dedupe(boxes: list[dict], center_dist_px: float = 25.0) -> list[dict]:
    kept: list[dict] = []
    for box in sorted(boxes, key=lambda b: -b["area"]):
        duplicate = False
        for existing in kept:
            if existing["label"] != box["label"]:
                continue
            dist = ((existing["cx"] - box["cx"]) ** 2 + (existing["cy"] - box["cy"]) ** 2) ** 0.5
            if dist < center_dist_px:
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
    return kept


def build_labelme(boxes: list[dict], image_name: str, width: int, height: int) -> dict:
    shapes = []
    for box in boxes:
        shapes.append(
            {
                "label": box["label"],
                "text": "",
                "points": [[box["x1"], box["y1"]], [box["x2"], box["y2"]]],
                "group_id": None,
                "shape_type": "rectangle",
                "flags": {},
            }
        )
    return {
        "version": "0.4.36",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="restore labelme jsons from tile-level YOLO labels")
    parser.add_argument("--targets", nargs="+", required=True, help="복구할 이미지 stem 목록 (확장자 없이)")
    parser.add_argument("--dry-run", action="store_true", help="파일에 쓰지 않고 결과만 출력")
    args = parser.parse_args()

    import cv2

    manifest = json.loads((TILES_DIR / "tiling_manifest.json").read_text(encoding="utf-8"))
    class_names = (LABELS_DIR / "classes.txt").read_text(encoding="utf-8").splitlines()
    by_image = load_tile_boxes(manifest, class_names)

    for stem in args.targets:
        image_name = f"{stem}.jpg"
        boxes = by_image.get(image_name)
        if not boxes:
            print(f"  {stem}: 타일 백업에서 못 찾음, 스킵")
            continue
        deduped = dedupe(boxes)
        image = cv2.imread(str(LABELS_DIR / image_name))
        height, width = image.shape[:2]
        payload = build_labelme(deduped, image_name, width, height)
        from collections import Counter

        print(f"  {stem}: 복구된 박스 {len(deduped)}개 {dict(Counter(b['label'] for b in deduped))}")
        if not args.dry_run:
            (LABELS_DIR / f"{stem}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
