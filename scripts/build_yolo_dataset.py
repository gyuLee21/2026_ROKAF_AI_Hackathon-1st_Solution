"""data/tiles/의 타일을 세션 단위로 train/val로 나눠 Ultralytics 데이터셋으로 정리한다.

입력: ``data/tiles/tiling_manifest.json`` (tile_labeled_images.py 출력)
출력:
  data/datasets/low_alt_hazards/images/{train,val}/*.jpg
  data/datasets/low_alt_hazards/labels/{train,val}/*.txt
  data/datasets/low_alt_hazards/data.yaml

세션 전체를 통째로 train 또는 val에 배정한다 (같은 세션의 비슷한 프레임이
train/val 양쪽에 새서 검증 점수를 부풀리는 걸 방지하기 위함).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml


def main() -> int:
    parser = argparse.ArgumentParser(description="split tiles into a session-aware YOLO dataset")
    parser.add_argument("--tiles-dir", type=Path, default=Path("data/tiles"))
    parser.add_argument("--classes-file", type=Path, default=Path("data/for_labeling/classes.txt"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/datasets/low_alt_hazards"))
    parser.add_argument("--val-sessions", nargs="+", default=["session_05"], help="세션 ID 전체를 val로 배정")
    args = parser.parse_args()

    manifest = json.loads((args.tiles_dir / "tiling_manifest.json").read_text(encoding="utf-8"))
    class_names = args.classes_file.read_text(encoding="utf-8").splitlines()

    for split in ("train", "val"):
        (args.out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    for row in manifest:
        split = "val" if row["session_id"] in args.val_sessions else "train"
        stem = Path(row["tile_file"]).stem
        shutil.copy2(args.tiles_dir / row["tile_file"], args.out_dir / "images" / split / row["tile_file"])
        txt_name = f"{stem}.txt"
        src_txt = args.tiles_dir / txt_name
        dst_txt = args.out_dir / "labels" / split / txt_name
        if src_txt.exists():
            shutil.copy2(src_txt, dst_txt)
        else:
            dst_txt.write_text("", encoding="utf-8")  # negative tile: empty label file
        counts[split] += 1

    data_yaml = {
        "path": str(args.out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": class_names,
    }
    (args.out_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    print(f"train tiles: {counts['train']}, val tiles: {counts['val']} (val sessions: {args.val_sessions})")
    print(f"data.yaml -> {args.out_dir / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
