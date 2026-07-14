"""학습된 interim 모델로 아직 라벨링 안 한 이미지에 SAHI 자동 라벨링을 수행한다.

입력: ``data/for_labeling/*.jpg`` 중 대응하는 ``.json``이 없는(아직 손 안 댄) 이미지.
출력: 같은 폴더에 X-AnyLabeling이 읽는 것과 동일한 labelme 포맷 ``.json``을 생성한다.
      X-AnyLabeling에서 그 이미지를 열면 박스가 이미 그려진 채로 보이고,
      사람은 검수/수정만 하면 된다 (자동 라벨은 초안이지 최종본이 아님).

추론은 실제 런타임과 동일하게 ``SahiLowAltHazardsDetector``(SAHI sliced prediction,
1024x1024/overlap 20%, configs/mission.yaml의 event_pipeline.sahi_low_alt_hazards
설정 그대로)를 그대로 재사용한다 — 원본을 통째로 축소해서 추론하면 작은 물체가
뭉개지기 때문에 타일링 학습과 동일한 방식으로 추론해야 한다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from bda_pipeline.core.config_loader import load_all_configs
from bda_pipeline.detectors.sahi_low_alt_hazards_detector import SahiLowAltHazardsDetector


CLASS_COLORS = {
    "cluster": (255, 128, 0),
    "dumb": (0, 200, 255),
    "missile": (0, 0, 255),
    "crater_small": (0, 255, 0),
    "crater_medium": (0, 200, 0),
    "crater_big": (0, 140, 0),
}
PREVIEW_MAX_DIM = 1600


def save_preview(image, detections, out_path: Path) -> None:
    canvas = image.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.bbox_xyxy)
        color = CLASS_COLORS.get(det.label, (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        text = f"{det.label} {det.confidence:.2f}"
        cv2.putText(canvas, text, (x1, max(y1 - 8, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)

    h, w = canvas.shape[:2]
    scale = PREVIEW_MAX_DIM / max(h, w)
    if scale < 1.0:
        canvas = cv2.resize(canvas, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def build_labelme_json(image_path: Path, detections, width: int, height: int) -> dict:
    shapes = []
    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        shapes.append(
            {
                "label": det.label,
                "text": "",
                "points": [[float(x1), float(y1)], [float(x2), float(y2)]],
                "group_id": None,
                "shape_type": "rectangle",
                "flags": {},
            }
        )
    return {
        "version": "0.4.36",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_path.name,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="auto-label remaining unlabeled images via SAHI")
    parser.add_argument("--images-dir", type=Path, default=Path("data/for_labeling"))
    parser.add_argument("--model", type=Path, default=Path("models/low_alt_hazards/interim_best.pt"))
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--conf", type=float, default=0.25, help="draft-label confidence floor (검수 편하게 낮지 않게)")
    parser.add_argument("--overwrite", action="store_true", help="이미 .json이 있는 이미지도 덮어쓴다")
    parser.add_argument("--preview-dir", type=Path, default=Path("data/auto_label_previews"))
    parser.add_argument("--no-preview", action="store_true", help="박스+confidence 미리보기 이미지 생성 생략")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="SAHI 타일 추론 배치 크기. configs/mission.yaml의 실전용 batch_size(4, 대회장 사양 불명이라 "
        "보수적으로 잡은 값)와 별개로 이 스크립트(오프라인 대량 자동 라벨링)에서만 override한다. "
        "CUDA OOM이면 엔진이 자동으로 줄여서 재시도한다.",
    )
    args = parser.parse_args()

    config = load_all_configs(args.config)
    sahi_cfg = dict(config.get("event_pipeline", {}).get("sahi_low_alt_hazards", {}))
    sahi_cfg["conf"] = args.conf
    sahi_cfg["batch_size"] = args.batch_size

    detector = SahiLowAltHazardsDetector(
        model_path=args.model,
        class_map=config,
        config=sahi_cfg,
        dummy_if_missing=False,
    )
    detector.preload()

    targets = []
    for image_path in sorted(args.images_dir.glob("*.jpg")):
        json_path = image_path.with_suffix(".json")
        if json_path.exists() and not args.overwrite:
            continue
        targets.append(image_path)

    print(f"자동 라벨링 대상: {len(targets)}장")
    total_boxes = 0
    for image_path in targets:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"  스킵(이미지 로드 실패): {image_path.name}")
            continue
        detections = detector.predict_raw(image, image_path.stem)
        height, width = image.shape[:2]
        payload = build_labelme_json(image_path, detections, width, height)
        image_path.with_suffix(".json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        total_boxes += len(detections)
        if not args.no_preview:
            save_preview(image, detections, args.preview_dir / f"{image_path.stem}_preview.jpg")
        print(f"  {image_path.name}: {len(detections)}개 박스 초안 생성")

    print(f"완료: {len(targets)}장, 총 {total_boxes}개 박스 (conf>={args.conf})")
    if not args.no_preview:
        print(f"미리보기: {args.preview_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
