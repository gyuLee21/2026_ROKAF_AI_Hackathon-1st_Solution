"""세션별 video.mp4에서 라벨링용 프레임을 추출한다.

입력 경로:
- ``data/raw_sessions/<session_id>/video.mp4``

출력 경로:
- ``data/extracted_frames/<session_id>/frame_%04d.jpg``
- ``data/extracted_frames/<session_id>/frames_manifest.json``
  (원본 프레임 인덱스, 타임스탬프, 선명도 점수를 기록해 추적 가능하게 한다)

방식:
- 영상 전체 프레임을 그레이스케일 Laplacian variance로 선명도 채점.
- 프레임 구간을 target 개수만큼 균등 분할하고, 각 구간에서 가장 선명한
  프레임 1장을 선택한다 (단순 균등 간격이 아니라 블러 적은 프레임 우선,
  동시에 영상 전체 구간에 고르게 분포되도록).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def sharpness(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_session(video_path: Path, out_dir: Path, target_count: int, jpeg_quality: int) -> list[dict]:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    scores: list[float] = []
    frames_cache: list[np.ndarray] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        scores.append(sharpness(frame))
        frames_cache.append(frame)
        idx += 1
    cap.release()

    if total == 0 or not scores:
        raise RuntimeError(f"no frames decoded from {video_path}")

    target_count = min(target_count, len(scores))
    bucket_edges = np.linspace(0, len(scores), target_count + 1, dtype=int)

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for bucket_i in range(target_count):
        start, end = bucket_edges[bucket_i], bucket_edges[bucket_i + 1]
        if start >= end:
            continue
        local_best = int(np.argmax(scores[start:end])) + int(start)
        out_name = f"frame_{bucket_i + 1:04d}.jpg"
        cv2.imwrite(str(out_dir / out_name), frames_cache[local_best], [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        manifest.append(
            {
                "file": out_name,
                "source_video": str(video_path),
                "source_frame_index": local_best,
                "timestamp_sec": round(local_best / fps, 3),
                "laplacian_var": round(scores[local_best], 2),
                "bucket_range": [int(start), int(end)],
            }
        )

    (out_dir / "frames_manifest.json").write_text(
        json.dumps(
            {
                "source_video": str(video_path),
                "fps": fps,
                "total_frames": total,
                "target_count": target_count,
                "sharpness_min": round(min(scores), 2),
                "sharpness_max": round(max(scores), 2),
                "sharpness_mean": round(float(np.mean(scores)), 2),
                "frames": manifest,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="extract sharpness-ranked frames from session videos")
    parser.add_argument("--sessions-dir", type=Path, default=Path("data/raw_sessions"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/extracted_frames"))
    parser.add_argument("--target-count", type=int, default=25)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--session", type=str, default=None, help="process only this session id")
    args = parser.parse_args()

    session_dirs = sorted(p for p in args.sessions_dir.iterdir() if p.is_dir())
    if args.session:
        session_dirs = [p for p in session_dirs if p.name == args.session]

    for session_dir in session_dirs:
        video_path = session_dir / "video.mp4"
        if not video_path.is_file():
            print(f"skip {session_dir.name}: no video.mp4")
            continue
        out_dir = args.out_dir / session_dir.name
        manifest = extract_session(video_path, out_dir, args.target_count, args.jpeg_quality)
        print(f"{session_dir.name}: extracted {len(manifest)} frames -> {out_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
