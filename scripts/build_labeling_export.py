"""세션별 원본 사진 + 추출 프레임을 라벨링 도구 업로드용 flat 폴더로 모은다.

입력 경로:
- ``data/raw_sessions/<session_id>/{overview,midalt_1,midalt_2,midalt_3}.jpg``
- ``data/extracted_frames/<session_id>/frame_%04d.jpg``

출력 경로:
- ``data/for_labeling/<session_id>_<원본이름>.jpg`` (flat, 세션 ID가 파일명에 유지됨)
- ``data/for_labeling/export_manifest.json``
  (각 출력 파일이 어느 세션/원본에서 왔는지 기록. train/val을 세션
  단위로 나눌 때 이 파일로 세션 ID를 복원한다.)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def build(sessions_dir: Path, frames_dir: Path, out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    session_dirs = sorted(p for p in sessions_dir.iterdir() if p.is_dir())
    for session_dir in session_dirs:
        session_id = session_dir.name

        for stem in ("overview", "midalt_1", "midalt_2", "midalt_3"):
            src = session_dir / f"{stem}.jpg"
            if not src.is_file():
                continue
            dst_name = f"{session_id}_{stem}.jpg"
            shutil.copy2(src, out_dir / dst_name)
            manifest.append({"file": dst_name, "session_id": session_id, "source": str(src), "kind": stem})

        frame_dir = frames_dir / session_id
        if frame_dir.is_dir():
            for frame in sorted(frame_dir.glob("frame_*.jpg")):
                dst_name = f"{session_id}_{frame.stem}.jpg"
                shutil.copy2(frame, out_dir / dst_name)
                manifest.append({"file": dst_name, "session_id": session_id, "source": str(frame), "kind": "extracted_frame"})

    (out_dir / "export_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="assemble flat labeling-tool upload folder")
    parser.add_argument("--sessions-dir", type=Path, default=Path("data/raw_sessions"))
    parser.add_argument("--frames-dir", type=Path, default=Path("data/extracted_frames"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/for_labeling"))
    args = parser.parse_args()

    manifest = build(args.sessions_dir, args.frames_dir, args.out_dir)
    by_session: dict[str, int] = {}
    for item in manifest:
        by_session[item["session_id"]] = by_session.get(item["session_id"], 0) + 1
    print(f"total files: {len(manifest)}")
    for session_id, count in sorted(by_session.items()):
        print(f"  {session_id}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
