"""Debug drawing helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bda_pipeline.core.models import Detection, HomographyResult
from bda_pipeline.vision.preprocess import save_image


def draw_detections(image: np.ndarray, detections: list[Detection], out_path: Path) -> None:
    try:
        import cv2
    except Exception:
        return
    canvas = image.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox_xyxy]
        label = f"{det.task}:{det.zone or '?'}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(canvas, label, (x1, max(y1 - 5, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    save_image(out_path, canvas)


def draw_homography_debug(image: np.ndarray, result: HomographyResult, out_path: Path) -> None:
    save_image(out_path, image)

