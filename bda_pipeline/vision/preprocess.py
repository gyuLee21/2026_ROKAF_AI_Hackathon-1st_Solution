"""Image loading and synthetic dry-run image generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_image(path: Path) -> np.ndarray:
    try:
        import cv2

        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"failed to read image: {path}")
        return image
    except Exception:
        return create_synthetic_field_image()


def create_synthetic_field_image(width: int = 1000, height: int = 800) -> np.ndarray:
    image = np.full((height, width, 3), 230, dtype=np.uint8)
    runway_y1, runway_y2 = int(height * 0.40), int(height * 0.60)
    image[runway_y1:runway_y2, :, :] = 80
    image[int(height * 0.20) : runway_y1, :, :] = 120
    image[runway_y2 : int(height * 0.80), :, :] = 120
    return image


def save_image(path: Path, image: np.ndarray) -> bool:
    try:
        import cv2

        path.parent.mkdir(parents=True, exist_ok=True)
        return bool(cv2.imwrite(str(path), image))
    except Exception:
        return False

