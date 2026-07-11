"""Build reusable BEV candidate crops for low-altitude registration."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import CandidateCrop, CachedCandidateCrop
from bda_pipeline.vision.zone_mapper import ZoneMapper


def _bbox_from_points(points: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_intersects(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return ax0 <= bx1 and ax1 >= bx0 and ay0 <= by1 and ay1 >= by0


class CandidateCropBuilder:
    def __init__(
        self,
        zone_mapper: ZoneMapper,
        scale_px_per_cm: float,
        margin_px: int = 250,
        max_crops: int = 6,
        logger: logging.Logger | None = None,
    ):
        self.zone_mapper = zone_mapper
        self.scale = float(scale_px_per_cm)
        self.margin_px = int(margin_px)
        self.max_crops = int(max_crops)
        self.logger = logger or logging.getLogger("bda_pipeline")

    def build(self, bev_image: np.ndarray, out_dir: Path) -> list[CandidateCrop]:
        h, w = bev_image.shape[:2]
        out_dir.mkdir(parents=True, exist_ok=True)
        specs = [
            ("rw", [z for z in self.zone_mapper.all_zones() if z.startswith("RW-")]),
            ("tw_a", [z for z in self.zone_mapper.all_zones() if z.startswith("TW-A")]),
            ("tw_b", [z for z in self.zone_mapper.all_zones() if z.startswith("TW-B")]),
            ("rw_tw", [z for z in self.zone_mapper.all_zones() if z.startswith(("RW-", "TW-A", "TW-B"))]),
            # FA-01/02/03 (경기장 위쪽)과 FA-04/05/06 (아래쪽)은 활주로/유도로를 사이에 두고
            # 양 끝에 떨어져 있어 tw_a/tw_b와 같은 이유로 하나의 crop으로 합치지 않는다.
            ("fa_top", [z for z in self.zone_mapper.all_zones() if z in ("FA-01", "FA-02", "FA-03")]),
            ("fa_bottom", [z for z in self.zone_mapper.all_zones() if z in ("FA-04", "FA-05", "FA-06")]),
        ]
        crops: list[CandidateCrop] = []
        for crop_id, zones in specs[: self.max_crops]:
            bbox = self._zones_bbox_px(zones)
            if bbox is None:
                continue
            x0, y0, x1, y1 = self._expand_and_clamp(bbox, w, h)
            if x1 <= x0 or y1 <= y0:
                continue
            crop_img = bev_image[y0:y1, x0:x1]
            path = out_dir / f"{crop_id}.jpg"
            try:
                import cv2

                cv2.imwrite(str(path), crop_img)
            except Exception:
                path = None  # type: ignore[assignment]
            related = self._zones_intersecting_crop((x0, y0, x1, y1))
            crops.append(
                CandidateCrop(
                    crop_id=crop_id,
                    x0_px=x0,
                    y0_px=y0,
                    width_px=x1 - x0,
                    height_px=y1 - y0,
                    zones=related,
                    image_path=path,
                )
            )
        self.logger.info("candidate crops built=%s", len(crops))
        return crops

    def build_cache(self, bev_image: np.ndarray, crops: list[CandidateCrop], sift_nfeatures: int = 4000) -> list[CachedCandidateCrop]:
        cached: list[CachedCandidateCrop] = []
        try:
            import cv2

            sift = cv2.SIFT_create(nfeatures=int(sift_nfeatures))
        except Exception as exc:
            self.logger.warning("SIFT unavailable; crop descriptor cache disabled: %s", exc)
            return [CachedCandidateCrop(crop=crop, image=self._crop_image(bev_image, crop)) for crop in crops]

        for crop in crops:
            image = self._crop_image(bev_image, crop)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            keypoints, descriptors = sift.detectAndCompute(gray, None)
            cached.append(CachedCandidateCrop(crop=crop, image=image, keypoints=keypoints, descriptors=descriptors))
            self.logger.debug("crop=%s sift_keypoints=%s", crop.crop_id, len(keypoints or []))
        return cached

    def _crop_image(self, bev_image: np.ndarray, crop: CandidateCrop) -> np.ndarray:
        return bev_image[
            crop.y0_px : crop.y0_px + crop.height_px,
            crop.x0_px : crop.x0_px + crop.width_px,
        ]

    def _zones_bbox_px(self, zones: list[str]) -> tuple[int, int, int, int] | None:
        points: list[tuple[float, float]] = []
        for zone in zones:
            polygon = self._zone_polygon(zone)
            points.extend((x * self.scale, y * self.scale) for x, y in polygon)
        if not points:
            return None
        x0, y0, x1, y1 = _bbox_from_points(points)
        return int(x0), int(y0), int(x1), int(y1)

    def _expand_and_clamp(self, bbox: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = bbox
        return (
            max(0, x0 - self.margin_px),
            max(0, y0 - self.margin_px),
            min(width, x1 + self.margin_px),
            min(height, y1 + self.margin_px),
        )

    def _zones_intersecting_crop(self, crop_bbox: tuple[int, int, int, int]) -> list[str]:
        related: list[str] = []
        for zone in self.zone_mapper.all_zones():
            if not zone.startswith(("RW-", "TW-A", "TW-B", "FA-")):
                continue
            poly = [(int(x * self.scale), int(y * self.scale)) for x, y in self._zone_polygon(zone)]
            zone_bbox = tuple(int(v) for v in _bbox_from_points(poly))
            if _bbox_intersects(crop_bbox, zone_bbox):  # type: ignore[arg-type]
                related.append(zone)
        return sorted(related)

    def _zone_polygon(self, zone_name: str) -> list[tuple[float, float]]:
        for zones in self.zone_mapper.zones.values():
            if zone_name in zones:
                return zones[zone_name]
        return []
