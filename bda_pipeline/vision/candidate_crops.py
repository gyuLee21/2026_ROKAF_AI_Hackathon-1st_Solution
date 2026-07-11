"""Build reusable BEV candidate crops for low-altitude registration."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from bda_pipeline.core.event_models import CandidateCrop, CachedCandidateCrop
from bda_pipeline.vision.zone_mapper import ZoneMapper


def _bbox_from_points(points: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_intersects(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return ax0 <= bx1 and ax1 >= bx0 and ay0 <= by1 and ay1 >= by0


class CandidateCropBuilder:
    """Create six broad, overlapping search regions from the fixed reference BEV."""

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
        height, width = bev_image.shape[:2]
        out_dir.mkdir(parents=True, exist_ok=True)
        specs = self._default_specs()
        crops: list[CandidateCrop] = []
        for crop_id, zones in specs[: self.max_crops]:
            bbox = self._zones_bbox_px(zones)
            if bbox is None:
                continue
            x0, y0, x1, y1 = self._expand_and_clamp(bbox, width, height)
            if x1 <= x0 or y1 <= y0:
                continue
            crop_image = bev_image[y0:y1, x0:x1]
            path = out_dir / f"{crop_id}.jpg"
            try:
                import cv2

                if not cv2.imwrite(str(path), crop_image):
                    path = None  # type: ignore[assignment]
            except Exception:
                path = None  # type: ignore[assignment]
            crops.append(
                CandidateCrop(
                    crop_id=crop_id,
                    x0_px=x0,
                    y0_px=y0,
                    width_px=x1 - x0,
                    height_px=y1 - y0,
                    zones=self._zones_intersecting_crop((x0, y0, x1, y1)),
                    image_path=path,
                )
            )
        self.logger.info("candidate crops built=%s ids=%s", len(crops), [crop.crop_id for crop in crops])
        return crops

    def build_cache(
        self,
        bev_image: np.ndarray,
        crops: list[CandidateCrop],
        sift_nfeatures: int = 4000,
    ) -> list[CachedCandidateCrop]:
        try:
            import cv2

            sift = cv2.SIFT_create(nfeatures=int(sift_nfeatures))
        except Exception as exc:
            self.logger.warning("SIFT unavailable; candidate crop cache failed: %s", exc)
            return []

        cached: list[CachedCandidateCrop] = []
        for crop in crops:
            image = self._crop_image(bev_image, crop)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            keypoints, descriptors = sift.detectAndCompute(gray, None)
            cached.append(
                CachedCandidateCrop(
                    crop=crop,
                    image=image,
                    keypoints=keypoints,
                    descriptors=descriptors,
                )
            )
            self.logger.info("candidate crop=%s sift_features=%s", crop.crop_id, len(keypoints or []))
        return cached

    def _default_specs(self) -> list[tuple[str, list[str]]]:
        all_zones = self.zone_mapper.all_zones()
        return [
            ("rw", [zone for zone in all_zones if zone.startswith("RW-")]),
            ("tw_a", [zone for zone in all_zones if zone.startswith("TW-A")]),
            ("tw_b", [zone for zone in all_zones if zone.startswith("TW-B")]),
            ("rw_tw", [zone for zone in all_zones if zone.startswith(("RW-", "TW-A", "TW-B"))]),
            ("fa_top", [zone for zone in all_zones if zone in {"FA-01", "FA-02", "FA-03"}]),
            ("fa_bottom", [zone for zone in all_zones if zone in {"FA-04", "FA-05", "FA-06"}]),
        ]

    def _crop_image(self, bev_image: np.ndarray, crop: CandidateCrop) -> np.ndarray:
        return bev_image[
            crop.y0_px : crop.y0_px + crop.height_px,
            crop.x0_px : crop.x0_px + crop.width_px,
        ]

    def _zones_bbox_px(self, zones: list[str]) -> tuple[int, int, int, int] | None:
        points: list[tuple[float, float]] = []
        for zone in zones:
            points.extend((x * self.scale, y * self.scale) for x, y in self._zone_polygon(zone))
        if not points:
            return None
        x0, y0, x1, y1 = _bbox_from_points(points)
        return int(x0), int(y0), int(x1), int(y1)

    def _expand_and_clamp(
        self,
        bbox: tuple[int, int, int, int],
        width: int,
        height: int,
    ) -> tuple[int, int, int, int]:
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
            polygon = [(int(x * self.scale), int(y * self.scale)) for x, y in self._zone_polygon(zone)]
            zone_bbox = tuple(int(value) for value in _bbox_from_points(polygon))
            if _bbox_intersects(crop_bbox, zone_bbox):  # type: ignore[arg-type]
                related.append(zone)
        return sorted(related)

    def _zone_polygon(self, zone_name: str) -> list[tuple[float, float]]:
        for zones in self.zone_mapper.zones.values():
            if zone_name in zones:
                return zones[zone_name]
        return []
