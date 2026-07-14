"""Deterministic fixed-zone crop extraction for overview facilities."""

from __future__ import annotations

from typing import Any

import numpy as np

from bda_pipeline.core.event_models import FacilityRoiCrop
from bda_pipeline.detectors.facility_crop import pad_image_to_square
from bda_pipeline.vision.zone_mapper import ZoneMapper


class FacilityRoiCropper:
    def __init__(
        self,
        field_map: dict[str, Any],
        *,
        scale_px_per_cm: float,
        roi_size_cm: tuple[float, float] = (80.0, 80.0),
        roi_overrides: dict[str, list[float] | tuple[float, ...]] | None = None,
        input_mode: str = "square_pad",
        pad_value: int = 114,
    ):
        self.field_map = field_map
        self.zone_mapper = ZoneMapper(field_map)
        self.scale_px_per_cm = float(scale_px_per_cm)
        self.roi_size_cm = (float(roi_size_cm[0]), float(roi_size_cm[1]))
        self.roi_overrides = dict(roi_overrides or {})
        self.input_mode = str(input_mode).strip().lower()
        self.pad_value = int(pad_value)
        field = field_map.get("field", {})
        self.field_width_cm = float(field.get("width_cm", 0))
        self.field_height_cm = float(field.get("height_cm", 0))
        self.facility_zones = sorted(self.zone_mapper.zones_by_prefix("FA-"))
        self._validate_configuration()

    def _validate_configuration(self) -> None:
        if self.scale_px_per_cm <= 0:
            raise ValueError("overview fire scale_px_per_cm must be positive")
        if self.field_width_cm <= 0 or self.field_height_cm <= 0:
            raise ValueError("field dimensions must be positive")
        if len(self.facility_zones) != 6:
            raise ValueError(
                f"overview fire requires exactly six FA zones, found {self.facility_zones}"
            )
        if any(value <= 0 for value in self.roi_size_cm):
            raise ValueError("overview fire roi_size_cm values must be positive")
        if self.input_mode not in {"square_pad", "raw"}:
            raise ValueError("overview fire input_mode must be square_pad or raw")
        if not 0 <= self.pad_value <= 255:
            raise ValueError("overview fire pad_value must be between 0 and 255")
        unexpected = set(self.roi_overrides) - set(self.facility_zones)
        if unexpected:
            raise ValueError(f"overview fire ROI overrides have unknown zones: {sorted(unexpected)}")
        for zone in self.facility_zones:
            self.world_bbox_for_zone(zone)

    def world_bbox_for_zone(self, zone: str) -> tuple[float, float, float, float]:
        raw_override = self.roi_overrides.get(zone)
        if raw_override is not None:
            if len(raw_override) != 4:
                raise ValueError(f"overview fire ROI override for {zone} must contain four values")
            bbox = tuple(float(value) for value in raw_override)
        else:
            center_x, center_y = self.zone_mapper.zone_center(zone)
            width, height = self.roi_size_cm
            bbox = (
                center_x - width / 2.0,
                center_y - height / 2.0,
                center_x + width / 2.0,
                center_y + height / 2.0,
            )
        x1, y1, x2, y2 = bbox
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"overview fire ROI for {zone} has no area: {bbox}")
        if x1 < 0 or y1 < 0 or x2 > self.field_width_cm or y2 > self.field_height_cm:
            raise ValueError(f"overview fire ROI for {zone} is outside the field: {bbox}")
        return bbox

    def pixel_bbox_for_zone(self, zone: str) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.world_bbox_for_zone(zone)
        scale = self.scale_px_per_cm
        return tuple(int(round(value * scale)) for value in (x1, y1, x2, y2))  # type: ignore[return-value]

    def extract(
        self,
        bev_image: np.ndarray,
        *,
        source_overview_id: str | None = None,
        map_version: int | None = None,
    ) -> list[FacilityRoiCrop]:
        if bev_image.ndim != 3 or bev_image.shape[2] < 3:
            raise ValueError("overview BEV must be a color image")
        expected_width = int(round(self.field_width_cm * self.scale_px_per_cm))
        expected_height = int(round(self.field_height_cm * self.scale_px_per_cm))
        if tuple(bev_image.shape[:2]) != (expected_height, expected_width):
            raise ValueError(
                "overview BEV shape mismatch: "
                f"expected={(expected_height, expected_width)}, actual={bev_image.shape[:2]}"
            )
        crops: list[FacilityRoiCrop] = []
        for crop_index, zone in enumerate(self.facility_zones, start=1):
            left, top, right, bottom = self.pixel_bbox_for_zone(zone)
            if not (0 <= left < right <= expected_width and 0 <= top < bottom <= expected_height):
                raise ValueError(
                    f"overview fire pixel ROI for {zone} is outside the BEV: "
                    f"{(left, top, right, bottom)}"
                )
            crop = bev_image[top:bottom, left:right].copy()
            if crop.size == 0:
                raise ValueError(f"overview fire ROI for {zone} produced an empty crop")
            if self.input_mode == "square_pad":
                prepared, padding = pad_image_to_square(crop, self.pad_value)
            else:
                prepared, padding = crop, (0, 0, 0, 0)
            crops.append(
                FacilityRoiCrop(
                    zone=zone,
                    crop_index=crop_index,
                    world_bbox_cm=self.world_bbox_for_zone(zone),
                    bev_bbox_xyxy=(left, top, right, bottom),
                    padding_ltrb=padding,
                    image=prepared,
                    source_overview_id=source_overview_id,
                    map_version=map_version,
                )
            )
        return crops
