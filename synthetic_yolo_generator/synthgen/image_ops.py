"""Lossless image operations, alpha geometry, and YOLO conversion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps


@dataclass(frozen=True)
class BackgroundImage:
    path: Path
    rgb: np.ndarray
    icc_profile: bytes | None

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])


@dataclass(frozen=True)
class RenderedCutout:
    premultiplied_rgb: np.ndarray
    alpha: np.ndarray
    collision_mask: np.ndarray
    local_bbox: tuple[int, int, int, int]
    source_size: tuple[int, int]
    rendered_size: tuple[int, int]
    scale: float

    @property
    def width(self) -> int:
        return int(self.alpha.shape[1])

    @property
    def height(self) -> int:
        return int(self.alpha.shape[0])


def alpha_bbox(alpha: np.ndarray, threshold: int) -> tuple[int, int, int, int]:
    if alpha.ndim != 2:
        raise ValueError("alpha mask must be two-dimensional")
    ys, xs = np.nonzero(alpha >= int(threshold))
    if xs.size == 0:
        raise ValueError(f"alpha mask has no pixels at or above threshold {threshold}")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def load_background(path: Path) -> BackgroundImage:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened)
        icc_profile = image.info.get("icc_profile")
        if image.mode == "RGBA":
            alpha = np.asarray(image.getchannel("A"), dtype=np.uint8)
            if np.any(alpha != 255):
                raise ValueError(f"background must be fully opaque: {path}")
            image = image.convert("RGB")
        elif image.mode != "RGB":
            raise ValueError(f"background must use RGB or opaque RGBA pixels, found {image.mode}: {path}")
        rgb = np.asarray(image, dtype=np.uint8).copy()
    if rgb.shape[0] < 32 or rgb.shape[1] < 32:
        raise ValueError(f"background is too small: {path} ({rgb.shape[1]}x{rgb.shape[0]})")
    return BackgroundImage(path=path, rgb=rgb, icc_profile=icc_profile)


def load_rgba_cutout(path: Path, alpha_threshold: int) -> np.ndarray:
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError(f"cutout must be a PNG file: {path}")
        if "A" not in image.getbands():
            raise ValueError(f"cutout must have a real alpha channel (RGBA PNG): {path}")
        rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()
    # Validate the configured labeling/collision mask, then trim every fully
    # transparent pixel. The original asset itself is never modified.
    alpha_bbox(rgba[..., 3], alpha_threshold)
    x0, y0, x1, y1 = alpha_bbox(rgba[..., 3], 1)
    return rgba[y0:y1, x0:x1].copy()


def _resize_channel(channel: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(channel.astype(np.uint8), mode="L")
    return np.asarray(image.resize(size, resample=Image.Resampling.LANCZOS), dtype=np.uint8)


def render_cutout(
    rgba: np.ndarray,
    fit_box: tuple[int, int],
    random_scale: float,
    alpha_threshold: int,
) -> RenderedCutout:
    source_h, source_w = rgba.shape[:2]
    fit_w, fit_h = max(1, int(fit_box[0])), max(1, int(fit_box[1]))
    contain_scale = min(fit_w / source_w, fit_h / source_h)
    applied_scale = float(contain_scale * random_scale)
    target_w = max(1, int(round(source_w * applied_scale)))
    target_h = max(1, int(round(source_h * applied_scale)))

    alpha_float = rgba[..., 3:4].astype(np.float32) / 255.0
    premultiplied = np.rint(rgba[..., :3].astype(np.float32) * alpha_float).astype(np.uint8)
    resized_premul = np.stack(
        [_resize_channel(premultiplied[..., channel], (target_w, target_h)) for channel in range(3)],
        axis=2,
    )
    resized_alpha = _resize_channel(rgba[..., 3], (target_w, target_h))

    # LANCZOS may create a one-pixel, low-alpha halo. Retain it for smooth
    # compositing but trim the canvas around alpha > 0.
    x0, y0, x1, y1 = alpha_bbox(resized_alpha, 1)
    resized_premul = resized_premul[y0:y1, x0:x1].copy()
    resized_alpha = resized_alpha[y0:y1, x0:x1].copy()
    local_bbox = alpha_bbox(resized_alpha, alpha_threshold)
    collision_mask = resized_alpha >= int(alpha_threshold)
    return RenderedCutout(
        premultiplied_rgb=resized_premul,
        alpha=resized_alpha,
        collision_mask=collision_mask,
        local_bbox=local_bbox,
        source_size=(source_w, source_h),
        rendered_size=(int(resized_alpha.shape[1]), int(resized_alpha.shape[0])),
        scale=float(random_scale),
    )


def compose_rgb(
    background: np.ndarray,
    placements: list[Any],
) -> tuple[np.ndarray, np.ndarray]:
    canvas = background.astype(np.float32).copy()
    changed_mask = np.zeros(background.shape[:2], dtype=bool)
    for placement in placements:
        rendered = placement.rendered
        x, y = placement.canvas_xy
        h, w = rendered.alpha.shape
        alpha = rendered.alpha.astype(np.float32)[..., None] / 255.0
        roi = canvas[y : y + h, x : x + w]
        roi[:] = rendered.premultiplied_rgb.astype(np.float32) + roi * (1.0 - alpha)
        changed_mask[y : y + h, x : x + w] |= rendered.alpha > 0
    result = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
    return result, changed_mask


def bbox_to_yolo(
    bbox: tuple[int, int, int, int], image_width: int, image_height: int
) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bbox
    if not (0 <= x0 < x1 <= image_width and 0 <= y0 < y1 <= image_height):
        raise ValueError(f"bbox outside image: bbox={bbox}, size={image_width}x{image_height}")
    return (
        ((x0 + x1) / 2.0) / image_width,
        ((y0 + y1) / 2.0) / image_height,
        (x1 - x0) / image_width,
        (y1 - y0) / image_height,
    )


def make_allowed_mask(
    width: int,
    height: int,
    allowed_region: dict[str, Any],
    masks_dir: Path,
    background_stem: str,
) -> tuple[np.ndarray, Path | None]:
    override = _find_mask_override(masks_dir, background_stem)
    if override is not None:
        with Image.open(override) as image:
            mask_image = image.convert("L")
            if mask_image.size != (width, height):
                raise ValueError(
                    f"allowed mask size mismatch for {background_stem}: "
                    f"mask={mask_image.size}, background={(width, height)}"
                )
            return np.asarray(mask_image, dtype=np.uint8) > 0, override

    mode = str(allowed_region.get("mode", "full_image")).lower()
    if mode == "full_image":
        return np.ones((height, width), dtype=bool), None
    if mode != "normalized_polygons":
        raise ValueError(f"unsupported allowed region mode: {mode}")
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    for polygon in allowed_region.get("polygons", []):
        points = [
            (int(round(float(x) * (width - 1))), int(round(float(y) * (height - 1))))
            for x, y in polygon
        ]
        draw.polygon(points, fill=255)
    return np.asarray(image, dtype=np.uint8) > 0, None


def _find_mask_override(masks_dir: Path, background_stem: str) -> Path | None:
    for suffix in (".png", ".PNG"):
        candidate = masks_dir / f"{background_stem}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def save_png(
    path: Path,
    rgb: np.ndarray,
    compress_level: int,
    icc_profile: bytes | None = None,
) -> None:
    image = Image.fromarray(rgb, mode="RGB")
    kwargs: dict[str, Any] = {
        "format": "PNG",
        "compress_level": int(compress_level),
        "optimize": False,
    }
    if icc_profile:
        kwargs["icc_profile"] = icc_profile
    image.save(path, **kwargs)


def draw_preview(rgb: np.ndarray, placements: list[Any]) -> Image.Image:
    image = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(image)
    palette = ((255, 64, 64), (64, 255, 64), (64, 160, 255), (255, 190, 32))
    for placement in placements:
        color = palette[placement.class_spec.class_id % len(palette)]
        x0, y0, x1, y1 = placement.bbox
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=color, width=2)
        label = f"{placement.class_spec.class_id}:{placement.class_spec.name}"
        if placement.slot_id:
            label += f" {placement.slot_id}"
        text_y = max(0, y0 - 12)
        draw.rectangle((x0, text_y, x0 + max(72, 7 * len(label)), text_y + 12), fill=color)
        draw.text((x0 + 2, text_y), label, fill=(0, 0, 0))
    return image
