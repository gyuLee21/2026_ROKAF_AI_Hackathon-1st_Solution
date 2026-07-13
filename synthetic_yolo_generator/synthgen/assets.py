"""RGBA cutout discovery and balanced variant selection."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ClassSpec
from .image_ops import load_rgba_cutout


@dataclass(frozen=True)
class CutoutAsset:
    class_spec: ClassSpec
    path: Path
    rgba: np.ndarray


class CutoutLibrary:
    def __init__(
        self,
        classes: tuple[ClassSpec, ...],
        alpha_threshold: int,
        min_variants: int,
        prefer_unique_within_image: bool,
        balance_usage: bool,
    ):
        self.classes = classes
        self.alpha_threshold = int(alpha_threshold)
        self.min_variants = int(min_variants)
        self.prefer_unique_within_image = bool(prefer_unique_within_image)
        self.balance_usage = bool(balance_usage)
        self.assets_by_class: dict[str, tuple[CutoutAsset, ...]] = {}
        self.usage: Counter[str] = Counter()
        self._load()

    def _load(self) -> None:
        for spec in self.classes:
            paths = sorted(
                path
                for path in spec.cutout_dir.glob("*")
                if path.is_file() and path.suffix.lower() == ".png"
            )
            if len(paths) < self.min_variants:
                raise ValueError(
                    f"class '{spec.name}' needs at least {self.min_variants} RGBA PNG cutouts; "
                    f"found {len(paths)} in {spec.cutout_dir}"
                )
            assets = tuple(
                CutoutAsset(
                    class_spec=spec,
                    path=path,
                    rgba=load_rgba_cutout(path, self.alpha_threshold),
                )
                for path in paths
            )
            self.assets_by_class[spec.name] = assets

    def choose(
        self,
        class_name: str,
        rng: random.Random,
        used_in_image: set[str],
        tentative_usage: Counter[str],
    ) -> CutoutAsset:
        assets = list(self.assets_by_class[class_name])
        if self.prefer_unique_within_image:
            unused = [asset for asset in assets if str(asset.path) not in used_in_image]
            if unused:
                assets = unused
        if self.balance_usage:
            effective = {
                str(asset.path): self.usage[str(asset.path)] + tentative_usage[str(asset.path)]
                for asset in assets
            }
            minimum = min(effective.values())
            candidates = [asset for asset in assets if effective[str(asset.path)] == minimum]
        else:
            candidates = assets
        asset = rng.choice(candidates)
        tentative_usage[str(asset.path)] += 1
        used_in_image.add(str(asset.path))
        return asset

    def commit(self, tentative_usage: Counter[str]) -> None:
        self.usage.update(tentative_usage)

    def usage_by_relative_path(self, root: Path) -> dict[str, int]:
        result: dict[str, int] = {}
        for assets in self.assets_by_class.values():
            for asset in assets:
                result[str(asset.path.relative_to(root)).replace("\\", "/")] = self.usage[str(asset.path)]
        return dict(sorted(result.items()))
