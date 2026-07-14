"""Ultralytics validation that mirrors single-image mission prediction padding."""

from __future__ import annotations

from typing import Any


def facility_building_validator_type() -> type[Any]:
    """Return a validator using the same minimum-rectangle padding as predict.

    Ultralytics' regular detection validator adds half a stride of rectangular
    batch padding. Mission inference processes one close-up at a time with
    minimum stride-aligned padding, so facility-building validation uses
    ``batch=1`` and a dataset pad of zero to reproduce that tensor geometry.
    Imports remain lazy so workbench commands that do not need Ultralytics stay
    lightweight.
    """
    try:
        from ultralytics.data.dataset import YOLODataset
        from ultralytics.models.yolo.detect.val import DetectionValidator
        from ultralytics.utils import colorstr
    except Exception as exc:  # pragma: no cover - exercised by the calling CLI
        raise RuntimeError(f"ultralytics is required: {exc}") from exc

    class FacilityBuildingPredictValidator(DetectionValidator):
        def build_dataset(
            self,
            img_path: str,
            mode: str = "val",
            batch: int | None = None,
        ) -> Any:
            return YOLODataset(
                img_path=img_path,
                imgsz=self.args.imgsz,
                batch_size=batch,
                augment=False,
                hyp=self.args,
                rect=True,
                cache=self.args.cache or None,
                single_cls=self.args.single_cls or False,
                stride=self.stride,
                pad=0.0,
                prefix=colorstr(f"{mode}: "),
                task=self.args.task,
                classes=self.args.classes,
                data=self.data,
                fraction=1.0,
            )

    return FacilityBuildingPredictValidator
