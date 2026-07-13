"""Small resident Ultralytics runtime shared by close-up model stages."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.detectors.base_detector import precision_predict_kwargs, validate_model_class_names


class ResidentUltralyticsModel:
    def __init__(
        self,
        *,
        task_name: str,
        model_path: Path,
        class_names: dict[int, str],
        imgsz: int,
        device: str,
        precision: str,
        dummy_if_missing: bool = False,
        logger: logging.Logger | None = None,
    ):
        self.task_name = task_name
        self.model_path = model_path
        self.class_names = class_names
        self.imgsz = int(imgsz)
        self.device = str(device)
        self.precision = str(precision)
        self.dummy_if_missing = bool(dummy_if_missing)
        self.logger = logger or logging.getLogger("bda_pipeline")
        self._model = None
        self._model_failed = False
        precision_predict_kwargs(self.precision)

    def _load_model(self):
        if self._model is not None:
            return self._model
        if self._model_failed:
            return None
        if not self.model_path.is_file():
            if self.dummy_if_missing:
                self._model_failed = True
                self.logger.warning("%s model missing; no synthetic result will be generated", self.task_name)
                return None
            raise FileNotFoundError(f"{self.task_name} model not found: {self.model_path}")
        try:
            os.environ.setdefault(
                "YOLO_CONFIG_DIR",
                str(Path(tempfile.gettempdir()) / "bda_pipeline_ultralytics"),
            )
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path))
            validate_model_class_names(self._model, self.class_names, self.task_name)
            return self._model
        except Exception as exc:
            if self.dummy_if_missing:
                self._model_failed = True
                self.logger.warning(
                    "%s model load failed; no synthetic result will be generated: %s",
                    self.task_name,
                    exc,
                )
                return None
            raise RuntimeError(f"{self.task_name} model load failed: {exc}") from exc

    def predict(self, image: np.ndarray, **kwargs: Any) -> list[Any]:
        model = self._load_model()
        if model is None:
            return []
        predict_kwargs: dict[str, Any] = {
            "imgsz": self.imgsz,
            "verbose": False,
            "device": self.device,
        }
        predict_kwargs.update(precision_predict_kwargs(self.precision))
        predict_kwargs.update(kwargs)
        return list(model.predict(image, **predict_kwargs))

    def preload(self) -> None:
        if self._load_model() is None:
            raise RuntimeError(f"{self.task_name} model did not preload")

    def warmup(self, *, conf: float | None = None) -> None:
        blank = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        kwargs: dict[str, Any] = {}
        if conf is not None:
            kwargs["conf"] = float(conf)
        if not self.predict(blank, **kwargs):
            # Classification and detection can both legitimately return no
            # predictions for a blank frame. Loading success is the contract.
            self.preload()
