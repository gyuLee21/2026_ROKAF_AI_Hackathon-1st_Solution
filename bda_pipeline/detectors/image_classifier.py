"""Shared resident Ultralytics classification adapter."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import ClassificationPrediction
from bda_pipeline.detectors.base_detector import normalize_class_thresholds
from bda_pipeline.detectors.facility_crop import pad_image_to_square
from bda_pipeline.detectors.ultralytics_runtime import ResidentUltralyticsModel


class YoloImageClassifier:
    """Parse YOLO classification probabilities with one reusable policy."""

    def __init__(
        self,
        *,
        task_name: str,
        model_path: Path,
        imgsz: int,
        class_names: dict[int, str],
        class_thresholds: dict[str, float],
        device: str = "cuda",
        precision: str = "fp32",
        input_mode: str = "square_pad",
        pad_value: int = 114,
        dummy_if_missing: bool = False,
        logger: logging.Logger | None = None,
    ):
        self.task_name = str(task_name)
        self.class_names = {
            int(index): str(label).strip().lower()
            for index, label in class_names.items()
        }
        if sorted(self.class_names) != list(range(len(self.class_names))):
            raise ValueError(f"{self.task_name} class IDs must be contiguous from zero")
        self.class_thresholds = normalize_class_thresholds(class_thresholds)
        if set(self.class_thresholds) != set(self.class_names.values()):
            raise ValueError(
                f"{self.task_name} thresholds must exactly match classes: "
                f"expected={sorted(self.class_names.values())}, "
                f"actual={sorted(self.class_thresholds)}"
            )
        self.input_mode = str(input_mode).strip().lower()
        self.pad_value = int(pad_value)
        if self.input_mode not in {"square_pad", "raw"}:
            raise ValueError(f"{self.task_name} input_mode must be square_pad or raw")
        if not 0 <= self.pad_value <= 255:
            raise ValueError(f"{self.task_name} pad_value must be between 0 and 255")
        self.logger = logger or logging.getLogger("bda_pipeline")
        self.runtime = ResidentUltralyticsModel(
            task_name=self.task_name,
            model_path=model_path,
            class_names=self.class_names,
            imgsz=imgsz,
            device=device,
            precision=precision,
            dummy_if_missing=dummy_if_missing,
            logger=self.logger,
        )

    def prepare_input(
        self,
        image: np.ndarray,
    ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        if self.input_mode == "raw":
            return image.copy(), (0, 0, 0, 0)
        return pad_image_to_square(image, self.pad_value)

    def predict(self, image: np.ndarray, image_name: str) -> ClassificationPrediction | None:
        prepared, _ = self.prepare_input(image)
        predictions = self.predict_prepared_batch([prepared], [image_name])
        return predictions[0] if predictions else None

    def predict_prepared(
        self,
        image: np.ndarray,
        image_name: str,
    ) -> ClassificationPrediction | None:
        predictions = self.predict_prepared_batch([image], [image_name])
        return predictions[0] if predictions else None

    def predict_prepared_batch(
        self,
        images: list[np.ndarray],
        image_names: list[str],
    ) -> list[ClassificationPrediction]:
        if len(images) != len(image_names):
            raise ValueError("classification images and names must have the same length")
        if not images:
            return []
        started = time.perf_counter()
        results = self.runtime.predict(images)
        if len(results) != len(images):
            raise RuntimeError(
                f"{self.task_name} batch result count mismatch: "
                f"expected={len(images)}, actual={len(results)}"
            )
        predictions: list[ClassificationPrediction] = []
        for result, image_name in zip(results, image_names, strict=True):
            probs = getattr(result, "probs", None)
            if probs is None:
                raise RuntimeError(
                    f"{self.task_name} model did not return classification probabilities"
                )
            class_id = int(probs.top1)
            if class_id not in self.class_names:
                raise RuntimeError(
                    f"{self.task_name} returned unknown class ID {class_id}"
                )
            confidence = float(probs.top1conf)
            label = self.class_names[class_id]
            raw_data = getattr(probs, "data", None)
            values = raw_data.tolist() if raw_data is not None else []
            if len(values) != len(self.class_names):
                raise RuntimeError(
                    f"{self.task_name} probability count mismatch: "
                    f"expected={len(self.class_names)}, actual={len(values)}"
                )
            probabilities = {
                self.class_names[index]: float(value)
                for index, value in enumerate(values)
            }
            threshold = self.class_thresholds[label]
            prediction = ClassificationPrediction(
                label=label,
                confidence=confidence,
                probabilities=probabilities,
                accepted=confidence >= threshold,
            )
            predictions.append(prediction)
            self.logger.info(
                "%s label=%s confidence=%.3f threshold=%.3f accepted=%s image=%s",
                self.task_name,
                label,
                confidence,
                threshold,
                prediction.accepted,
                image_name,
            )
        self.logger.info(
            "%s batch=%s time=%.3fs",
            self.task_name,
            len(images),
            time.perf_counter() - started,
        )
        return predictions

    def preload(self) -> None:
        self.runtime.preload()

    def warmup(self, batch_size: int = 1) -> None:
        if batch_size < 1:
            raise ValueError("classification warmup batch_size must be positive")
        blank = np.zeros((self.runtime.imgsz, self.runtime.imgsz, 3), dtype=np.uint8)
        images = [blank.copy() for _ in range(batch_size)]
        self.predict_prepared_batch(
            images,
            [f"warmup-{index + 1}" for index in range(batch_size)],
        )
