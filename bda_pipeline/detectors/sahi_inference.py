"""Reusable lazy-loaded SAHI inference for image-level routing flows."""

from __future__ import annotations

import gc
import inspect
import logging
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import RawDetection
from bda_pipeline.detectors.base_detector import (
    inference_confidence_floor,
    normalize_class_thresholds,
    precision_predict_kwargs,
    validate_model_class_names,
)


class SahiInferenceEngine:
    """Run sliced inference and keep the selected model resident for reuse."""

    def __init__(
        self,
        *,
        task_name: str,
        model_path: Path,
        class_names: dict[int, str],
        config: dict[str, Any],
        normalize_label: Callable[[str], str] | None = None,
        dummy_factory: Callable[[np.ndarray, str], list[RawDetection]] | None = None,
        dummy_if_missing: bool = False,
        logger: logging.Logger | None = None,
    ):
        self.task_name = task_name
        self.model_path = model_path
        self.class_names = class_names
        self.config = config
        self.normalize_label = normalize_label or (lambda value: value.lower())
        self.dummy_factory = dummy_factory
        self.dummy_if_missing = dummy_if_missing
        self.logger = logger or logging.getLogger("bda_pipeline")
        self._model = None
        self._model_failed = False
        self._plain_model = None
        self._last_effective_batch_size: int | None = None

    def model_confidence_floor(self) -> float:
        """Return the low diagnostic floor used before final class thresholds."""
        class_thresholds = normalize_class_thresholds(self.config.get("class_thresholds"))
        final_floor = inference_confidence_floor(
            float(self.config.get("conf", 0.20)),
            class_thresholds,
        )
        diagnostic_floor = float(self.config.get("diagnostic_conf", final_floor))
        if not 0.0 <= diagnostic_floor <= 1.0:
            raise ValueError(f"{self.task_name} diagnostic_conf must be between zero and one")
        return min(final_floor, diagnostic_floor)

    def predict_full_frame_raw(self, image: np.ndarray, image_name: str) -> list[RawDetection]:
        """Run the resident Ultralytics model once over the complete image."""
        started = time.perf_counter()
        model = self._load_model()
        if model is None:
            detections = self._dummy(image, image_name)
            self._log_result(detections, started, "dummy_full_frame")
            return detections
        detections = self._predict_plain_yolo(image, metadata_mode="plain_yolo")
        self._log_result(detections, started, "full_frame")
        return detections

    def predict_raw(self, image: np.ndarray, image_name: str) -> list[RawDetection]:
        started = time.perf_counter()
        model = self._load_model()
        if model is None:
            detections = self._dummy(image, image_name)
            self._log_result(detections, started, "dummy")
            return detections

        try:
            from sahi.predict import get_sliced_prediction

            kwargs: dict[str, Any] = {
                "image": image,
                "detection_model": model,
                "slice_height": int(self.config.get("slice_height", 1024)),
                "slice_width": int(self.config.get("slice_width", 1024)),
                "overlap_height_ratio": float(self.config.get("overlap_height_ratio", 0.20)),
                "overlap_width_ratio": float(self.config.get("overlap_width_ratio", 0.20)),
                "postprocess_match_threshold": float(self.config.get("postprocess_match_threshold", 0.60)),
                "verbose": 0,
            }
            parameters = inspect.signature(get_sliced_prediction).parameters
            if "postprocess_class_agnostic" in parameters:
                kwargs["postprocess_class_agnostic"] = bool(
                    self.config.get("postprocess_class_agnostic", False)
                )
            if "perform_standard_pred" in parameters:
                kwargs["perform_standard_pred"] = bool(self.config.get("perform_standard_pred", False))
            result = self._predict_sliced_with_oom_retry(
                get_sliced_prediction,
                kwargs,
                supports_batch="batch_size" in parameters,
            )
            detections = [self._to_raw(obj) for obj in result.object_prediction_list]
            self._log_result(detections, started, "sahi")
            return detections
        except Exception as exc:
            if self._is_cuda_oom(exc):
                raise RuntimeError(
                    f"{self.task_name} SAHI CUDA OOM after batch-size retries"
                ) from exc
            if not bool(self.config.get("fallback_to_full_frame", True)):
                raise RuntimeError(f"{self.task_name} SAHI inference failed: {exc}") from exc
            self.logger.warning("%s SAHI failed; trying plain YOLO: %s", self.task_name, exc)
            detections = self._predict_plain_yolo(image)
            self._log_result(detections, started, "fallback")
            return detections

    def _predict_sliced_with_oom_retry(
        self,
        predict_fn: Callable[..., Any],
        kwargs: dict[str, Any],
        *,
        supports_batch: bool,
    ) -> Any:
        if not supports_batch:
            self._last_effective_batch_size = 1
            return predict_fn(**kwargs)

        requested = max(int(self.config.get("batch_size", 4)), 1)
        minimum = max(min(int(self.config.get("min_batch_size", 1)), requested), 1)
        retry_enabled = bool(self.config.get("retry_on_cuda_oom", True))
        batch_size = requested
        while True:
            try:
                self._last_effective_batch_size = batch_size
                return predict_fn(**kwargs, batch_size=batch_size)
            except Exception as exc:
                if not retry_enabled or not self._is_cuda_oom(exc) or batch_size <= minimum:
                    raise
                next_batch = max(minimum, batch_size // 2)
                if next_batch >= batch_size:
                    raise
                self.logger.warning(
                    "%s SAHI CUDA OOM at batch_size=%s; retrying batch_size=%s",
                    self.task_name,
                    batch_size,
                    next_batch,
                )
                self._release_unused_cuda_cache()
                batch_size = next_batch

    @staticmethod
    def _is_cuda_oom(exc: BaseException) -> bool:
        return exc.__class__.__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()

    @staticmethod
    def _release_unused_cuda_cache() -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            return

    def warmup(self) -> None:
        """Warm the configured tile size and GPU batch before mission start."""
        if self._load_model() is None:
            raise RuntimeError(f"{self.task_name} model did not preload")
        height = max(int(self.config.get("slice_height", 1024)), 64)
        slice_width = max(int(self.config.get("slice_width", 1024)), 64)
        batch_size = max(min(int(self.config.get("batch_size", 1)), 4), 1)
        self.predict_raw(
            np.zeros((height, slice_width * batch_size, 3), dtype=np.uint8),
            f"__{self.task_name}_warmup__.jpg",
        )

    def warmup_full_frame(self) -> None:
        """Warm the resident model using the configured full-frame input size."""
        if self._load_model() is None:
            raise RuntimeError(f"{self.task_name} model did not preload")
        image_size = max(int(self.config.get("imgsz", self.config.get("slice_width", 640))), 64)
        self.predict_full_frame_raw(
            np.zeros((image_size, image_size, 3), dtype=np.uint8),
            f"__{self.task_name}_full_frame_warmup__.jpg",
        )

    def _load_model(self):
        if self._model is not None:
            return self._model
        if self._model_failed:
            return None
        if not self.model_path.exists():
            if self.dummy_if_missing:
                self.logger.warning("%s model missing for SAHI; using explicit dummy mode", self.task_name)
                self._model_failed = True
                return None
            raise FileNotFoundError(f"{self.task_name} model not found: {self.model_path}")
        try:
            os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "bda_pipeline_ultralytics"))
            from sahi import AutoDetectionModel

            model_conf = self.model_confidence_floor()
            self._model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics",
                model_path=str(self.model_path),
                confidence_threshold=model_conf,
                device=str(self.config.get("device", "cuda")),
                image_size=int(self.config.get("imgsz", self.config.get("slice_width", 640))),
            )
            validate_model_class_names(self._model, self.class_names, self.task_name)
            self._plain_model = getattr(self._model, "model", None)
            precision_kwargs = precision_predict_kwargs(self.config.get("precision", "fp32"))
            if self._plain_model is not None and precision_kwargs:
                overrides = getattr(self._plain_model, "overrides", None)
                if isinstance(overrides, dict):
                    overrides.update(precision_kwargs)
            return self._model
        except Exception as exc:
            if self.dummy_if_missing:
                self.logger.warning("%s SAHI model load failed; using explicit dummy mode: %s", self.task_name, exc)
                self._model_failed = True
                return None
            raise RuntimeError(f"{self.task_name} SAHI model load failed: {exc}") from exc

    def _to_raw(self, obj) -> RawDetection:
        category_name = str(getattr(obj.category, "name", "unknown")).lower()
        try:
            category_id = int(getattr(obj.category, "id"))
            label = self.class_names.get(category_id, category_name)
        except Exception:
            label = category_name
        return RawDetection(
            label=self.normalize_label(label),
            confidence=float(obj.score.value),
            bbox_xyxy=tuple(float(value) for value in obj.bbox.to_xyxy()),  # type: ignore[arg-type]
            metadata={
                "mode": "sahi",
                "task": self.task_name,
                "batch_size": self._last_effective_batch_size,
            },
        )

    def _predict_plain_yolo(
        self,
        image: np.ndarray,
        *,
        metadata_mode: str = "plain_yolo_fallback",
    ) -> list[RawDetection]:
        try:
            if self._plain_model is None:
                self._load_model()
            if self._plain_model is None:
                raise RuntimeError("loaded SAHI wrapper does not expose its Ultralytics model")
            predict_kwargs = {
                "imgsz": int(self.config.get("imgsz", self.config.get("slice_width", 1024))),
                "conf": self.model_confidence_floor(),
                "verbose": False,
                "device": str(self.config.get("device", "cuda")),
            }
            predict_kwargs.update(precision_predict_kwargs(self.config.get("precision", "fp32")))
            results = self._plain_model.predict(
                image,
                **predict_kwargs,
            )
            detections: list[RawDetection] = []
            for result in results:
                boxes = getattr(result, "boxes", None)
                if boxes is None:
                    continue
                for box in boxes:
                    class_id = int(box.cls[0])
                    detections.append(
                        RawDetection(
                            label=self.normalize_label(self.class_names.get(class_id, str(class_id))),
                            confidence=float(box.conf[0]),
                            bbox_xyxy=tuple(float(value) for value in box.xyxy[0].tolist()),  # type: ignore[arg-type]
                            metadata={"mode": metadata_mode, "task": self.task_name},
                        )
                    )
            return detections
        except Exception as exc:
            if self.dummy_if_missing:
                self.logger.warning("%s plain YOLO fallback failed; using explicit dummy mode: %s", self.task_name, exc)
                return self._dummy(image, "plain_yolo_failed")
            raise RuntimeError(f"{self.task_name} plain YOLO fallback failed: {exc}") from exc

    def _dummy(self, image: np.ndarray, image_name: str) -> list[RawDetection]:
        if not self.dummy_if_missing or self.dummy_factory is None:
            return []
        return self.dummy_factory(image, image_name)

    def _log_result(self, detections: list[RawDetection], started: float, mode: str) -> None:
        self.logger.info(
            "sahi_%s detections=%s time=%.3fs mode=%s",
            self.task_name,
            len(detections),
            time.perf_counter() - started,
            mode,
        )
