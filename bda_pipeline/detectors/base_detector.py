"""Base YOLO/dummy detector."""

from __future__ import annotations

import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.models import Detection, HomographyResult
from bda_pipeline.vision.zone_mapper import ZoneMapper


def precision_predict_kwargs(precision: str | None) -> dict[str, Any]:
    """Translate the configured precision into current Ultralytics arguments."""
    normalized = str(precision or "fp32").strip().lower()
    if normalized in {"fp32", "32", "float32"}:
        return {}
    if normalized in {"fp16", "16", "float16", "half"}:
        return {"quantize": 16}
    raise ValueError(f"unsupported inference precision: {precision!r}; expected fp16 or fp32")


def normalize_class_thresholds(value: Any) -> dict[str, float]:
    """Normalize optional per-class confidence thresholds."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("class_thresholds must be a label-to-number mapping")
    normalized: dict[str, float] = {}
    for raw_label, raw_threshold in value.items():
        label = str(raw_label).strip().lower()
        if not label:
            raise ValueError("class_thresholds contains an empty label")
        try:
            threshold = float(raw_threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"class threshold for {label!r} must be numeric") from exc
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"class threshold for {label!r} must be between 0 and 1")
        normalized[label] = threshold
    return normalized


def inference_confidence_floor(default: float, class_thresholds: dict[str, float]) -> float:
    """Return a model-level floor that cannot hide a lower class threshold."""
    return min([float(default), *class_thresholds.values()])


def passes_class_threshold(
    label: str,
    confidence: float,
    class_thresholds: dict[str, float],
    default: float,
) -> bool:
    return float(confidence) >= class_thresholds.get(str(label).lower(), float(default))


def extract_model_class_names(model: Any) -> list[str] | None:
    """Read ordered class metadata from YOLO or a SAHI YOLO wrapper."""
    candidates = [model]
    inner = getattr(model, "model", None)
    if inner is not None:
        candidates.append(inner)
        deeper = getattr(inner, "model", None)
        if deeper is not None:
            candidates.append(deeper)
    for candidate in candidates:
        raw = getattr(candidate, "names", None)
        if raw is None:
            raw = getattr(candidate, "category_mapping", None)
        if isinstance(raw, list):
            return [str(name) for name in raw]
        if isinstance(raw, dict):
            try:
                indexed = {int(key): str(name) for key, name in raw.items()}
            except (TypeError, ValueError):
                continue
            if sorted(indexed) == list(range(len(indexed))):
                return [indexed[index] for index in range(len(indexed))]
    return None


def validate_model_class_names(model: Any, expected: dict[int, str], task_name: str) -> None:
    if not expected:
        return
    actual = extract_model_class_names(model)
    expected_names = [expected[index] for index in sorted(expected)]
    if actual is None:
        raise RuntimeError(f"{task_name} model does not expose class metadata")
    if actual != expected_names:
        raise RuntimeError(
            f"{task_name} model class order mismatch: expected={expected_names}, actual={actual}"
        )


class BaseDetector:
    task_name = "base"

    def __init__(
        self,
        model_path: Path,
        imgsz: int,
        conf: float,
        class_names: dict[int, str] | None = None,
        device: str | None = None,
        precision: str = "fp32",
        class_thresholds: dict[str, float] | None = None,
        dummy_if_missing: bool = False,
        logger: logging.Logger | None = None,
    ):
        self.model_path = model_path
        self.imgsz = imgsz
        self.conf = conf
        self.class_names = class_names or {}
        self.device = device
        self.precision = precision
        precision_predict_kwargs(precision)
        self.class_thresholds = normalize_class_thresholds(class_thresholds)
        self.inference_conf = inference_confidence_floor(conf, self.class_thresholds)
        self.dummy_if_missing = dummy_if_missing
        self.logger = logger or logging.getLogger("bda_pipeline")
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        if not self.model_path.exists():
            if self.dummy_if_missing:
                self.logger.warning("%s model missing; using dummy detector", self.task_name)
                return None
            raise FileNotFoundError(self.model_path)
        try:
            os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "bda_pipeline_ultralytics"))
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path))
            validate_model_class_names(self._model, self.class_names, self.task_name)
            return self._model
        except Exception as exc:
            if self.dummy_if_missing:
                self.logger.warning("YOLO unavailable for %s; using dummy detector: %s", self.task_name, exc)
                return None
            raise

    def preload(self) -> None:
        """Load model weights before the timed mission begins."""
        if self._load_model() is None:
            raise RuntimeError(f"{self.task_name} model did not preload")

    def warmup(self) -> None:
        """Run one blank inference so CUDA kernels initialize before start."""
        model = self._load_model()
        if model is None:
            raise RuntimeError(f"{self.task_name} model did not preload")
        kwargs: dict[str, Any] = {
            "imgsz": self.imgsz,
            "conf": self.inference_conf,
            "verbose": False,
        }
        if self.device:
            kwargs["device"] = self.device
        kwargs.update(precision_predict_kwargs(self.precision))
        model.predict(np.zeros((64, 64, 3), dtype=np.uint8), **kwargs)

    def _world_to_detection(
        self,
        world: tuple[float, float],
        image: np.ndarray,
        image_name: str,
        homography: HomographyResult,
        zone_mapper: ZoneMapper,
        label: str,
        confidence: float = 0.5,
        size: str | None = None,
        status: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Detection:
        inv = np.array(homography.inverse_matrix, dtype=float)
        vec = inv @ np.array([world[0], world[1], 1.0], dtype=float)
        denom = vec[2] if abs(vec[2]) > 1e-12 else 1.0
        cx, cy = float(vec[0] / denom), float(vec[1] / denom)
        box = (cx - 20.0, cy - 20.0, cx + 20.0, cy + 20.0)
        return Detection(
            task=self.task_name,  # type: ignore[arg-type]
            label=label,
            confidence=confidence,
            bbox_xyxy=box,
            center_px=(cx, cy),
            center_world=world,
            zone=zone_mapper.point_to_zone(*world),
            size=size,
            status=status,
            image_name=image_name,
            metadata=metadata or {"mode": "dummy"},
        )

    def _dummy_predictions(
        self,
        image: np.ndarray,
        image_name: str,
        homography: HomographyResult,
        zone_mapper: ZoneMapper,
    ) -> list[Detection]:
        return []

    def _label_from_class(self, class_id: int) -> str:
        return self.class_names.get(class_id, str(class_id))

    def _map_yolo_detection(
        self,
        label: str,
        confidence: float,
        bbox: tuple[float, float, float, float],
        image_name: str,
        homography: HomographyResult,
        zone_mapper: ZoneMapper,
    ) -> Detection:
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        matrix = np.array(homography.matrix, dtype=float)
        vec = matrix @ np.array([cx, cy, 1.0], dtype=float)
        denom = vec[2] if abs(vec[2]) > 1e-12 else 1.0
        world = (float(vec[0] / denom), float(vec[1] / denom))
        return Detection(
            task=self.task_name,  # type: ignore[arg-type]
            label=label,
            confidence=float(confidence),
            bbox_xyxy=bbox,
            center_px=(float(cx), float(cy)),
            center_world=world,
            zone=zone_mapper.point_to_zone(*world),
            size=None,
            status=None,
            image_name=image_name,
            metadata={"mode": "yolo"},
        )

    def _postprocess(self, detections: list[Detection]) -> list[Detection]:
        return detections

    def predict(
        self,
        image: np.ndarray,
        image_name: str,
        homography: HomographyResult,
        zone_mapper: ZoneMapper,
    ) -> list[Detection]:
        started = time.perf_counter()
        model = self._load_model()
        if model is None:
            detections = self._dummy_predictions(image, image_name, homography, zone_mapper)
        else:
            predict_kwargs: dict[str, Any] = {
                "imgsz": self.imgsz,
                "conf": self.inference_conf,
                "verbose": False,
            }
            if self.device:
                predict_kwargs["device"] = self.device
            predict_kwargs.update(precision_predict_kwargs(self.precision))
            raw = model.predict(image, **predict_kwargs)
            detections: list[Detection] = []
            for result in raw:
                boxes = getattr(result, "boxes", None)
                if boxes is None:
                    continue
                for box in boxes:
                    xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    source_label = self._label_from_class(class_id)
                    if not passes_class_threshold(
                        source_label,
                        confidence,
                        self.class_thresholds,
                        self.conf,
                    ):
                        continue
                    det = self._map_yolo_detection(
                        source_label,
                        confidence,
                        xyxy,  # type: ignore[arg-type]
                        image_name,
                        homography,
                        zone_mapper,
                    )
                    detections.append(det)
        elapsed = time.perf_counter() - started
        self.logger.info("%s detections=%s time=%.3fs", self.task_name, len(detections), elapsed)
        return self._postprocess(detections)
