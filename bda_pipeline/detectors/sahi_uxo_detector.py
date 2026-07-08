"""SAHI-style sliced UXO detector for low-altitude images."""

from __future__ import annotations

import inspect
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import RawDetection


class SahiUXODetector:
    def __init__(
        self,
        model_path: Path,
        class_map: dict,
        config: dict[str, Any],
        dummy_if_missing: bool = True,
        logger: logging.Logger | None = None,
    ):
        self.model_path = model_path
        self.class_names = {int(k): v for k, v in class_map.get("uxo", {}).get("classes", {}).items()}
        self.config = config
        self.dummy_if_missing = dummy_if_missing
        self.logger = logger or logging.getLogger("bda_pipeline")
        self._model = None
        self._model_failed = False

    def predict_raw(self, image: np.ndarray, image_name: str) -> list[RawDetection]:
        started = time.perf_counter()
        model = self._load_model()
        if model is None:
            detections = self._dummy_predictions(image, image_name) if self.dummy_if_missing else []
            self.logger.info("sahi_uxo detections=%s time=%.3fs mode=dummy", len(detections), time.perf_counter() - started)
            return detections

        try:
            from sahi.predict import get_sliced_prediction

            kwargs = {
                "image": image,
                "detection_model": model,
                "slice_height": int(self.config.get("slice_height", 1024)),
                "slice_width": int(self.config.get("slice_width", 1024)),
                "overlap_height_ratio": float(self.config.get("overlap_height_ratio", 0.20)),
                "overlap_width_ratio": float(self.config.get("overlap_width_ratio", 0.20)),
                "postprocess_match_threshold": float(self.config.get("postprocess_match_threshold", 0.45)),
                "verbose": 0,
            }
            signature = inspect.signature(get_sliced_prediction)
            if "batch_size" in signature.parameters:
                kwargs["batch_size"] = int(self.config.get("batch_size", 4))
            result = get_sliced_prediction(**kwargs)
            detections = [self._object_prediction_to_raw(obj) for obj in result.object_prediction_list]
            self.logger.info("sahi_uxo detections=%s time=%.3fs mode=sahi", len(detections), time.perf_counter() - started)
            return detections
        except Exception as exc:
            self.logger.warning("SAHI prediction failed; falling back to plain YOLO or dummy: %s", exc)
            detections = self._predict_plain_yolo(image)
            if not detections and self.dummy_if_missing:
                detections = self._dummy_predictions(image, image_name)
            self.logger.info("sahi_uxo detections=%s time=%.3fs mode=fallback", len(detections), time.perf_counter() - started)
            return detections

    def _load_model(self):
        if self._model is not None:
            return self._model
        if self._model_failed:
            return None
        if not self.model_path.exists():
            self.logger.warning("UXO model missing for SAHI; using dummy detector")
            self._model_failed = True
            return None
        try:
            os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "bda_pipeline_ultralytics"))
            from sahi import AutoDetectionModel

            self._model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics",
                model_path=str(self.model_path),
                confidence_threshold=float(self.config.get("conf", 0.20)),
                device=str(self.config.get("device", "cuda")),
            )
            return self._model
        except Exception as exc:
            self.logger.warning("SAHI model load failed: %s", exc)
            self._model_failed = True
            return None

    def _object_prediction_to_raw(self, obj) -> RawDetection:
        bbox = tuple(float(v) for v in obj.bbox.to_xyxy())
        category_name = str(getattr(obj.category, "name", "missile")).lower()
        try:
            category_id = int(getattr(obj.category, "id"))
            label = self.class_names.get(category_id, category_name)
        except Exception:
            label = category_name
        return RawDetection(
            label=self._normalize_label(label),
            confidence=float(obj.score.value),
            bbox_xyxy=bbox,  # type: ignore[arg-type]
            metadata={"mode": "sahi"},
        )

    def _predict_plain_yolo(self, image: np.ndarray) -> list[RawDetection]:
        if not self.model_path.exists():
            return []
        try:
            from ultralytics import YOLO

            model = YOLO(str(self.model_path))
            raw = model.predict(
                image,
                imgsz=int(self.config.get("slice_width", 1024)),
                conf=float(self.config.get("conf", 0.20)),
                verbose=False,
            )
            detections: list[RawDetection] = []
            for result in raw:
                boxes = getattr(result, "boxes", None)
                if boxes is None:
                    continue
                for box in boxes:
                    class_id = int(box.cls[0])
                    detections.append(
                        RawDetection(
                            label=self._normalize_label(self.class_names.get(class_id, str(class_id))),
                            confidence=float(box.conf[0]),
                            bbox_xyxy=tuple(float(v) for v in box.xyxy[0].tolist()),  # type: ignore[arg-type]
                            metadata={"mode": "plain_yolo_fallback"},
                        )
                    )
            return detections
        except Exception as exc:
            self.logger.warning("plain YOLO fallback failed: %s", exc)
            return []

    def _dummy_predictions(self, image: np.ndarray, image_name: str) -> list[RawDetection]:
        h, w = image.shape[:2]
        cx, cy = w * 0.65, h * 0.55
        box = (cx - 18.0, cy - 18.0, cx + 18.0, cy + 18.0)
        return [
            RawDetection(
                label="missile",
                confidence=0.45,
                bbox_xyxy=box,
                metadata={"mode": "dummy", "image_name": image_name},
            )
        ]

    def _normalize_label(self, label: str) -> str:
        value = label.lower()
        if value == "misile":
            return "missile"
        if value not in {"cluster", "dumb", "missile"}:
            return "missile"
        return value
