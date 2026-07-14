"""Run one mission detector with its operational preprocessing and collect timings."""

from __future__ import annotations

import logging
import math
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import numpy as np

from bda_pipeline.core.event_models import (
    FacilityCloseupTarget,
    FacilityConditionPrediction,
    RawDetection,
)
from bda_pipeline.detectors.factory import (
    make_facility_building_detector,
    make_facility_closeup_detector,
    make_facility_condition_classifier,
    make_low_alt_hazards_detector,
    make_overview_fire_classifier,
)
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.vision.aruco_homography import ArucoHomographyEstimator
from bda_pipeline.vision.debug_draw import (
    draw_facility_closeup_selection,
    draw_overview_fire_classifications,
)
from bda_pipeline.vision.overview_map import OverviewMapBuilder
from bda_pipeline.vision.preprocess import ImagePreprocessor, load_image, save_image
from bda_pipeline.vision.zone_mapper import ZoneMapper


Task = Literal[
    "overview_fire",
    "low_alt_hazards",
    "facility_building",
    "facility_condition",
    "facility_closeup",
]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_SUFFIXES else []
    if not path.is_dir():
        return []
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def _sync_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        return


def _gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {"python": platform.python_version(), "cuda_available": False}
    try:
        import torch

        info.update({"torch": torch.__version__, "cuda_available": torch.cuda.is_available()})
        if torch.cuda.is_available():
            info.update(
                {
                    "cuda_version": torch.version.cuda,
                    "gpu_name": torch.cuda.get_device_name(0),
                    "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
                    "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 1024**2, 2),
                }
            )
    except Exception as exc:
        info["torch_error"] = str(exc)
    return info


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _draw_raw(image: np.ndarray, detections: list[RawDetection], path: Path) -> None:
    try:
        import cv2
    except Exception:
        return
    canvas = image.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(value) for value in det.bbox_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            canvas,
            f"{det.label} {det.confidence:.2f}",
            (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
        )
    save_image(path, canvas)


def _draw_classification(
    image: np.ndarray,
    prediction: FacilityConditionPrediction | None,
    path: Path,
) -> None:
    try:
        import cv2
    except Exception:
        return
    canvas = image.copy()
    text = "no classification result"
    if prediction is not None:
        text = f"{prediction.label} {prediction.confidence:.3f} accepted={prediction.accepted}"
    cv2.putText(canvas, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
    cv2.putText(canvas, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    save_image(path, canvas)


class ModelBenchmark:
    def __init__(self, config: dict[str, Any], task: Task, out_dir: Path, logger: logging.Logger):
        self.config = config
        self.task = task
        self.out_dir = out_dir
        self.logger = logger
        self.zone_mapper = ZoneMapper(config["field_map"])
        self.preprocessing = config.get("event_pipeline", {}).get("preprocessing", {})
        self.preprocessor = ImagePreprocessor(self.preprocessing, logger=logger)
        self.detector = self._make_detector()
        self.overview_builder = self._make_overview_builder() if task == "overview_fire" else None
        self.aruco = self._make_aruco() if task == "overview_fire" else None

    def _make_detector(self):
        if self.task == "overview_fire":
            return make_overview_fire_classifier(self.config, self.logger)
        if self.task == "low_alt_hazards":
            return make_low_alt_hazards_detector(self.config, self.logger)
        if self.task == "facility_building":
            return make_facility_building_detector(self.config, self.logger)
        if self.task == "facility_condition":
            return make_facility_condition_classifier(self.config, self.logger)
        return make_facility_closeup_detector(self.config, self.logger)

    def _make_overview_builder(self) -> OverviewMapBuilder:
        event_cfg = self.config.get("event_pipeline", {})
        overview_cfg = event_cfg.get("overview", {})
        return OverviewMapBuilder(
            field_map=self.config["field_map"],
            scale_px_per_cm=float(event_cfg.get("map_scale_px_per_cm", 10)),
            expected_aruco_ids=list(overview_cfg.get("expected_aruco_ids", [1, 2, 3, 4])),
            min_expected_markers=int(overview_cfg.get("min_expected_markers", 4)),
            use_marker_corners=bool(overview_cfg.get("use_marker_corners", True)),
            logger=self.logger,
        )

    def _make_aruco(self) -> ArucoHomographyEstimator:
        cfg = self.config.get("homography", {})
        overview_cfg = self.config.get("event_pipeline", {}).get("overview", {})
        return ArucoHomographyEstimator(
            field_map=self.config["field_map"],
            dictionary_name=cfg.get("aruco_dictionary", "DICT_4X4_50"),
            min_markers=int(cfg.get("min_markers", 4)),
            cache_file=Path(cfg.get("cache_file", "data/archive/homography_cache.json")),
            use_marker_corners=bool(overview_cfg.get("use_marker_corners", True)),
            logger=self.logger,
        )

    def run(self, images: list[Path]) -> dict[str, Any]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        total_started = time.perf_counter()
        for index, path in enumerate(images, start=1):
            try:
                record = self._run_one(index, path)
                records.append(record)
                print(
                    f"[{index}/{len(images)}] {path.name}: detections={record['detection_count']} "
                    f"preprocess={record['preprocess_sec']:.3f}s inference={record['inference_sec']:.3f}s"
                )
            except Exception as exc:
                records.append({"image": str(path), "ok": False, "error": str(exc)})
                print(f"[{index}/{len(images)}] {path.name}: ERROR {exc}")
        inference_times = [float(item["inference_sec"]) for item in records if item.get("ok")]
        report = {
            "task": self.task,
            "image_count": len(images),
            "success_count": sum(bool(item.get("ok")) for item in records),
            "total_sec": time.perf_counter() - total_started,
            "first_inference_sec_including_lazy_load": inference_times[0] if inference_times else None,
            "inference_mean_sec": sum(inference_times) / len(inference_times) if inference_times else None,
            "inference_p50_sec": _percentile(inference_times, 0.50) if inference_times else None,
            "inference_p95_sec": _percentile(inference_times, 0.95) if inference_times else None,
            "inference_max_sec": max(inference_times) if inference_times else None,
            "gpu": _gpu_info(),
            "images": records,
        }
        atomic_write_json(self.out_dir / "benchmark.json", report)
        return report

    def _run_one(self, index: int, path: Path) -> dict[str, Any]:
        preprocess_started = time.perf_counter()
        image = self.preprocessor.process(load_image(path))
        inference_image = image
        overview = None
        if self.task == "overview_fire":
            assert self.aruco is not None and self.overview_builder is not None
            markers = self.aruco.detect_markers(image)
            if not self.overview_builder.is_overview(markers):
                raise RuntimeError(f"expected four configured ArUco markers; detected {[m.marker_id for m in markers]}")
            overview, inference_image = self.overview_builder.build(
                image_id=f"{index:04d}_{path.stem}",
                image=image,
                markers=markers,
                out_dir=self.out_dir / "bev",
                map_version=index,
            )
            if overview is None or inference_image is None:
                raise RuntimeError("failed to create overview BEV")
        preprocess_sec = time.perf_counter() - preprocess_started

        _sync_cuda()
        inference_started = time.perf_counter()
        if self.task == "overview_fire":
            assert overview is not None
            overview_fire_result = self.detector.predict(
                inference_image, path.name, overview
            )
            serializable = [item.to_dict() for item in overview_fire_result.detections]
        elif self.task in {"low_alt_hazards", "facility_building"}:
            raw = self.detector.predict_raw(inference_image, path.name)
            serializable = [asdict(item) for item in raw]
        elif self.task == "facility_condition":
            classification = self.detector.predict(inference_image, path.name)
            serializable = [classification.to_dict()] if classification is not None else []
        else:  # integrated facility_closeup
            target = FacilityCloseupTarget("FA-01", self.zone_mapper.zone_center("FA-01"), "benchmark", 0)
            closeup_result = self.detector.predict(inference_image, path.name, target)
            serializable = [closeup_result.to_dict()]
        _sync_cuda()
        inference_sec = time.perf_counter() - inference_started
        annotation_started = time.perf_counter()
        if self.task in {"low_alt_hazards", "facility_building"}:
            _draw_raw(inference_image, raw, self.out_dir / "annotated" / f"{path.stem}.jpg")
        elif self.task == "facility_condition":
            _draw_classification(
                inference_image,
                classification,
                self.out_dir / "annotated" / f"{path.stem}.jpg",
            )
        elif self.task == "facility_closeup":
            draw_facility_closeup_selection(
                inference_image,
                closeup_result,
                self.out_dir / "annotated" / f"{path.stem}.jpg",
            )
            if closeup_result.classification_crop is not None:
                save_image(
                    self.out_dir / "crops" / f"{path.stem}.jpg",
                    closeup_result.classification_crop,
                )
        else:
            draw_overview_fire_classifications(
                inference_image,
                overview_fire_result,
                self.out_dir / "annotated" / f"{path.stem}.jpg",
            )
            for crop in overview_fire_result.crops:
                save_image(
                    self.out_dir / "crops" / f"{path.stem}__{crop.zone}.png",
                    crop.image,
                )
        annotation_sec = time.perf_counter() - annotation_started
        detection_count = len(serializable)
        if self.task == "facility_closeup":
            detection_count = 1 if closeup_result.final_detection is not None else 0
        record = {
            "image": str(path),
            "ok": True,
            "shape": list(image.shape),
            "preprocess_sec": preprocess_sec,
            "inference_sec": inference_sec,
            "annotation_sec": annotation_sec,
            "detection_count": detection_count,
            "detections": serializable,
        }
        if self.task == "facility_closeup":
            record.update(
                {
                    "building_candidate_count": len(closeup_result.building_candidates),
                    "fallback_used": closeup_result.fallback_used,
                    "selected_bbox": closeup_result.selected_bbox,
                    "crop_bbox": closeup_result.crop_bbox,
                    "classification": (
                        closeup_result.classification.to_dict()
                        if closeup_result.classification is not None
                        else None
                    ),
                    "stage_timings": closeup_result.timings,
                }
            )
        elif self.task == "overview_fire":
            record.update(
                {
                    "complete": overview_fire_result.complete,
                    "uncertain_zones": list(overview_fire_result.uncertain_zones),
                    "classifications": [
                        crop.to_dict() for crop in overview_fire_result.crops
                    ],
                    "overview_crop_sec": overview_fire_result.timings.get(
                        "overview_crop_sec", 0.0
                    ),
                    "overview_fire_batch_sec": overview_fire_result.timings.get(
                        "overview_fire_batch_sec", 0.0
                    ),
                }
            )
        return record
