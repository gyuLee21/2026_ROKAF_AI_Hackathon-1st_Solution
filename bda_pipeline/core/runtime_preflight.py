"""Fail-fast checks for a real competition mission."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from bda_pipeline.calibration.camera_profile import load_camera_profile
from bda_pipeline.core.models import MissionResult
from bda_pipeline.detectors.base_detector import (
    inference_confidence_floor,
    normalize_class_thresholds,
    precision_predict_kwargs,
)
from bda_pipeline.io.dashboard_client import resolve_dashboard_json_url
from bda_pipeline.reporting.json_builder import (
    JSON_FILENAMES,
    MissionJsonBuilder,
    WIRE_VALUE_CONTRACT,
)
from bda_pipeline.reporting.schema_validator import SchemaValidator
from bda_pipeline.vision.facility_roi import FacilityRoiCropper
from bda_pipeline.vision.zone_mapper import ZoneMapper


MISSION_CODE_PATTERN = re.compile(r"^[A-Za-z0-9]{8}$")
MODEL_NAMES = (
    "overview_fire",
    "overview_damage",
    "overview_hazards",
    "low_alt_hazards",
    "facility_building",
    "facility_condition",
)
EXPECTED_CLASSES = {
    "overview_fire": ["fire1", "fire2", "nonfire"],
    "overview_damage": ["damage", "normal"],
    "overview_hazards": [
        "cluster",
        "dumb",
        "missile",
        "crater_small",
        "crater_medium",
        "crater_big",
    ],
    "low_alt_hazards": [
        "cluster",
        "dumb",
        "missile",
        "crater_small",
        "crater_medium",
        "crater_big",
    ],
    "facility_building": ["building"],
    "facility_condition": ["damage", "normal"],
}


def _low_alt_hazards_mode(config: dict[str, Any]) -> str:
    event = config.get("event_pipeline", {})
    if "low_alt_hazards_mode" in event:
        return str(event.get("low_alt_hazards_mode", "real")).strip().lower()
    return "real" if bool(event.get("low_alt_hazards_enabled", True)) else "disabled"


def _enabled_model_names(config: dict[str, Any]) -> tuple[str, ...]:
    low_alt_model_enabled = _low_alt_hazards_mode(config) == "real"
    return tuple(
        name for name in MODEL_NAMES if low_alt_model_enabled or name != "low_alt_hazards"
    )


@dataclass
class PreflightReport:
    checks: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": list(self.checks),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def _resolve(root: Path, raw_path: str | Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else root / path


def _ordered_class_names(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, dict):
        indexed = {int(key): str(name) for key, name in value.items()}
        if sorted(indexed) != list(range(len(indexed))):
            raise ValueError(f"class IDs must be contiguous from zero: {sorted(indexed)}")
        return [indexed[index] for index in range(len(indexed))]
    raise ValueError("class mapping must be a list or ID-to-name mapping")


def _check_configuration(
    config: dict[str, Any],
    report: PreflightReport,
    *,
    root: Path,
    operational: bool,
    check_models: bool,
) -> None:
    mission_code = str(config.get("mission", {}).get("mission_code", ""))
    if not MISSION_CODE_PATTERN.fullmatch(mission_code):
        report.errors.append("mission_code must contain exactly eight ASCII letters or digits")
    elif operational and mission_code == "TEST1234":
        report.errors.append("replace the placeholder mission_code TEST1234 with the assigned code")
    else:
        report.checks.append("mission_code")

    server_cfg = config.get("server", {})
    server_url = resolve_dashboard_json_url(
        str(server_cfg.get("dashboard_json_url", "")),
        mission_code,
    )
    parsed = urlparse(server_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        report.errors.append("server.dashboard_json_url must be a complete http(s) URL")
    else:
        report.checks.append("server_url")
    if operational and MISSION_CODE_PATTERN.fullmatch(mission_code):
        if parsed.path.rstrip("/") != f"/{mission_code}":
            report.errors.append(
                "server.dashboard_json_url must resolve to /<MISSION_CODE> for the active mission"
            )
        else:
            report.checks.append("mission_post_endpoint")
    if not str(server_cfg.get("multipart_field", "")).strip():
        report.errors.append("server.multipart_field must not be empty")
    if float(server_cfg.get("timeout_sec", 0)) <= 0:
        report.errors.append("server.timeout_sec must be greater than zero")
    if int(server_cfg.get("retry_count", 0)) < 1:
        report.errors.append("server.retry_count must be at least one")
    if float(server_cfg.get("async_flush_timeout_sec", 0)) <= 0:
        report.errors.append("server.async_flush_timeout_sec must be greater than zero")

    gemini_cfg = config.get("gemini", {})
    if gemini_cfg.get("enabled", False):
        if float(gemini_cfg.get("timeout_sec", 0)) <= 0:
            report.errors.append("gemini.timeout_sec must be greater than zero")
        if float(gemini_cfg.get("async_flush_timeout_sec", 0)) <= 0:
            report.errors.append("gemini.async_flush_timeout_sec must be greater than zero")

    execution_cfg = config.get("execution", {})
    deadline_policy = str(execution_cfg.get("deadline_policy", "monitor_only")).strip().lower()
    mission_duration = float(execution_cfg.get("mission_duration_sec", 0))
    finalize_reserve = float(execution_cfg.get("finalize_reserve_sec", 0))
    flush_timeout = float(server_cfg.get("async_flush_timeout_sec", 0))
    if operational and mission_duration != 180:
        report.errors.append("execution.mission_duration_sec must be 180 for this competition")
    if deadline_policy not in {"monitor_only", "start_json"}:
        report.errors.append("execution.deadline_policy must be monitor_only or start_json")
    elif deadline_policy == "start_json" and (
        finalize_reserve <= 0 or finalize_reserve >= mission_duration
    ):
        report.errors.append(
            "execution.finalize_reserve_sec must be between zero and mission_duration_sec "
            "when deadline_policy is start_json"
        )
    elif deadline_policy == "start_json" and flush_timeout > finalize_reserve:
        report.errors.append(
            "server.async_flush_timeout_sec must not exceed finalize_reserve_sec "
            "when deadline_policy is start_json"
        )
    else:
        report.checks.append("mission_deadline_policy")

    configured_wire = config.get("wire_format", {}).get("values", {})
    for category, contract in WIRE_VALUE_CONTRACT.items():
        mappings = configured_wire.get(category, {})
        unexpected = set(mappings) - set(contract)
        if unexpected:
            report.errors.append(
                f"wire_format.values.{category} has unsupported keys: {sorted(unexpected)}"
            )
        for canonical, expected_wire in contract.items():
            configured = str(mappings.get(canonical, expected_wire))
            if configured != expected_wire:
                report.errors.append(
                    f"wire value {category}.{canonical} must be exactly {expected_wire!r}, "
                    f"not {configured!r}"
                )
    if not any(error.startswith("wire") for error in report.errors):
        report.checks.append("canonical_wire_values")

    class_map = config.get("class_map", {})
    for task, expected in EXPECTED_CLASSES.items():
        try:
            actual = _ordered_class_names(class_map.get(task, {}).get("classes", {}))
        except Exception as exc:
            report.errors.append(f"invalid {task} class map: {exc}")
            continue
        if actual != expected:
            report.errors.append(
                f"{task} class order mismatch: expected={expected}, actual={actual}"
            )
    if not any("class" in error for error in report.errors):
        report.checks.append("model_class_order")

    models = config.get("model_paths", {}).get("models", {})
    threshold_errors_before = len(report.errors)
    for name, expected in EXPECTED_CLASSES.items():
        raw_thresholds = models.get(name, {}).get("class_thresholds", {})
        try:
            thresholds = normalize_class_thresholds(raw_thresholds)
        except ValueError as exc:
            report.errors.append(f"invalid class_thresholds for {name}: {exc}")
            continue
        unexpected = set(thresholds) - set(expected)
        if unexpected:
            report.errors.append(
                f"class_thresholds for {name} has unsupported labels: {sorted(unexpected)}"
            )
        if name in {"overview_fire", "overview_damage"}:
            missing = set(expected) - set(thresholds)
            if missing:
                report.errors.append(
                    f"class_thresholds for {name} is missing labels: {sorted(missing)}"
                )
    if len(report.errors) == threshold_errors_before:
        report.checks.append("model_class_thresholds")

    for name in ("facility_building", "overview_hazards", "low_alt_hazards"):
        model_cfg = models.get(name, {})
        try:
            thresholds = normalize_class_thresholds(model_cfg.get("class_thresholds"))
            final_floor = inference_confidence_floor(
                float(
                    model_cfg.get(
                        "conf",
                        {
                            "facility_building": 0.25,
                            "overview_hazards": 0.10,
                            "low_alt_hazards": 0.20,
                        }[name],
                    )
                ),
                thresholds,
            )
            diagnostic_floor = float(model_cfg.get("diagnostic_conf", final_floor))
            if not 0.0 <= diagnostic_floor <= final_floor:
                raise ValueError(
                    f"must be between zero and the final inference floor {final_floor}"
                )
        except (TypeError, ValueError) as exc:
            report.errors.append(f"invalid diagnostic_conf for {name}: {exc}")
    if not any("diagnostic_conf" in error for error in report.errors):
        report.checks.append("prediction_diagnostic_thresholds")

    overview_model = models.get("overview_fire", {})
    overview_input_mode = str(overview_model.get("input_mode", "square_pad")).strip().lower()
    overview_pad_value = int(overview_model.get("pad_value", 114))
    if overview_input_mode != "square_pad":
        report.errors.append("overview_fire.input_mode must be square_pad")
    if not 0 <= overview_pad_value <= 255:
        report.errors.append("overview_fire.pad_value must be between zero and 255")
    damage_model = models.get("overview_damage", {})
    if str(damage_model.get("input_mode", "square_pad")).strip().lower() != "square_pad":
        report.errors.append("overview_damage.input_mode must be square_pad")
    if not 0 <= int(damage_model.get("pad_value", 114)) <= 255:
        report.errors.append("overview_damage.pad_value must be between zero and 255")
    overview_fire_cfg = config.get("event_pipeline", {}).get("overview_fire", {})
    overview_geometry_cfg = config.get("event_pipeline", {}).get("overview", {})
    if bool(overview_geometry_cfg.get("preload_reference", False)):
        raw_reference = str(overview_geometry_cfg.get("reference_image", "")).strip()
        if not raw_reference:
            report.errors.append(
                "event_pipeline.overview.reference_image is required when preload_reference is true"
            )
        elif not _resolve(root, raw_reference).is_file():
            report.errors.append(
                f"overview reference image not found: {_resolve(root, raw_reference)}"
            )
        else:
            report.checks.append("overview_reference_image")
    if overview_geometry_cfg.get("use_marker_corners") is not True:
        report.errors.append(
            "event_pipeline.overview.use_marker_corners must be true because ArUco markers are inside the map boundary"
        )
    expected_marker_count = len(overview_geometry_cfg.get("expected_aruco_ids", [1, 2, 3, 4]))
    full_marker_count = int(overview_geometry_cfg.get("min_expected_markers", 4))
    recovery_marker_count = int(
        overview_geometry_cfg.get("sift_recovery_min_expected_markers", 2)
    )
    if recovery_marker_count != 2:
        report.errors.append(
            "event_pipeline.overview.sift_recovery_min_expected_markers must be exactly 2"
        )
    if bool(overview_geometry_cfg.get("sift_recovery_enabled", True)) and not (
        1 <= recovery_marker_count < full_marker_count <= expected_marker_count
    ):
        report.errors.append(
            "overview SIFT recovery marker counts must satisfy "
            "1 <= recovery_min < min_expected <= expected marker count"
        )
    if int(overview_fire_cfg.get("batch_size", 6)) != 6:
        report.errors.append("event_pipeline.overview_fire.batch_size must be exactly 6")
    overview_damage_cfg = config.get("event_pipeline", {}).get("overview_damage", {})
    if int(overview_damage_cfg.get("batch_size", 6)) != 6:
        report.errors.append("event_pipeline.overview_damage.batch_size must be exactly 6")
    if str(overview_damage_cfg.get("uncertain_policy", "no_update")) != "no_update":
        report.errors.append("event_pipeline.overview_damage.uncertain_policy must be no_update")
    if str(overview_fire_cfg.get("initial_uncertain_policy", "reject_overview")) != "reject_overview":
        report.errors.append(
            "event_pipeline.overview_fire.initial_uncertain_policy must be reject_overview"
        )
    if str(overview_fire_cfg.get("later_uncertain_policy", "no_update")) != "no_update":
        report.errors.append(
            "event_pipeline.overview_fire.later_uncertain_policy must be no_update"
        )
    raw_roi_size = overview_fire_cfg.get("roi_size_cm", [80, 80])
    try:
        if not isinstance(raw_roi_size, (list, tuple)) or len(raw_roi_size) != 2:
            raise ValueError("roi_size_cm must contain exactly two values")
        FacilityRoiCropper(
            config.get("field_map", {}),
            scale_px_per_cm=float(
                config.get("event_pipeline", {}).get("map_scale_px_per_cm", 10)
            ),
            roi_size_cm=(float(raw_roi_size[0]), float(raw_roi_size[1])),
            roi_overrides=overview_fire_cfg.get("roi_overrides", {}),
            input_mode=overview_input_mode,
            pad_value=overview_pad_value,
        )
    except Exception as exc:
        report.errors.append(f"invalid overview fire ROI configuration: {exc}")
    if not any(
        "overview_fire" in error
        or "overview fire" in error
        or "use_marker_corners" in error
        for error in report.errors
    ):
        report.checks.append("overview_fire_classification_policy")

    condition_confidence = float(models.get("facility_condition", {}).get("min_confidence", 0.70))
    if not 0.0 <= condition_confidence <= 1.0:
        report.errors.append("facility_condition.min_confidence must be between zero and one")
    condition_input_mode = str(
        models.get("facility_condition", {}).get("input_mode", "square_pad")
    ).strip().lower()
    condition_pad_value = int(models.get("facility_condition", {}).get("pad_value", 114))
    if condition_input_mode not in {"square_pad", "raw"}:
        report.errors.append("facility_condition.input_mode must be square_pad or raw")
    if not 0 <= condition_pad_value <= 255:
        report.errors.append("facility_condition.pad_value must be between zero and 255")
    closeup_cfg = config.get("event_pipeline", {}).get("facility_closeup", {})
    selection_policy = str(closeup_cfg.get("selection_policy", "center_nearest")).strip().lower()
    margin_ratio = float(closeup_cfg.get("bbox_margin_ratio", 0.0))
    fallback_mode = str(closeup_cfg.get("fallback_mode", "center_crop")).strip().lower()
    center_ratio = float(closeup_cfg.get("fallback_center_crop_ratio", 0.60))
    uncertain_policy = str(closeup_cfg.get("uncertain_policy", "no_update")).strip().lower()
    if selection_policy != "center_nearest":
        report.errors.append("facility_closeup.selection_policy must be center_nearest")
    if margin_ratio < 0:
        report.errors.append("facility_closeup.bbox_margin_ratio must be non-negative")
    if fallback_mode not in {"center_crop", "full_frame"}:
        report.errors.append("facility_closeup.fallback_mode must be center_crop or full_frame")
    if not 0.0 < center_ratio <= 1.0:
        report.errors.append("facility_closeup.fallback_center_crop_ratio must be in (0, 1]")
    if uncertain_policy != "no_update":
        report.errors.append("facility_closeup.uncertain_policy must be no_update")
    if not any("facility_closeup" in error or "facility_condition" in error for error in report.errors):
        report.checks.append("facility_two_stage_policy")

    low_alt_mode = _low_alt_hazards_mode(config)
    if low_alt_mode not in {"real", "dummy", "disabled"}:
        report.errors.append(
            "event_pipeline.low_alt_hazards_mode must be real, dummy, or disabled"
        )
    if low_alt_mode == "dummy":
        dummy_cfg = config.get("event_pipeline", {}).get("dummy_low_alt_hazards", {})
        if str(dummy_cfg.get("uxo_type", "missile")) not in {"cluster", "dumb", "missile"}:
            report.errors.append("dummy_low_alt_hazards.uxo_type is invalid")
        if str(dummy_cfg.get("crater_class", "crater_medium")) not in {
            "crater_small",
            "crater_medium",
            "crater_big",
        }:
            report.errors.append("dummy_low_alt_hazards.crater_class is invalid")
        try:
            confidence = float(dummy_cfg.get("confidence", 0.99))
        except (TypeError, ValueError):
            confidence = -1.0
        if not 0.0 <= confidence <= 1.0:
            report.errors.append("dummy_low_alt_hazards.confidence must be between zero and one")

    if check_models:
        enabled_models = set(_enabled_model_names(config))
        for name in MODEL_NAMES:
            model_cfg = models.get(name, {})
            raw_path = model_cfg.get("path")
            if not raw_path:
                report.errors.append(f"model path is missing for {name}")
                continue
            path = _resolve(root, raw_path)
            if name in enabled_models and (not path.is_file() or path.stat().st_size <= 0):
                report.errors.append(f"model file is missing or empty for {name}: {path}")
            try:
                precision_predict_kwargs(model_cfg.get("precision", "fp32"))
            except ValueError as exc:
                report.errors.append(f"invalid inference precision for {name}: {exc}")
        if not any(error.startswith("model ") for error in report.errors):
            report.checks.append("model_files")

        event_cfg = config.get("event_pipeline", {})
        strategy_configs = {
            "overview_hazards": event_cfg.get("sahi_overview_hazards", {}),
            "low_alt_hazards": event_cfg.get("sahi_low_alt_hazards", {}),
        }
        for name, strategy in strategy_configs.items():
            for key in ("imgsz", "conf", "device", "precision"):
                if key in strategy and key in models.get(name, {}) and strategy[key] != models[name][key]:
                    report.warnings.append(
                        f"event_pipeline strategy {name}.{key}={strategy[key]!r} is ignored; "
                        f"model_paths value {models[name][key]!r} is authoritative"
                    )

    preprocessing = config.get("event_pipeline", {}).get("preprocessing", {})
    if preprocessing.get("undistort_enabled", False):
        raw_profile = preprocessing.get("camera_profile")
        if not raw_profile:
            report.errors.append("undistort is enabled but camera_profile is not configured")
        else:
            profile_path = _resolve(root, raw_profile)
            try:
                profile = load_camera_profile(profile_path)
                matrix_ok = len(profile.camera_matrix) == 3 and all(
                    len(row) == 3 for row in profile.camera_matrix
                )
                if profile.image_width <= 0 or profile.image_height <= 0 or not matrix_ok:
                    raise ValueError("invalid image size or 3x3 camera matrix")
                if not profile.distortion_coeffs:
                    raise ValueError("distortion_coeffs is empty")
                report.checks.append("camera_profile")
            except Exception as exc:
                report.errors.append(f"camera profile is missing or invalid: {profile_path}: {exc}")
    else:
        report.checks.append("raw_image_preprocessing")

    try:
        mapper = ZoneMapper(config["field_map"])
        builder = MissionJsonBuilder(mapper, class_map, config.get("wire_format", {}))
        validator = SchemaValidator(
            _resolve(root, config.get("schema_dir", "configs/schemas"))
        )
        validation_code = mission_code if MISSION_CODE_PATTERN.fullmatch(mission_code) else "ABCDEFGH"
        payloads = builder.build_all(
            MissionResult(
                mission_code=validation_code,
                runway_available_length_m=3000,
            )
        )
        for filename, payload in payloads.items():
            validator.validate_payload(filename, payload)
        report.checks.append("eight_json_contracts")

        sample_dir = _resolve(root, config.get("sample_json_dir", "configs/samples"))
        for filename in JSON_FILENAMES:
            sample_path = sample_dir / filename
            if not sample_path.is_file():
                raise FileNotFoundError(f"sample JSON is missing: {sample_path}")
            validator.validate_file(sample_path)
        report.checks.append("eight_sample_json_files")
    except Exception as exc:
        report.errors.append(f"JSON/schema contract self-test failed: {exc}")


_ENVIRONMENT_SMOKE = r"""
import json
import sys

require_cuda = sys.argv[1] == "1"
require_gemini = sys.argv[2] == "1"

import cv2
import numpy as np
import torch
import torchvision
from sahi import AutoDetectionModel
from ultralytics import YOLO

if require_gemini:
    from google import genai

if not hasattr(cv2, "aruco"):
    raise RuntimeError("cv2.aruco is unavailable; install opencv-contrib-python")

inverse = np.linalg.inv(np.eye(3, dtype=np.float64))
if not np.allclose(inverse, np.eye(3)):
    raise RuntimeError("NumPy linear algebra returned an invalid result")

source = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
homography, _ = cv2.findHomography(source, source)
if homography is None:
    raise RuntimeError("OpenCV homography smoke test failed")

if require_cuda:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested by mission.yaml but torch.cuda.is_available() is false")
    tensor = torch.ones(1, device="cuda")
    if float(tensor.cpu()[0]) != 1.0:
        raise RuntimeError("CUDA tensor smoke test failed")
    torch.cuda.synchronize()

print(json.dumps({
    "numpy": np.__version__,
    "opencv": cv2.__version__,
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "cuda": bool(torch.cuda.is_available()),
    "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}))
"""


def run_environment_smoke(
    *,
    require_cuda: bool,
    require_gemini: bool,
    timeout_sec: float = 60.0,
) -> tuple[bool, str]:
    """Run native-library checks in a child process so a DLL crash is reportable."""
    env = os.environ.copy()
    env.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "bda_pipeline_ultralytics"))
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                _ENVIRONMENT_SMOKE,
                "1" if require_cuda else "0",
                "1" if require_gemini else "0",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"Python/native environment smoke test timed out after {timeout_sec:.0f}s"
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "no child-process output").strip()
        return False, f"Python/native environment smoke test failed (exit={completed.returncode}): {detail[-1500:]}"
    return True, completed.stdout.strip()


def _cuda_required(config: dict[str, Any]) -> bool:
    models = config.get("model_paths", {}).get("models", {})
    devices = [
        str(models.get(name, {}).get("device", "cpu"))
        for name in _enabled_model_names(config)
    ]
    return any(device.lower().startswith("cuda") for device in devices)


def _check_server_tcp(config: dict[str, Any], timeout_sec: float) -> str | None:
    mission_code = str(config.get("mission", {}).get("mission_code", ""))
    parsed = urlparse(
        resolve_dashboard_json_url(
            str(config.get("server", {}).get("dashboard_json_url", "")),
            mission_code,
        )
    )
    if not parsed.hostname:
        return "server TCP check skipped because the URL is invalid"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((parsed.hostname, port), timeout=timeout_sec):
            return None
    except OSError as exc:
        return f"dashboard TCP connection failed for {parsed.hostname}:{port}: {exc}"


def run_preflight(
    config: dict[str, Any],
    *,
    root: Path | None = None,
    operational: bool = True,
    check_models: bool = True,
    check_environment: bool = True,
    require_gemini: bool = False,
    check_server_tcp: bool = False,
    server_timeout_sec: float = 2.0,
) -> PreflightReport:
    workspace = (root or Path.cwd()).resolve()
    report = PreflightReport()
    _check_configuration(
        config,
        report,
        root=workspace,
        operational=operational,
        check_models=check_models,
    )
    if check_environment:
        ok, detail = run_environment_smoke(
            require_cuda=_cuda_required(config),
            require_gemini=require_gemini,
        )
        if ok:
            report.checks.append("python_native_cuda_environment")
            if detail:
                report.warnings.append(f"environment: {detail}")
        else:
            report.errors.append(detail)
    if require_gemini:
        if os.environ.get("GEMINI_API_KEY"):
            report.checks.append("gemini_api_key")
        else:
            report.errors.append("GEMINI_API_KEY is required when Gemini reporting is enabled")
    if check_server_tcp:
        issue = _check_server_tcp(config, server_timeout_sec)
        if issue:
            report.errors.append(issue)
        else:
            report.checks.append("dashboard_tcp_reachable")
    else:
        report.warnings.append(
            "dashboard URL syntax was checked, but live TCP/POST acceptance was not tested"
        )
    return report


def assert_operational_ready(
    config: dict[str, Any],
    *,
    require_gemini: bool,
    root: Path | None = None,
) -> PreflightReport:
    report = run_preflight(
        config,
        root=root,
        operational=True,
        check_models=True,
        check_environment=True,
        require_gemini=require_gemini,
    )
    if not report.ok:
        details = "\n".join(f"- {error}" for error in report.errors)
        raise RuntimeError(f"competition preflight failed before start.json:\n{details}")
    return report
