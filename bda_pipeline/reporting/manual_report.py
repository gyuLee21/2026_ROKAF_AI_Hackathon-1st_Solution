"""Build the eight dashboard payloads from operator-entered mission facts."""

from __future__ import annotations

import re
from typing import Any

from bda_pipeline.core.models import Detection, MissionResult
from bda_pipeline.reporting.json_builder import JSON_FILENAMES
from bda_pipeline.reporting.report_builder import (
    ReportBuilder,
    summarize_for_report,
    validate_report_text,
)


MISSION_CODE_PATTERN = re.compile(r"^[A-Z0-9]{8}$")
RUNWAY_ZONES = tuple(f"RW-{index:02d}" for index in range(1, 11))
TAXIWAY_ZONES = tuple(
    f"TW-{side}{index}"
    for side in ("A", "B")
    for index in range(1, 6)
)
DETECTION_ZONES = set(RUNWAY_ZONES + TAXIWAY_ZONES)
FACILITY_ZONES = tuple(f"FA-{index:02d}" for index in range(1, 7))
CRATER_SIZES = {"big", "medium", "small"}
FACILITY_STATUSES = {"normal", "destroy", "fire"}
UXO_CANONICAL_TYPES = {"cluster", "dumb", "missile"}
UXO_WIRE_TYPES = {"cluster": "cluster", "dumb": "dumb", "missile": "missile"}


def normalize_mission_code(value: object) -> str:
    code = str(value or "").strip().upper()
    if MISSION_CODE_PATTERN.fullmatch(code) is None:
        raise ValueError("mission_code must contain exactly eight uppercase letters or digits")
    return code


def normalize_uxo_type(value: object) -> str:
    normalized = str(value or "").strip().lower()
    if normalized == "misile":
        normalized = "missile"
    if normalized not in UXO_CANONICAL_TYPES:
        raise ValueError("UXO type must be cluster, dumb, missile, or misile")
    return normalized


def runway_available_length_m(crater_zones: set[str]) -> int:
    longest = 0
    current = 0
    for zone in RUNWAY_ZONES:
        if zone in crater_zones:
            current = 0
        else:
            current += 1
            longest = max(longest, current)
    return longest * 300


def _detection(task: str, label: str, zone: str, *, size: str | None = None) -> Detection:
    return Detection(
        task=task,  # type: ignore[arg-type]
        label=label,
        confidence=1.0,
        bbox_xyxy=(0.0, 0.0, 1.0, 1.0),
        center_px=(0.5, 0.5),
        center_world=None,
        zone=zone,
        size=size,
        status=None,
        image_name="manual_input",
    )


def _validate_unique_zones(items: list[dict[str, Any]], label: str) -> None:
    zones = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{label}[{index}] must be an object")
        zones.append(str(item.get("zone", "")).strip().upper())
    duplicates = sorted({zone for zone in zones if zones.count(zone) > 1})
    if duplicates:
        raise ValueError(f"{label} contains duplicate zones: {', '.join(duplicates)}")


def build_manual_payloads(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Validate manual facts and return payloads in competition send order."""
    mission_code = normalize_mission_code(data.get("mission_code"))

    raw_craters = data.get("craters", [])
    if not isinstance(raw_craters, list):
        raise ValueError("craters must be an array")
    if len(raw_craters) > 5:
        raise ValueError("craters may contain at most five items")
    _validate_unique_zones(raw_craters, "craters")
    craters: list[dict[str, str]] = []
    crater_detections: list[Detection] = []
    for index, item in enumerate(raw_craters, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"craters[{index}] must be an object")
        zone = str(item.get("zone", "")).strip().upper()
        size = str(item.get("size", "")).strip().lower()
        if zone not in DETECTION_ZONES:
            raise ValueError(f"invalid crater zone: {zone}")
        if size not in CRATER_SIZES:
            raise ValueError(f"invalid crater size: {size}")
        craters.append({"zone": zone, "size": size})
        crater_detections.append(_detection("crater", "crater", zone, size=size))

    raw_facilities = data.get("facilities", {})
    if not isinstance(raw_facilities, dict):
        raise ValueError("facilities must be an object keyed by FA-01 through FA-06")
    normalized_facilities = {
        str(zone).strip().upper(): str(status).strip().lower()
        for zone, status in raw_facilities.items()
    }
    missing = sorted(set(FACILITY_ZONES) - set(normalized_facilities))
    extra = sorted(set(normalized_facilities) - set(FACILITY_ZONES))
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"unsupported={extra}")
        raise ValueError("facilities must contain exactly FA-01 through FA-06: " + ", ".join(details))
    facilities = []
    for zone in FACILITY_ZONES:
        status = normalized_facilities[zone]
        if status not in FACILITY_STATUSES:
            raise ValueError(f"invalid facility status for {zone}: {status}")
        facilities.append({"zone": zone, "status": status})

    raw_uxos = data.get("uxos", [])
    if not isinstance(raw_uxos, list):
        raise ValueError("uxos must be an array")
    if len(raw_uxos) > 6:
        raise ValueError("uxos may contain at most six items")
    _validate_unique_zones(raw_uxos, "uxos")
    uxos: list[dict[str, str]] = []
    for index, item in enumerate(raw_uxos, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"uxos[{index}] must be an object")
        zone = str(item.get("zone", "")).strip().upper()
        canonical_type = normalize_uxo_type(item.get("type"))
        if zone not in DETECTION_ZONES:
            raise ValueError(f"invalid UXO zone: {zone}")
        uxos.append({"zone": zone, "type": UXO_WIRE_TYPES[canonical_type]})

    runway_crater_zones = {item["zone"] for item in craters if item["zone"].startswith("RW-")}
    runway_uxo_count = sum(1 for item in uxos if item["zone"].startswith("RW-"))
    available_length = runway_available_length_m(runway_crater_zones)

    report_text = str(data.get("report", "") or "").strip()
    if not report_text:
        result = MissionResult(
            mission_code=mission_code,
            craters=crater_detections,
            runway_available_length_m=available_length,
        )
        summary = summarize_for_report(result, facilities, uxos)
        report_text = ReportBuilder().build_template(summary)
    validate_report_text(report_text)

    payloads = {
        "start.json": {"mission_code": mission_code},
        "crater_detect.json": {"mission_code": mission_code, "crater_detect": craters},
        "crater_count.json": {
            "mission_code": mission_code,
            "crater_count": len(runway_crater_zones),
        },
        "runway_status.json": {
            "mission_code": mission_code,
            "runway_status": available_length,
        },
        "facility_status.json": {
            "mission_code": mission_code,
            "facility_status": facilities,
        },
        "uxo_detect.json": {"mission_code": mission_code, "uxo_detect": uxos},
        "uxo_count.json": {"mission_code": mission_code, "uxo_count": runway_uxo_count},
        "report.json": {"mission_code": mission_code, "report": report_text},
    }
    return {name: payloads[name] for name in JSON_FILENAMES}
