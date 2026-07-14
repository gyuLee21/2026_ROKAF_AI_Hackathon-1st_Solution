"""Build and write the eight competition JSON files."""

from __future__ import annotations

from pathlib import Path

from bda_pipeline.analysis.crater_analyzer import CraterAnalyzer
from bda_pipeline.analysis.facility_analyzer import FacilityAnalyzer
from bda_pipeline.analysis.uxo_analyzer import UXOAnalyzer
from bda_pipeline.core.models import MissionResult
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.reporting.report_builder import ReportBuilder, summarize_for_report
from bda_pipeline.vision.zone_mapper import ZoneMapper


JSON_FILENAMES = [
    "start.json",
    "crater_detect.json",
    "crater_count.json",
    "runway_status.json",
    "facility_status.json",
    "uxo_detect.json",
    "uxo_count.json",
    "report.json",
]

WIRE_VALUE_CONTRACT = {
    "crater_size": {"big": "big", "medium": "medium", "small": "small"},
    "facility_status": {"normal": "normal", "destroy": "destroy", "fire": "fire"},
    # Keep the model label correctly spelled internally. The official dashboard
    # template requires the misspelled outbound value "misile".
    "uxo_type": {"cluster": "cluster", "dumb": "dumb", "missile": "misile"},
}
CANONICAL_WIRE_VALUES = {
    category: set(contract) for category, contract in WIRE_VALUE_CONTRACT.items()
}


class MissionJsonBuilder:
    def __init__(self, zone_mapper: ZoneMapper, class_map: dict, wire_format: dict | None = None):
        self.zone_mapper = zone_mapper
        self.class_map = class_map
        self.wire_format = wire_format or {}
        self.crater_analyzer = CraterAnalyzer()
        self.facility_analyzer = FacilityAnalyzer(zone_mapper, class_map)
        self.uxo_analyzer = UXOAnalyzer()

    def _wire_value(self, category: str, canonical: str) -> str:
        """Map an internal canonical value to the exact official wire spelling."""
        contract = WIRE_VALUE_CONTRACT[category]
        if canonical not in contract:
            raise ValueError(
                f"unsupported {category} value {canonical!r}; expected one of {sorted(contract)}"
            )
        expected_wire = contract[canonical]
        mappings = self.wire_format.get("values", {}).get(category, {})
        wire_value = str(mappings.get(canonical, expected_wire))
        if wire_value != expected_wire:
            raise ValueError(
                f"invalid wire value {wire_value!r} configured for {category}.{canonical}; "
                f"outbound JSON must use {expected_wire!r}"
            )
        return wire_value

    def build_start(self, result: MissionResult) -> dict:
        return {"mission_code": result.mission_code}

    def build_crater_detect(self, result: MissionResult) -> dict:
        craters = self.crater_analyzer.dedupe(result.craters)
        return {
            "mission_code": result.mission_code,
            "crater_detect": [
                {
                    "zone": det.zone,
                    "size": self._wire_value("crater_size", det.size or ""),
                }
                for det in craters
                if det.zone and det.zone.startswith(("RW-", "TW-"))
            ],
        }

    def build_crater_count(self, result: MissionResult) -> dict:
        return {
            "mission_code": result.mission_code,
            "crater_count": self.crater_analyzer.runway_count(result.craters),
        }

    def build_runway_status(self, result: MissionResult) -> dict:
        return {
            "mission_code": result.mission_code,
            "runway_status": int(result.runway_available_length_m or 0),
        }

    def build_facility_status(self, result: MissionResult) -> dict:
        statuses = self.facility_analyzer.summarize(result.facilities)
        return {
            "mission_code": result.mission_code,
            "facility_status": [
                {
                    "zone": item["zone"],
                    "status": self._wire_value("facility_status", item["status"]),
                }
                for item in statuses
            ],
        }

    def build_uxo_detect(self, result: MissionResult) -> dict:
        uxos = self.uxo_analyzer.dedupe(result.uxos)
        return {
            "mission_code": result.mission_code,
            "uxo_detect": [
                {
                    "zone": det.zone,
                    "type": self._wire_value("uxo_type", det.label),
                }
                for det in uxos
                if det.zone and det.zone.startswith(("RW-", "TW-"))
            ],
        }

    def build_uxo_count(self, result: MissionResult) -> dict:
        return {
            "mission_code": result.mission_code,
            "uxo_count": self.uxo_analyzer.runway_count(result.uxos),
        }

    def build_report(self, result: MissionResult) -> dict:
        report = result.report_text or ""
        if not report:
            facility_status = self.build_facility_status(result)["facility_status"]
            uxo_items = self.build_uxo_detect(result)["uxo_detect"]
            summary = summarize_for_report(result, facility_status, uxo_items)
            report = ReportBuilder().build_template(summary)
        return {"mission_code": result.mission_code, "report": report}

    def build_all(self, result: MissionResult) -> dict[str, dict]:
        return {
            "start.json": self.build_start(result),
            "crater_detect.json": self.build_crater_detect(result),
            "crater_count.json": self.build_crater_count(result),
            "runway_status.json": self.build_runway_status(result),
            "facility_status.json": self.build_facility_status(result),
            "uxo_detect.json": self.build_uxo_detect(result),
            "uxo_count.json": self.build_uxo_count(result),
            "report.json": self.build_report(result),
        }

    def write_all(self, result: MissionResult, out_dir: Path) -> list[Path]:
        payloads = self.build_all(result)
        return [atomic_write_json(out_dir / name, payloads[name]) for name in JSON_FILENAMES]
