"""Generate a validated report through Gemini with a deterministic fallback."""

from __future__ import annotations

import logging
from typing import Any

from bda_pipeline.core.models import MissionResult
from bda_pipeline.reporting.gemini_report_client import GeminiReportClient
from bda_pipeline.reporting.json_builder import MissionJsonBuilder
from bda_pipeline.reporting.report_builder import (
    REPORT_MAX_LENGTH,
    REPORT_MIN_LENGTH,
    ReportBuilder,
    validate_report_against_summary,
)


class MissionReportGenerator:
    def __init__(
        self,
        config: dict[str, Any],
        *,
        skip_gemini: bool = False,
        logger: logging.Logger | None = None,
        client: Any | None = None,
        report_builder: ReportBuilder | None = None,
    ):
        self.config = config
        self.skip_gemini = skip_gemini
        self.logger = logger or logging.getLogger("bda_pipeline")
        self.report_builder = report_builder or ReportBuilder()
        self.client = client

    def generate(self, result: MissionResult, json_builder: MissionJsonBuilder) -> str:
        facility_status = json_builder.build_facility_status(result)["facility_status"]
        uxo_items = json_builder.build_uxo_detect(result)["uxo_detect"]
        summary = self.report_builder.summarize(result, facility_status, uxo_items)
        fallback = self.report_builder.build_template(summary)
        gemini_cfg = self.config.get("gemini", {})
        if self.skip_gemini or not gemini_cfg.get("enabled", False):
            return fallback

        client = self.client or GeminiReportClient(
            model=gemini_cfg.get("model", "gemini-2.5-flash"),
            timeout_sec=int(gemini_cfg.get("timeout_sec", 20)),
            system_prompt=gemini_cfg.get("system_prompt"),
            logger=self.logger,
        )
        schema = {
            "type": "object",
            "required": ["mission_code", "report"],
            "additionalProperties": False,
            "properties": {
                "mission_code": {"type": "string"},
                "report": {
                    "type": "string",
                    "minLength": REPORT_MIN_LENGTH,
                    "maxLength": REPORT_MAX_LENGTH,
                },
            },
        }
        last_error: Exception | None = None
        for attempt in range(1, 3):
            try:
                payload = client.generate_report(summary, schema)
                if payload.get("mission_code") != result.mission_code:
                    raise ValueError("Gemini response mission_code does not match the mission")
                report = payload.get("report")
                if not isinstance(report, str):
                    raise ValueError("Gemini response does not contain report string")
                validate_report_against_summary(report, summary)
                self.logger.info("Gemini report generated attempt=%s chars=%s", attempt, len(report))
                return report
            except Exception as exc:
                last_error = exc
                self.logger.warning("Gemini report attempt %s failed: %s", attempt, exc)
        self.logger.warning("Gemini report failed after retry; using validated template: %s", last_error)
        return fallback
