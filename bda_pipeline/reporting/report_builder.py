"""Build and validate the competition BDA report text."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime
from zoneinfo import ZoneInfo

from bda_pipeline.core.models import MissionResult


REPORT_MIN_LENGTH = 50
REPORT_MAX_LENGTH = 100
REPORT_TIME_PATTERN = re.compile(r"\d{4}년 \d{2}월 \d{2}일 \d{2}시\d{2}분")


def runway_status_for_length(available_length_m: float) -> tuple[str, str]:
    if available_length_m >= 2100:
        return "정상", "사용 가능"
    if available_length_m >= 1500:
        return "제한 운용", "제한적 사용 가능"
    if available_length_m >= 900:
        return "비상 운용", "사용 가능 여부 검토"
    return "운용 불가", "사용 불가능"


def validate_report_text(report: str) -> None:
    length = len(report)
    if not REPORT_MIN_LENGTH <= length <= REPORT_MAX_LENGTH:
        raise ValueError(
            f"report must be {REPORT_MIN_LENGTH}-{REPORT_MAX_LENGTH} characters including spaces; got {length}"
        )
    if REPORT_TIME_PATTERN.search(report) is None:
        raise ValueError("report must include year/month/day/hour/minute")


def summarize_for_report(
    result: MissionResult,
    facility_status: list[dict] | None = None,
    uxo_items: list[dict] | None = None,
    *,
    report_time: str | None = None,
) -> dict:
    available_length = int(result.runway_available_length_m or 0)
    condition, operation = runway_status_for_length(available_length)
    runway_craters = [det for det in result.craters if (det.zone or "").startswith("RW-")]
    return {
        "mission_code": result.mission_code,
        "summary": {
            "report_time": report_time or ReportBuilder.current_report_time(),
            "runway_crater_count": len(runway_craters),
            "runway_available_length_m": available_length,
            "runway_condition": condition,
            "runway_operation": operation,
            "facilities": facility_status or [],
            "uxos": uxo_items or [],
        },
    }


class ReportBuilder:
    def __init__(self, now: Callable[[], datetime] | None = None):
        self._now = now

    @staticmethod
    def current_report_time() -> str:
        return datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y년 %m월 %d일 %H시%M분")

    def report_time(self) -> str:
        if self._now is None:
            return self.current_report_time()
        value = self._now()
        return value.strftime("%Y년 %m월 %d일 %H시%M분")

    def summarize(
        self,
        result: MissionResult,
        facility_status: list[dict] | None = None,
        uxo_items: list[dict] | None = None,
    ) -> dict:
        return summarize_for_report(
            result,
            facility_status,
            uxo_items,
            report_time=self.report_time(),
        )

    def build_template(self, summary: dict) -> str:
        data = summary.get("summary", {})
        report_time = str(data["report_time"])
        crater_count = int(data.get("runway_crater_count", 0))
        available_length = int(data.get("runway_available_length_m", 0))
        condition = str(data.get("runway_condition", "운용 불가"))
        operation = str(data.get("runway_operation", "사용 불가능"))
        report = (
            f"{report_time} 기준, 활주로 폭파구 {crater_count}개, "
            f"가용 길이 {available_length:,}m. 활주로 {condition}, {operation}."
        )
        validate_report_text(report)
        return report
