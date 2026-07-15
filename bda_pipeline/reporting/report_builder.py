"""Build and validate the competition BDA report text."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime
from zoneinfo import ZoneInfo

from bda_pipeline.core.models import MissionResult


REPORT_MIN_LENGTH = 50
REPORT_MAX_LENGTH = 100
REPORT_TIME_PATTERN = re.compile(r"\d{4}년\s*\d{2}월\s*\d{2}일\s*\d{2}시\d{2}분")

# The official PDF uses a narrative operational judgment, not a terse list.
# Keep that style while following the authoritative status table; its 1,200 m
# example wording conflicts with the table and slightly exceeds the 100-char cap.
OPERATION_REPORT_CLAUSES = {
    "사용 가능": "사용 가능하다고 판단된다",
    "제한적 사용 가능": "제한적 사용이 가능하다고 판단된다",
    "사용 가능 여부 검토": "사용 여부 검토가 필요하다고 판단된다",
    "사용 불가(폐쇄)": "폐쇄가 필요하다고 판단된다",
}


def runway_status_for_length(available_length_m: float) -> tuple[str, str]:
    if available_length_m >= 2100:
        return "정상", "사용 가능"
    if available_length_m >= 1500:
        return "제한 운용", "제한적 사용 가능"
    if available_length_m >= 900:
        return "비상 운용", "사용 가능 여부 검토"
    return "운용 불가", "사용 불가(폐쇄)"


def operation_report_clause(operation: str) -> str:
    """Return the official-style sentence ending for a canonical operation value."""
    return OPERATION_REPORT_CLAUSES.get(operation, f"{operation}으로 판단된다")


def validate_report_text(report: str) -> None:
    length = len(report)
    if not REPORT_MIN_LENGTH <= length <= REPORT_MAX_LENGTH:
        raise ValueError(
            f"report must be {REPORT_MIN_LENGTH}-{REPORT_MAX_LENGTH} characters including spaces; got {length}"
        )
    if REPORT_TIME_PATTERN.search(report) is None:
        raise ValueError("report must include year/month/day/hour/minute")


def validate_report_against_summary(report: str, summary: dict) -> None:
    """Ensure Gemini preserved every deterministic competition report value."""
    validate_report_text(report)
    data = summary.get("summary", {})
    operation = str(data.get("runway_operation", ""))
    required_fragments = [
        str(data.get("report_time", "")),
        "폭파구",
        f"{int(data.get('runway_crater_count', 0))}개",
        str(data.get("runway_condition", "")),
        operation_report_clause(operation),
    ]
    missing = [fragment for fragment in required_fragments if fragment and fragment not in report]
    available_length = int(data.get("runway_available_length_m", 0))
    length_fragments = {str(available_length), f"{available_length:,}"}
    if not any(fragment in report for fragment in length_fragments):
        missing.append(f"runway_available_length_m={available_length}")
    if missing:
        raise ValueError(f"report changed or omitted required summary values: {', '.join(missing)}")


def report_facts_for_result(result: MissionResult) -> dict[str, int | str]:
    """Return only deterministic values that affect the competition report."""
    available_length = int(result.runway_available_length_m or 0)
    condition, operation = runway_status_for_length(available_length)
    runway_craters = [det for det in result.craters if (det.zone or "").startswith("RW-")]
    return {
        "runway_crater_count": len(runway_craters),
        "runway_available_length_m": available_length,
        "runway_condition": condition,
        "runway_operation": operation,
    }


def summarize_for_report(
    result: MissionResult,
    facility_status: list[dict] | None = None,
    uxo_items: list[dict] | None = None,
    *,
    report_time: str | None = None,
) -> dict:
    facts = report_facts_for_result(result)
    return {
        "mission_code": result.mission_code,
        "summary": {
            "report_time": report_time or ReportBuilder.current_report_time(),
            **facts,
            "facilities": facility_status or [],
            "uxos": uxo_items or [],
        },
    }


class ReportBuilder:
    def __init__(self, now: Callable[[], datetime] | None = None):
        self._now = now

    @staticmethod
    def current_report_time() -> str:
        return datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y년 %m월%d일%H시%M분")

    def report_time(self) -> str:
        if self._now is None:
            return self.current_report_time()
        value = self._now()
        return value.strftime("%Y년 %m월%d일%H시%M분")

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
        operation = str(data.get("runway_operation", "사용 불가(폐쇄)"))
        report = (
            f"{report_time} 기준, 활주로 구역에서 폭파구 {crater_count}개가 탐지됐고 "
            f"가용 길이는 {available_length:,}미터다. 활주로는 {condition} 상태로 "
            f"{operation_report_clause(operation)}."
        )
        validate_report_text(report)
        return report
