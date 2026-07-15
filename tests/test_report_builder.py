from datetime import datetime
from pathlib import Path

import pytest

from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.core.models import Detection, MissionResult
from bda_pipeline.reporting.json_builder import MissionJsonBuilder
from bda_pipeline.reporting.report_builder import (
    ReportBuilder,
    report_facts_for_result,
    validate_report_against_summary,
    validate_report_text,
)
from bda_pipeline.reporting.report_service import DEFAULT_GEMINI_MODEL, MissionReportGenerator
from bda_pipeline.vision.zone_mapper import ZoneMapper


def _result(length: int = 1200) -> MissionResult:
    return MissionResult(
        mission_code="TEST1234",
        craters=[
            Detection(
                task="crater",
                label="crater",
                confidence=0.9,
                bbox_xyxy=(0, 0, 10, 10),
                center_px=(5, 5),
                center_world=(75, 200),
                zone="RW-02",
                size="medium",
                status=None,
                image_name="overview.jpg",
            )
        ],
        runway_available_length_m=length,
    )


def _json_builder() -> MissionJsonBuilder:
    return MissionJsonBuilder(
        ZoneMapper(load_yaml("configs/field_map.yaml")),
        load_yaml("configs/class_map.yaml"),
    )


def _fixed_builder() -> ReportBuilder:
    return ReportBuilder(now=lambda: datetime(2026, 7, 16, 14, 27))


def test_default_gemini_model_matches_deployed_config():
    assert DEFAULT_GEMINI_MODEL == "gemini-2.5-flash"
    assert load_yaml("configs/mission.yaml")["gemini"]["model"] == DEFAULT_GEMINI_MODEL
    assert load_yaml("configs/mission.yaml")["gemini"]["thinking_budget"] == 0


@pytest.mark.parametrize(
    ("length", "expected"),
    [
        (2100, "정상, 사용 가능"),
        (1500, "제한 운용, 제한적 사용 가능"),
        (900, "비상 운용, 사용 가능 여부 검토"),
        (899, "운용 불가, 사용 불가능"),
    ],
)
def test_template_meets_report_contract(length: int, expected: str):
    builder = _fixed_builder()
    report = builder.build_template(builder.summarize(_result(length)))

    validate_report_text(report)
    assert "2026년 07월 16일 14시27분" in report
    assert "활주로 폭파구 1개" in report
    assert expected in report


class _RetryingGemini:
    def __init__(self):
        self.calls = 0

    def generate_report(self, summary, schema):
        self.calls += 1
        if self.calls == 1:
            return {"mission_code": "TEST1234", "report": "너무 짧은 보고"}
        return {
            "mission_code": "TEST1234",
            "report": (
                "2026년 07월 16일 14시27분 기준, 활주로 폭파구 1개, "
                "가용 길이 1,200m. 활주로 비상 운용, 사용 가능 여부 검토."
            ),
        }


def test_gemini_report_is_retried_and_validated():
    client = _RetryingGemini()
    generator = MissionReportGenerator(
        {"gemini": {"enabled": True}},
        client=client,
        report_builder=_fixed_builder(),
    )

    report = generator.generate(_result(), _json_builder())

    assert client.calls == 2
    validate_report_text(report)


class _AlwaysRewrittenOperationGemini:
    def generate_report(self, summary, schema):
        return {
            "mission_code": "TEST1234",
            "report": (
                "2026년 07월 16일 14시27분 기준, 활주로 폭파구 1개, "
                "가용 길이 1,200m. 활주로 비상 운용, "
                "사용 검토 여부가 필요하다고 판단된다."
            ),
        }


def test_rewritten_operation_is_rejected_and_previous_fallback_is_used():
    generator = MissionReportGenerator(
        {"gemini": {"enabled": True}},
        client=_AlwaysRewrittenOperationGemini(),
        report_builder=_fixed_builder(),
    )

    report = generator.generate(_result(), _json_builder())

    assert report == (
        "2026년 07월 16일 14시27분 기준, 활주로 폭파구 1개, "
        "가용 길이 1,200m. 활주로 비상 운용, 사용 가능 여부 검토."
    )


def test_report_rejects_crater_synonym():
    builder = _fixed_builder()
    summary = builder.summarize(_result())
    report = builder.build_template(summary).replace("폭파구", "분화구")

    with pytest.raises(ValueError, match="required summary values"):
        validate_report_against_summary(report, summary)


def test_report_schema_rejects_out_of_range_text():
    from bda_pipeline.reporting.schema_validator import SchemaValidator

    validator = SchemaValidator(Path("configs/schemas"))
    with pytest.raises(ValueError, match="too short"):
        validator.validate_payload("report.json", {"mission_code": "TEST1234", "report": "짧음"})


def test_report_facts_exclude_time_and_non_report_state():
    result = _result(1500)
    facts = report_facts_for_result(result)

    assert facts == {
        "runway_crater_count": 1,
        "runway_available_length_m": 1500,
        "runway_condition": "제한 운용",
        "runway_operation": "제한적 사용 가능",
    }
