import pytest

from bda_pipeline.reporting.gemini_report_client import (
    EXAMPLE_RESPONSE,
    GEMINI_TEMPERATURE,
    GeminiReportClient,
    _build_report_prompt,
    _validate_summary_encoding,
)


def test_report_prompt_contains_example_and_actual_summary():
    summary = {
        "mission_code": "REAL1234",
        "summary": {
            "report_time": "2026년 08월 01일 09시30분",
            "runway_crater_count": 2,
            "runway_available_length_m": 1800,
            "runway_condition": "제한 운용",
            "runway_operation": "제한적 사용 가능",
        },
    }
    schema = {"type": "object"}

    prompt = _build_report_prompt(summary, schema)

    assert EXAMPLE_RESPONSE["report"] in prompt
    assert "format example only" in prompt
    assert "do not copy" in prompt
    assert "REAL1234" in prompt
    assert "2026년 08월 01일 09시30분" in prompt


def test_gemini_temperature_is_deterministic():
    assert GEMINI_TEMPERATURE == 0.0


def test_gemini_client_disables_thinking_with_zero_budget():
    from google.genai import types

    client = GeminiReportClient("gemini-2.5-flash", thinking_budget=0)
    config = client._generation_config(types, {"type": "object"})

    assert config.thinking_config.thinking_budget == 0


def test_previous_format_example_is_short_and_complete():
    report = EXAMPLE_RESPONSE["report"]

    assert 50 <= len(report) <= 100
    assert "2026년 07월 16일 14시27분" in report
    assert "활주로 폭파구 4개" in report
    assert "가용 길이 1,200m" in report
    assert "비상 운용" in report
    assert "사용 가능 여부 검토" in report


def test_valid_unicode_summary_is_preserved_in_prompt():
    summary = {
        "mission_code": "TEST1234",
        "summary": {
            "report_time": "2026년 07월 16일 14시27분",
            "runway_condition": "비상 운용",
            "runway_operation": "사용 가능 여부 검토",
        },
    }
    schema = {"type": "object"}

    _validate_summary_encoding(summary)
    prompt = _build_report_prompt(summary, schema)

    assert "2026년 07월 16일 14시27분" in prompt
    assert "비상 운용" in prompt
    assert "사용 가능 여부 검토" in prompt


@pytest.mark.parametrize("replacement", ["?", "\ufffd"])
def test_corrupted_unicode_summary_is_rejected_before_api_call(replacement):
    summary = {
        "mission_code": "TEST1234",
        "summary": {
            "report_time": "2026년 07월16일14시27분",
            "runway_condition": f"비상 {replacement}용",
            "runway_operation": "사용 가능 여부 검토",
        },
    }

    with pytest.raises(ValueError, match="encoding replacement characters"):
        _validate_summary_encoding(summary)
