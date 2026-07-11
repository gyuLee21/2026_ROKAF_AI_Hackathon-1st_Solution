from bda_pipeline.reporting.gemini_report_client import EXAMPLE_RESPONSE, _build_report_prompt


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

    assert EXAMPLE_RESPONSE["mission_code"] in prompt
    assert EXAMPLE_RESPONSE["report"] in prompt
    assert "format example only" in prompt
    assert "do not copy" in prompt
    assert "REAL1234" in prompt
    assert "2026년 08월 01일 09시30분" in prompt
