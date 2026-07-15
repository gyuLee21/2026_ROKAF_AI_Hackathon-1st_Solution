"""Optional Gemini SDK report client.

The API key is read from GEMINI_API_KEY. Never commit real keys.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any


GEMINI_TEMPERATURE = 0.0


DEFAULT_SYSTEM_PROMPT = (
    "You are a Korean military BDA reporting assistant. Use only the structured "
    "mission summary provided by the pipeline. Preserve its report time, crater "
    "count, runway length, condition, and operation decision exactly. Write one "
    "Korean sentence of 50 to 100 characters including spaces. Do not infer or "
    "recalculate facts. Always use the exact Korean term '폭파구'; never replace "
    "it with '분화구', '탄흔', or another synonym. Follow the official-PDF "
    "narrative format shown by the example input/output pair, but never copy "
    "its example values. Return "
    "JSON only and match the provided schema."
)

EXAMPLE_SUMMARY = {
    "mission_code": "AB12CD34",
    "summary": {
        "report_time": "2026년 07월16일14시27분",
        "runway_crater_count": 4,
        "runway_available_length_m": 1200,
        "runway_condition": "비상 운용",
        "runway_operation": "사용 가능 여부 검토",
        "facilities": [],
        "uxos": [],
    },
}

EXAMPLE_RESPONSE = {
    "mission_code": "AB12CD34",
    "report": (
        "2026년 07월16일14시27분 기준, 활주로 폭파구 4개, 가용 길이 "
        "1,200미터, 비상 운용 상태로 사용 가능 여부 검토가 필요하다."
    ),
}


def _validate_summary_encoding(summary: dict[str, Any]) -> None:
    """Reject text already damaged before it reaches the Gemini SDK.

    Windows PowerShell 5.1 may replace non-ASCII stdin text with ``?`` when
    ``$OutputEncoding`` is left at its US-ASCII default.  The mission runtime
    does not use that stdin path, but failing here prevents a malformed prompt
    from consuming an API request if a caller introduces the same problem.
    """
    data = summary.get("summary", {})
    for field in ("report_time", "runway_condition", "runway_operation"):
        value = data.get(field)
        if not isinstance(value, str):
            raise ValueError(f"Gemini summary field {field!r} must be a string")
        if "?" in value or "\ufffd" in value:
            raise ValueError(
                f"Gemini summary field {field!r} contains encoding replacement characters"
            )


def _build_report_prompt(summary: dict[str, Any], schema: dict[str, Any]) -> str:
    return (
        "Write one Korean BDA situation report of 50 to 100 characters including "
        "spaces. Include the supplied report_time, runway_crater_count, "
        "runway_available_length_m, runway_condition, and runway_operation exactly. "
        "Use the exact term '폭파구' and do not use a synonym. Do not add, "
        "infer, or recalculate facts. Follow the official PDF's narrative sentence "
        "structure rather than writing a terse comma-separated list. The following "
        "is an official-format example input/output pair only; do not copy its "
        "mission code, time, or analysis values. Example input: "
        f"{json.dumps(EXAMPLE_SUMMARY, ensure_ascii=False)} Example output: "
        f"{json.dumps(EXAMPLE_RESPONSE, ensure_ascii=False)} "
        "Return only one JSON object that matches this schema: "
        f"{json.dumps(schema, ensure_ascii=False)} "
        "Mission summary for the actual response: "
        f"{json.dumps(summary, ensure_ascii=False)}"
    )


def _sanitize_response_schema(schema: Any) -> Any:
    """Remove JSON Schema keys that Gemini response_schema does not accept."""
    unsupported_keys = {"$schema", "additionalProperties"}
    if isinstance(schema, dict):
        return {
            key: _sanitize_response_schema(value)
            for key, value in schema.items()
            if key not in unsupported_keys
        }
    if isinstance(schema, list):
        return [_sanitize_response_schema(value) for value in schema]
    return schema


class GeminiReportClient:
    def __init__(
        self,
        model: str,
        timeout_sec: int = 20,
        system_prompt: str | None = None,
        logger: logging.Logger | None = None,
    ):
        self.model = model
        self.timeout_sec = timeout_sec
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.logger = logger or logging.getLogger("bda_pipeline")

    def generate_report(self, summary: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        _validate_summary_encoding(summary)
        try:
            from google import genai
            from google.genai import types
        except Exception as exc:
            raise RuntimeError(f"google-genai package is not available: {exc}") from exc

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=self.timeout_sec * 1000),
        )
        prompt = _build_report_prompt(summary, schema)

        gemini_schema = _sanitize_response_schema(schema)
        config = types.GenerateContentConfig(
            temperature=GEMINI_TEMPERATURE,
            system_instruction=self.system_prompt,
            response_mime_type="application/json",
            response_schema=gemini_schema,
        )
        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Gemini response did not contain text")
        return json.loads(text)
