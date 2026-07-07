"""Optional Gemini SDK report client.

The API key is read from GEMINI_API_KEY. Never commit real keys.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any


class GeminiReportClient:
    def __init__(self, model: str, timeout_sec: int = 20, logger: logging.Logger | None = None):
        self.model = model
        self.timeout_sec = timeout_sec
        self.logger = logger or logging.getLogger("maicon")

    def generate_report(self, summary: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        try:
            from google import genai
            from google.genai import types
        except Exception as exc:
            raise RuntimeError(f"google-genai package is not available: {exc}") from exc

        client = genai.Client(api_key=api_key)
        prompt = (
            "다음 구조화된 정찰/피해평가 결과만 근거로 한국어 군사 BDA 상황보고서를 작성하라. "
            "추측하지 말고, 누락 정보는 확인 필요로 표현하라. "
            "반드시 JSON 객체만 출력하라. JSON 스키마: "
            f"{json.dumps(schema, ensure_ascii=False)} "
            "입력 요약: "
            f"{json.dumps(summary, ensure_ascii=False)}"
        )

        config = types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=schema,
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

