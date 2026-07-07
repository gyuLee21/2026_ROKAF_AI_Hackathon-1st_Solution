"""Report text builder with template fallback."""

from __future__ import annotations

from bda_pipeline.core.models import MissionResult


def summarize_for_report(result: MissionResult, facility_status: list[dict], uxo_items: list[dict]) -> dict:
    return {
        "mission_code": result.mission_code,
        "summary": {
            "craters": [
                {"zone": det.zone, "size": det.size or "medium"}
                for det in result.craters
                if det.zone
            ],
            "runway_status": result.runway_available_length_m or 0,
            "facilities": facility_status,
            "uxos": uxo_items,
            "uxo_count": len([item for item in uxo_items if item.get("zone", "").startswith("RW-")]),
        },
    }


class ReportBuilder:
    def build_template(self, summary: dict) -> str:
        data = summary.get("summary", {})
        craters = data.get("craters", [])
        facilities = data.get("facilities", [])
        uxos = data.get("uxos", [])
        damaged = [
            f"{f['id']} {f['status']}"
            for f in facilities
            if f.get("status") in {"destroy", "fire"}
        ]
        facility_text = ", ".join(damaged) if damaged else "특이 피해 없음"
        uxo_text = ", ".join(f"{u['zone']} {u['type']}" for u in uxos) if uxos else "식별 없음"
        runway_status = data.get("runway_status", 0)
        status_text = self._runway_operation_status(float(runway_status))
        return (
            f"활주로 피해: 폭파구 {len(craters)}개 확인. "
            f"가용 활주로 길이 {runway_status}m, {status_text}. "
            f"시설물 피해: {facility_text}. "
            f"불발탄: {uxo_text}. "
            "추가 정찰 및 안전 확인 필요."
        )

    def _runway_operation_status(self, available_length_m: float) -> str:
        if available_length_m >= 2100:
            return "양호"
        if available_length_m >= 1500:
            return "제한 운용"
        if available_length_m >= 900:
            return "비상 운용"
        return "운용 불가"
