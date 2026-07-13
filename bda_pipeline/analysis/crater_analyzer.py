"""Crater analysis."""

from __future__ import annotations

from bda_pipeline.core.models import Detection


class CraterAnalyzer:
    max_detections = 5
    valid_zone_prefixes = ("RW-", "TW-")

    def dedupe(self, detections: list[Detection]) -> list[Detection]:
        best: dict[str, Detection] = {}
        for det in detections:
            if det.zone is None or not det.zone.startswith(self.valid_zone_prefixes):
                continue
            if det.zone not in best or det.confidence > best[det.zone].confidence:
                best[det.zone] = det
        selected = sorted(
            best.values(),
            key=lambda det: (-det.confidence, det.zone or ""),
        )[: self.max_detections]
        return sorted(selected, key=lambda det: det.zone or "")

    def runway_count(self, detections: list[Detection]) -> int:
        return sum(1 for det in self.dedupe(detections) if (det.zone or "").startswith("RW-"))
