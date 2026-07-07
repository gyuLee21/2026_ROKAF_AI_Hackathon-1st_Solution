"""Crater analysis."""

from __future__ import annotations

from bda_pipeline.core.models import Detection


class CraterAnalyzer:
    def dedupe(self, detections: list[Detection]) -> list[Detection]:
        best: dict[tuple[str, str], Detection] = {}
        for det in detections:
            if det.zone is None:
                continue
            key = (det.zone, det.size or "medium")
            if key not in best or det.confidence > best[key].confidence:
                best[key] = det
        return list(best.values())

    def runway_count(self, detections: list[Detection]) -> int:
        return sum(1 for det in self.dedupe(detections) if (det.zone or "").startswith("RW-"))

