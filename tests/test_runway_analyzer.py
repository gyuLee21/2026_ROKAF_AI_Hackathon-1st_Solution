from bda_pipeline.analysis.crater_analyzer import CraterAnalyzer
from bda_pipeline.analysis.runway_analyzer import RunwayAnalyzer
from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.core.models import Detection
from bda_pipeline.vision.zone_mapper import ZoneMapper


def _crater(zone: str, confidence: float = 0.9, size: str = "medium") -> Detection:
    return Detection(
        task="crater",
        label="crater",
        confidence=confidence,
        bbox_xyxy=(0, 0, 10, 10),
        center_px=(5, 5),
        center_world=None,
        zone=zone,
        size=size,
        status=None,
        image_name="sample.jpg",
    )


def test_runway_available_length_m_uses_real_meters():
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    analyzer = RunwayAnalyzer(mapper)

    assert analyzer.available_length_m([_crater("RW-04")]) == 1800
    assert analyzer.available_length_m([_crater("RW-03"), _crater("RW-07")]) == 900


def test_crater_dedupe_keeps_one_detection_per_zone():
    detections = [
        _crater("RW-02", confidence=0.40, size="small"),
        _crater("RW-02", confidence=0.95, size="big"),
    ]

    deduped = CraterAnalyzer().dedupe(detections)

    assert len(deduped) == 1
    assert deduped[0].size == "big"
    assert CraterAnalyzer().runway_count(detections) == 1


def test_crater_dedupe_caps_output_at_competition_maximum():
    detections = [
        _crater(f"RW-{index:02d}", confidence=index / 10)
        for index in range(1, 8)
    ]

    deduped = CraterAnalyzer().dedupe(detections)

    assert len(deduped) == 5
    assert {det.zone for det in deduped} == {"RW-03", "RW-04", "RW-05", "RW-06", "RW-07"}


def test_crater_count_excludes_taxiway_and_facility_without_consuming_cap():
    detections = [
        _crater("FA-01", confidence=1.0),
        _crater("TW-A1", confidence=0.99),
        *[_crater(f"RW-{index:02d}", confidence=0.8) for index in range(1, 5)],
    ]

    deduped = CraterAnalyzer().dedupe(detections)

    assert {det.zone for det in deduped} == {
        "TW-A1",
        "RW-01",
        "RW-02",
        "RW-03",
        "RW-04",
    }
    assert CraterAnalyzer().runway_count(detections) == 4
