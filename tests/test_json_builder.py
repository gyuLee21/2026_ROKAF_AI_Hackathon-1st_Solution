from pathlib import Path

import pytest

from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.core.models import Detection, MissionResult
from bda_pipeline.reporting.json_builder import JSON_FILENAMES, MissionJsonBuilder
from bda_pipeline.reporting.schema_validator import SchemaValidator
from bda_pipeline.vision.zone_mapper import ZoneMapper


def test_json_builder_writes_eight_files(tmp_path: Path):
    field_map = load_yaml("configs/field_map.yaml")
    class_map = load_yaml("configs/class_map.yaml")
    mapper = ZoneMapper(field_map)
    result = MissionResult(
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
                image_name="sample.jpg",
            )
        ],
        runway_available_length_m=1800,
        report_text=(
            "2026년 07월 16일 14시27분 기준, 활주로 폭파구 1개, "
            "가용 길이 1,800m. 활주로 제한 운용, 제한적 사용 가능."
        ),
    )

    builder = MissionJsonBuilder(mapper, class_map)
    paths = builder.write_all(result, tmp_path)

    assert [p.name for p in paths] == JSON_FILENAMES
    validator = SchemaValidator(Path("configs/schemas"))
    validator.validate_files(paths)
    for path in paths:
        assert '"mission_code"' in path.read_text(encoding="utf-8")


def test_crater_json_rejects_facility_zones():
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    builder = MissionJsonBuilder(mapper, load_yaml("configs/class_map.yaml"))
    result = MissionResult(
        mission_code="TEST1234",
        craters=[
            Detection(
                task="crater",
                label="crater",
                confidence=0.99,
                bbox_xyxy=(0, 0, 10, 10),
                center_px=(5, 5),
                center_world=(50, 40),
                zone="FA-01",
                size="big",
                status=None,
                image_name="false_positive.jpg",
            )
        ],
    )

    assert builder.build_crater_detect(result)["crater_detect"] == []


def test_uxo_json_accepts_only_runway_and_taxiway_zones():
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    builder = MissionJsonBuilder(mapper, load_yaml("configs/class_map.yaml"))

    def uxo(zone: str, label: str) -> Detection:
        return Detection(
            task="uxo",
            label=label,
            confidence=0.9,
            bbox_xyxy=(0, 0, 10, 10),
            center_px=(5, 5),
            center_world=(5, 5),
            zone=zone,
            size=None,
            status=None,
            image_name=f"{zone}.jpg",
        )

    result = MissionResult(
        mission_code="TEST1234",
        uxos=[
            uxo("RW-01", "cluster"),
            uxo("TW-A1", "dumb"),
            uxo("FA-01", "missile"),
        ],
    )

    assert builder.build_uxo_detect(result)["uxo_detect"] == [
        {"zone": "RW-01", "type": "cluster"},
        {"zone": "TW-A1", "type": "dumb"},
    ]
    assert builder.build_uxo_count(result)["uxo_count"] == 1


def test_schema_rejects_noncanonical_enum_spellings():
    validator = SchemaValidator(Path("configs/schemas"))

    with pytest.raises(ValueError, match="validation failed"):
        validator.validate_payload(
            "uxo_detect.json",
            {
                "mission_code": "TEST1234",
                "uxo_detect": [{"zone": "RW-01", "type": "misile"}],
            },
        )


def test_json_builder_rejects_noncanonical_wire_alias():
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    builder = MissionJsonBuilder(
        mapper,
        load_yaml("configs/class_map.yaml"),
        {"values": {"uxo_type": {"missile": "invalid_type"}}},
    )
    result = MissionResult(
        mission_code="TEST1234",
        uxos=[
            Detection(
                task="uxo",
                label="missile",
                confidence=0.9,
                bbox_xyxy=(0, 0, 10, 10),
                center_px=(5, 5),
                center_world=(5, 5),
                zone="RW-01",
                size=None,
                status=None,
                image_name="uxo.jpg",
            )
        ],
    )

    with pytest.raises(ValueError, match="invalid wire value"):
        builder.build_uxo_detect(result)


def test_official_wire_contract_uses_facility_zone_and_correct_missile_spelling():
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    builder = MissionJsonBuilder(mapper, load_yaml("configs/class_map.yaml"))
    result = MissionResult(
        mission_code="TEST1234",
        facilities=[
            Detection(
                task="facility",
                label="facility",
                confidence=0.9,
                bbox_xyxy=(0, 0, 10, 10),
                center_px=(5, 5),
                center_world=(50, 40),
                zone="FA-01",
                size=None,
                status="fire",
                image_name="overview.jpg",
            )
        ],
        uxos=[
            Detection(
                task="uxo",
                label="missile",
                confidence=0.9,
                bbox_xyxy=(0, 0, 10, 10),
                center_px=(5, 5),
                center_world=(25, 200),
                zone="RW-01",
                size=None,
                status=None,
                image_name="low.jpg",
            )
        ],
    )

    facilities = builder.build_facility_status(result)["facility_status"]
    uxos = builder.build_uxo_detect(result)["uxo_detect"]

    assert facilities[0] == {"zone": "FA-01", "status": "fire"}
    assert all("id" not in item for item in facilities)
    assert uxos == [{"zone": "RW-01", "type": "missile"}]


def test_uxo_json_caps_false_positive_burst_at_competition_maximum():
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    builder = MissionJsonBuilder(mapper, load_yaml("configs/class_map.yaml"))
    uxos = [
        Detection(
            task="uxo",
            label="missile",
            confidence=index / 10,
            bbox_xyxy=(0, 0, 10, 10),
            center_px=(5, 5),
            center_world=(5, 5),
            zone=f"RW-{index:02d}",
            size=None,
            status=None,
            image_name=f"uxo_{index}.jpg",
        )
        for index in range(1, 8)
    ]

    payload = builder.build_uxo_detect(MissionResult("TEST1234", uxos=uxos))

    assert len(payload["uxo_detect"]) == 6
    assert {item["zone"] for item in payload["uxo_detect"]} == {
        "RW-02",
        "RW-03",
        "RW-04",
        "RW-05",
        "RW-06",
        "RW-07",
    }
    SchemaValidator(Path("configs/schemas")).validate_payload("uxo_detect.json", payload)


def test_facility_uxos_never_consume_the_six_valid_submission_slots():
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    builder = MissionJsonBuilder(mapper, load_yaml("configs/class_map.yaml"))

    def uxo(zone: str, confidence: float) -> Detection:
        return Detection(
            task="uxo",
            label="cluster",
            confidence=confidence,
            bbox_xyxy=(0, 0, 10, 10),
            center_px=(5, 5),
            center_world=(5, 5),
            zone=zone,
            size=None,
            status=None,
            image_name=f"{zone}.jpg",
        )

    result = MissionResult(
        "TEST1234",
        uxos=[
            *[uxo(f"FA-{index:02d}", 0.99) for index in range(1, 7)],
            *[uxo(f"RW-{index:02d}", 0.80) for index in range(1, 4)],
            *[uxo(f"TW-A{index}", 0.70) for index in range(1, 4)],
        ],
    )

    payload = builder.build_uxo_detect(result)

    assert len(payload["uxo_detect"]) == 6
    assert all(item["zone"].startswith(("RW-", "TW-")) for item in payload["uxo_detect"])
    assert builder.build_uxo_count(result)["uxo_count"] == 3
