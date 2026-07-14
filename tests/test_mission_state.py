from bda_pipeline.core.event_models import UxoObservation
from bda_pipeline.core.mission_state import MissionState
from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.core.models import Detection
from bda_pipeline.vision.zone_mapper import ZoneMapper

CLASS_MAP = load_yaml("configs/class_map.yaml")


def _facility_det(zone: str, status: str) -> Detection:
    return Detection(
        task="facility",
        label="facility",
        confidence=0.6,
        bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        center_px=(5.0, 5.0),
        center_world=(0.0, 0.0),
        zone=zone,
        size=None,
        status=status,
        image_name="overview_001.jpg",
        metadata={},
    )


def _obs(
    x: float,
    y: float,
    confidence: float = 0.5,
    *,
    uxo_type: str = "missile",
    source_image: str = "low_001",
    inlier_count: int = 40,
) -> UxoObservation:
    return UxoObservation(
        uxo_type=uxo_type,
        confidence=confidence,
        bbox_xyxy=(1.0, 2.0, 3.0, 4.0),
        center_low_xy=(2.0, 3.0),
        center_world_cm=(x, y),
        zone="TW-B4",
        source_image=source_image,
        map_version=1,
        registration_source="global_map",
        inlier_count=inlier_count,
        inlier_ratio=0.5,
        reprojection_error=2.0,
    )


def test_mission_state_merges_nearby_uxo_observations():
    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, {}, uxo_merge_distance_cm=30.0)

    changed_first = state.update_uxos([_obs(350.0, 280.0, 0.45)])
    changed_second = state.update_uxos([_obs(355.0, 282.0, 0.70)])

    result = state.to_mission_result()
    assert changed_first == {"uxo_detect.json", "uxo_count.json"}
    assert changed_second == {"uxo_detect.json", "uxo_count.json"}
    assert len(result.uxos) == 1
    assert result.uxos[0].confidence == 0.70
    assert result.uxos[0].metadata["cluster_id"] == "UXO-001"


def test_mission_state_keeps_one_uxo_per_zone_even_when_positions_and_types_differ():
    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, {}, uxo_one_per_zone=True)

    state.update_uxos([_obs(310.0, 280.0, 0.80, uxo_type="cluster", source_image="low_001")])
    state.update_uxos(
        [
            _obs(
                390.0,
                300.0,
                0.70,
                uxo_type="missile",
                source_image="low_002",
                inlier_count=60,
            )
        ]
    )

    result = state.to_mission_result()
    assert len(result.uxos) == 1
    assert result.uxos[0].label == "missile"
    assert result.uxos[0].metadata["source_images"] == ["low_001", "low_002"]


def _crater_det(
    zone: str,
    size: str,
    confidence: float,
    *,
    inlier_count: int = 40,
    reprojection_error: float = 2.0,
) -> Detection:
    return Detection(
        task="crater",
        label="crater",
        confidence=confidence,
        bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        center_px=(5.0, 5.0),
        center_world=(75.0, 200.0),
        zone=zone,
        size=size,
        status=None,
        image_name="low_alt.jpg",
        metadata={
            "source": "low_alt_hazards",
            "inlier_count": inlier_count,
            "reprojection_error": reprojection_error,
        },
    )


def test_uxo_miss_on_overlapping_image_does_not_delete_positive_state():
    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, {}, uxo_one_per_zone=True)
    state.update_uxos([_obs(350.0, 280.0, source_image="low_001")])

    changed = state.update_uxos([])

    assert changed == set()
    assert len(state.to_mission_result().uxos) == 1


def test_facility_closeup_target_is_consumed_once():
    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, CLASS_MAP)

    target = state.arm_facility_closeup("FA-02", (200.0, 40.0), "nadir_001")

    assert target.zone == "FA-02"
    assert state.consume_facility_closeup() == target
    assert state.consume_facility_closeup() is None


def test_apply_facility_closeup_upgrades_status_but_never_downgrades():
    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, CLASS_MAP)

    changed = state.apply_facility_closeup("FA-02", "destroy")
    assert changed == {"facility_status.json"}
    assert next(f for f in state.facilities if f.zone == "FA-02").status == "destroy"

    # already-fire status must not be downgraded by a later "destroy" observation
    state.facilities[0].status = "fire"
    changed_again = state.apply_facility_closeup("FA-02", "destroy")
    assert changed_again == set()
    assert state.facilities[0].status == "fire"


def test_overview_update_does_not_downgrade_closeup_damage():
    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, CLASS_MAP)
    state.apply_facility_closeup("FA-02", "destroy")
    overview_normal = Detection(
        task="facility",
        label="facility",
        confidence=0.9,
        bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        center_px=(5.0, 5.0),
        center_world=zone_mapper.zone_center("FA-02"),
        zone="FA-02",
        size=None,
        status="normal",
        image_name="overview.jpg",
    )

    changed = state.update_overview_fire_classifications([overview_normal])

    assert changed == set()
    assert state.facilities[0].status == "destroy"


def test_overview_refresh_does_not_erase_higher_priority_closeup_status():
    """rules-summary.md: 파손+화재가 동시 발생한 시설물은 화재로 최종 판정.

    Overview (top-down) can't see side damage/fire, so a later overview pass
    reporting "normal" for a zone must not wipe out a "destroy"/"fire" status
    a facility_closeup shot already confirmed for that zone.
    """
    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, CLASS_MAP)

    state.update_overview_fire_classifications([_facility_det("FA-02", "normal")])
    state.apply_facility_closeup("FA-02", "fire")
    assert next(f for f in state.facilities if f.zone == "FA-02").status == "fire"

    # a later overview pass sees the (still standing) building and reports "normal" again
    changed = state.update_overview_fire_classifications([_facility_det("FA-02", "normal")])

    assert next(f for f in state.facilities if f.zone == "FA-02").status == "fire"
    assert changed == set()  # nothing actually changed from the dashboard's perspective


def test_overview_refresh_can_upgrade_status_when_it_detects_worse():
    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, CLASS_MAP)

    state.update_overview_fire_classifications([_facility_det("FA-03", "normal")])
    changed = state.update_overview_fire_classifications([_facility_det("FA-03", "fire")])

    assert next(f for f in state.facilities if f.zone == "FA-03").status == "fire"
    assert changed == {"facility_status.json"}


def test_overview_fire_and_damage_combination_uses_status_priority():
    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, CLASS_MAP)

    state.update_overview_classifications([
        _facility_det("FA-01", "normal"),
        _facility_det("FA-01", "normal"),
        _facility_det("FA-02", "normal"),
        _facility_det("FA-02", "destroy"),
        _facility_det("FA-03", "fire"),
        _facility_det("FA-03", "normal"),
        _facility_det("FA-04", "fire"),
        _facility_det("FA-04", "destroy"),
    ])

    statuses = {item.zone: item.status for item in state.facilities}
    assert statuses == {
        "FA-01": "normal",
        "FA-02": "destroy",
        "FA-03": "fire",
        "FA-04": "fire",
    }


def test_low_alt_miss_does_not_delete_confirmed_crater():
    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, CLASS_MAP)
    state.update_craters([_crater_det("RW-02", "small", 0.80)])

    changed = state.update_craters([])

    assert changed == set()
    assert [(det.zone, det.size) for det in state.craters] == [("RW-02", "small")]


def test_better_registered_crater_observation_replaces_same_zone_size():
    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, CLASS_MAP)
    state.update_craters([_crater_det("RW-02", "small", 0.95, inlier_count=30)])

    changed = state.update_craters(
        [_crater_det("RW-02", "big", 0.90, inlier_count=60)]
    )

    assert changed == {"crater_detect.json", "crater_count.json", "runway_status.json"}
    assert [(det.zone, det.size, det.confidence) for det in state.craters] == [
        ("RW-02", "big", 0.90)
    ]


def test_crater_conflict_uses_confidence_then_lower_reprojection_error():
    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, CLASS_MAP)
    state.update_craters(
        [_crater_det("RW-02", "small", 0.80, inlier_count=50, reprojection_error=1.0)]
    )

    state.update_craters(
        [_crater_det("RW-02", "medium", 0.90, inlier_count=50, reprojection_error=3.0)]
    )
    assert state.craters[0].size == "medium"

    state.update_craters(
        [_crater_det("RW-02", "big", 0.90, inlier_count=50, reprojection_error=0.5)]
    )
    assert state.craters[0].size == "big"


def test_crater_state_keeps_one_per_zone_and_at_most_five():
    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, CLASS_MAP)
    detections = [
        _crater_det(f"RW-{index:02d}", "small", 0.50 + index / 100, inlier_count=40 + index)
        for index in range(1, 7)
    ]
    detections.append(_crater_det("RW-06", "big", 0.99, inlier_count=100))

    state.update_craters(detections)

    assert len(state.craters) == 5
    assert len({detection.zone for detection in state.craters}) == 5
    assert next(detection for detection in state.craters if detection.zone == "RW-06").size == "big"


def test_first_valid_low_alt_observation_publishes_empty_baselines_and_full_runway():
    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, CLASS_MAP)

    changed = state.begin_low_alt_hazards_observation()

    assert state.low_alt_hazards_observed is True
    assert state.runway_available_length_m == 3000
    assert changed == {
        "crater_detect.json",
        "crater_count.json",
        "runway_status.json",
        "uxo_detect.json",
        "uxo_count.json",
    }
    assert state.begin_low_alt_hazards_observation() == set()
