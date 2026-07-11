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


def _obs(x: float, y: float, confidence: float = 0.5) -> UxoObservation:
    return UxoObservation(
        uxo_type="missile",
        confidence=confidence,
        bbox_xyxy=(1.0, 2.0, 3.0, 4.0),
        center_low_xy=(2.0, 3.0),
        center_world_cm=(x, y),
        zone="TW-B4",
        source_image="low_001",
        map_version=1,
        best_crop_id="tw_b",
        inlier_count=40,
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


def test_recent_known_position_expires_after_max_age(monkeypatch):
    import bda_pipeline.core.mission_state as mission_state_module

    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, CLASS_MAP)

    assert state.recent_known_position(max_age_sec=5.0) is None

    state.update_last_known_position((80.0, 40.0), image_id="nadir_001", timestamp=100.0)

    monkeypatch.setattr(mission_state_module.time, "time", lambda: 103.0)
    assert state.recent_known_position(max_age_sec=5.0) == (80.0, 40.0)

    monkeypatch.setattr(mission_state_module.time, "time", lambda: 200.0)
    assert state.recent_known_position(max_age_sec=5.0) is None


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

    changed = state.update_overview_detections([], [overview_normal])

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

    state.update_overview_detections(craters=[], facilities=[_facility_det("FA-02", "normal")])
    state.apply_facility_closeup("FA-02", "fire")
    assert next(f for f in state.facilities if f.zone == "FA-02").status == "fire"

    # a later overview pass sees the (still standing) building and reports "normal" again
    changed = state.update_overview_detections(craters=[], facilities=[_facility_det("FA-02", "normal")])

    assert next(f for f in state.facilities if f.zone == "FA-02").status == "fire"
    assert changed == set()  # nothing actually changed from the dashboard's perspective


def test_overview_refresh_can_upgrade_status_when_it_detects_worse():
    zone_mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", zone_mapper, CLASS_MAP)

    state.update_overview_detections(craters=[], facilities=[_facility_det("FA-03", "normal")])
    changed = state.update_overview_detections(craters=[], facilities=[_facility_det("FA-03", "fire")])

    assert next(f for f in state.facilities if f.zone == "FA-03").status == "fire"
    assert changed == {"facility_status.json"}
