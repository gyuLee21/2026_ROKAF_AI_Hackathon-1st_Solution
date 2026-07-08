from bda_pipeline.core.event_models import UxoObservation
from bda_pipeline.core.mission_state import MissionState
from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.vision.zone_mapper import ZoneMapper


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
