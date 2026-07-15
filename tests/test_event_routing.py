import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import bda_pipeline.pipeline.event_pipeline as event_module
from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.core.event_models import (
    FacilityCloseupResult,
    FacilityConditionPrediction,
    GeoMatchResult,
    RawDetection,
    OverviewMap,
)
from bda_pipeline.core.models import ArucoMarker, Detection
from bda_pipeline.core.exceptions import InitialOverviewRequiredError
from bda_pipeline.core.mission_state import MissionState
from bda_pipeline.pipeline.event_pipeline import EventMissionPipeline
from bda_pipeline.pipeline.image_router import ImageRouter
from bda_pipeline.vision.zone_mapper import ZoneMapper


class _Sender:
    def __init__(self):
        self.calls = []

    def send_changed(self, changed):
        self.calls.append(changed)


def _pipeline(geo: GeoMatchResult, events: list[str]) -> EventMissionPipeline:
    pipeline = object.__new__(EventMissionPipeline)
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    pipeline.state = MissionState("TEST1234", mapper, load_yaml("configs/class_map.yaml"))
    pipeline.state.map_state = SimpleNamespace(map_version=1)
    pipeline.zone_mapper = mapper
    pipeline.map_feature_cache = SimpleNamespace(map_version=1)
    pipeline.registrar = SimpleNamespace(
        estimate=lambda *args: events.append("sift") or geo,
    )
    pipeline.low_alt_hazards_detector = SimpleNamespace(
        predict_raw=lambda *args: events.append("low_alt_hazards_sahi") or [],
    )
    pipeline.changed_sender = _Sender()
    pipeline.event_cfg = {}
    pipeline.config = {"class_map": load_yaml("configs/class_map.yaml")}
    pipeline.timings = {}
    pipeline.logger = logging.getLogger("test_event_routing")
    pipeline._save_low_alt_debug = lambda *args: None
    pipeline._save_facility_target_debug = lambda *args: None
    pipeline._refresh_report_if_changed = lambda **kwargs: True
    return pipeline


def _geo_with_translation(y_offset: float) -> GeoMatchResult:
    return GeoMatchResult(
        ok=True,
        image_id="low_001",
        h_low_to_world_cm=[[1.0, 0.0, 0.0], [0.0, 1.0, y_offset], [0.0, 0.0, 1.0]],
        inlier_count=50,
        inlier_ratio=0.5,
        footprint_ok=True,
    )


def test_geo_failure_does_not_run_any_gpu_detector():
    events: list[str] = []
    pipeline = _pipeline(GeoMatchResult(ok=False, image_id="low_001", reason="no_match"), events)

    pipeline._process_low_alt("low_001", Path("low.jpg"), np.zeros((100, 100, 3), dtype=np.uint8))

    assert events == ["sift"]


def test_fa_position_arms_next_image_without_running_low_alt_hazards():
    events: list[str] = []
    pipeline = _pipeline(_geo_with_translation(0.0), events)

    pipeline._process_low_alt("nadir_fa", Path("fa.jpg"), np.zeros((100, 100, 3), dtype=np.uint8))

    assert events == ["sift"]
    assert pipeline.state.pending_facility_closeup is not None
    assert pipeline.state.pending_facility_closeup.zone == "FA-01"


def test_rw_tw_route_runs_one_combined_sahi_pass_only_after_sift():
    events: list[str] = []
    pipeline = _pipeline(_geo_with_translation(150.0), events)

    pipeline._process_low_alt("low_rw", Path("rw.jpg"), np.zeros((100, 100, 3), dtype=np.uint8))

    assert events == ["sift", "low_alt_hazards_sahi"]
    assert pipeline.state.pending_facility_closeup is None
    assert pipeline.changed_sender.calls[-1] == {
        "crater_detect.json",
        "crater_count.json",
        "runway_status.json",
        "uxo_detect.json",
        "uxo_count.json",
        "report.json",
    }


def test_combined_low_alt_pass_maps_uxo_and_crater_with_same_homography():
    events: list[str] = []
    pipeline = _pipeline(_geo_with_translation(150.0), events)
    pipeline.low_alt_hazards_detector = SimpleNamespace(
        predict_raw=lambda *args: [
            RawDetection("missile", 0.81, (20.0, 20.0, 30.0, 30.0)),
            RawDetection("crater_small", 0.88, (60.0, 40.0, 80.0, 60.0)),
        ]
    )

    pipeline._process_low_alt(
        "low_mixed",
        Path("mixed.jpg"),
        np.zeros((100, 100, 3), dtype=np.uint8),
    )

    result = pipeline.state.to_mission_result()
    assert [(detection.label, detection.zone) for detection in result.uxos] == [
        ("missile", "RW-01")
    ]
    assert [(detection.size, detection.zone) for detection in result.craters] == [
        ("small", "RW-02")
    ]
    crater = result.craters[0]
    assert crater.metadata["source_class"] == "crater_small"
    assert crater.metadata["size_source"] == "model_class"
    assert "bbox_world_area_cm2" in crater.metadata


def test_dummy_low_alt_hazards_use_normal_mapping_and_json_flow():
    events: list[str] = []
    pipeline = _pipeline(_geo_with_translation(150.0), events)
    pipeline.low_alt_hazards_mode = "dummy"
    pipeline.low_alt_hazards_detector = None
    pipeline.event_cfg = {
        "dummy_low_alt_hazards": {
            "uxo_type": "missile",
            "crater_class": "crater_medium",
            "confidence": 0.99,
        }
    }

    pipeline._process_low_alt(
        "low_dummy",
        Path("dummy.jpg"),
        np.zeros((100, 100, 3), dtype=np.uint8),
    )

    result = pipeline.state.to_mission_result()
    assert events == ["sift"]
    assert [(detection.label, detection.zone) for detection in result.uxos] == [
        ("missile", "RW-01")
    ]
    assert [(detection.size, detection.zone) for detection in result.craters] == [
        ("medium", "RW-01")
    ]
    assert result.uxos[0].metadata["registration_source"].startswith("dummy:")
    assert result.craters[0].metadata["source"] == "dummy_low_alt_hazards"
    assert pipeline.state.low_alt_hazards_observed is True
    assert pipeline.changed_sender.calls[-1] == {
        "crater_detect.json",
        "crater_count.json",
        "runway_status.json",
        "uxo_detect.json",
        "uxo_count.json",
        "report.json",
    }


def test_low_alt_crater_outside_rw_tw_is_rejected():
    events: list[str] = []
    pipeline = _pipeline(_geo_with_translation(150.0), events)
    pipeline.low_alt_hazards_detector = SimpleNamespace(
        predict_raw=lambda *args: [
            RawDetection("crater_big", 0.92, (580.0, 20.0, 620.0, 60.0))
        ]
    )

    pipeline._process_low_alt(
        "low_outside",
        Path("outside.jpg"),
        np.zeros((100, 100, 3), dtype=np.uint8),
    )

    assert pipeline.state.craters == []
    assert pipeline.state.low_alt_hazards_observed is True


def test_overview_hazards_crop_rw_tw_strip_and_restore_bev_coordinates():
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    map_state = OverviewMap(
        map_version=1,
        source_image_id="overview_reference",
        bev_image_path=None,
        width_px=5000,
        height_px=4000,
        scale_px_per_cm=10.0,
        h_overview_to_world_cm=np.eye(3).tolist(),
        h_overview_to_bev_px=np.eye(3).tolist(),
        aruco_ids=[1, 2, 3, 4],
    )
    pipeline = object.__new__(EventMissionPipeline)
    pipeline.state = MissionState("TEST1234", mapper, load_yaml("configs/class_map.yaml"))
    pipeline.state.map_state = map_state
    pipeline.zone_mapper = mapper
    pipeline.config = {"class_map": load_yaml("configs/class_map.yaml")}
    pipeline.event_cfg = {
        "overview_hazards": {
            "crop_to_rw_tw": True,
            "crop_padding_cm": 0,
        }
    }
    pipeline.overview_builder = SimpleNamespace(expected_aruco_ids=[1, 2, 3, 4])
    pipeline.logger = logging.getLogger("test_overview_hazards")
    observed_shapes: list[tuple[int, int]] = []

    def _predict(crop, image_name):
        observed_shapes.append(tuple(crop.shape[:2]))
        return [
            RawDetection("missile", 0.81, (100.0, 800.0, 200.0, 900.0)),
            RawDetection("crater_small", 0.88, (1200.0, 800.0, 1300.0, 900.0)),
        ]

    pipeline.overview_hazards_detector = SimpleNamespace(predict_raw=_predict)
    image_homography = SimpleNamespace(
        used_marker_ids=[1, 2, 3, 4],
        reprojection_error=0.25,
    )

    uxos, craters = pipeline._run_overview_hazards(
        "overview_001",
        Path("overview.jpg"),
        np.zeros((4000, 5000, 3), dtype=np.uint8),
        map_state,
        image_homography,
    )

    assert observed_shapes == [(2400, 5000)]
    assert [(observation.uxo_type, observation.zone) for observation in uxos] == [
        ("missile", "RW-01")
    ]
    assert uxos[0].bbox_xyxy == (100.0, 1600.0, 200.0, 1700.0)
    assert uxos[0].center_world_cm == (15.0, 165.0)
    assert [(detection.size, detection.zone) for detection in craters] == [
        ("small", "RW-03")
    ]
    assert craters[0].bbox_xyxy == (1200.0, 1600.0, 1300.0, 1700.0)
    assert craters[0].center_world == (125.0, 165.0)
    assert craters[0].metadata["source"] == "overview_hazards"


def test_non_overview_is_rejected_until_reference_map_exists(monkeypatch, tmp_path):
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    pipeline = object.__new__(EventMissionPipeline)
    pipeline.state = MissionState("TEST1234", mapper, load_yaml("configs/class_map.yaml"))
    pipeline.event_cfg = {
        "preprocessing": {"undistort_enabled": False},
    }
    pipeline.processed_count = 0
    pipeline.archive = SimpleNamespace(copy_input=lambda path: None)
    pipeline.aruco_estimator = SimpleNamespace(detect_markers=lambda image: [])
    pipeline.overview_builder = SimpleNamespace(
        expected_aruco_ids=[1, 2, 3, 4],
        is_overview=lambda markers: False,
    )
    pipeline.image_router = ImageRouter()
    pipeline.logger = logging.getLogger("test_initial_overview")
    monkeypatch.setattr(
        event_module,
        "load_image",
        lambda path: np.zeros((100, 100, 3), dtype=np.uint8),
    )

    with pytest.raises(InitialOverviewRequiredError, match="initial overview required"):
        pipeline.process_image(tmp_path / "low_alt.jpg")


def test_two_marker_topview_routes_to_overview_recovery(monkeypatch, tmp_path):
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    pipeline = object.__new__(EventMissionPipeline)
    pipeline.state = MissionState("TEST1234", mapper, load_yaml("configs/class_map.yaml"))
    pipeline.state.map_state = OverviewMap(
        map_version=1,
        source_image_id="reference",
        bev_image_path=None,
        width_px=5000,
        height_px=4000,
        scale_px_per_cm=10.0,
        h_overview_to_world_cm=np.eye(3).tolist(),
        h_overview_to_bev_px=np.eye(3).tolist(),
        aruco_ids=[1, 2, 3, 4],
    )
    pipeline.config = {
        "event_pipeline": {
            "overview": {
                "expected_aruco_ids": [1, 2, 3, 4],
                "sift_recovery_enabled": True,
                "sift_recovery_min_expected_markers": 2,
            }
        }
    }
    pipeline.event_cfg = pipeline.config["event_pipeline"]
    pipeline.processed_count = 0
    pipeline.save_input_images = False
    pipeline.timings = {}
    pipeline.image_timings = []
    pipeline.aruco_estimator = SimpleNamespace(
        detect_markers=lambda image: [
            ArucoMarker(marker_id, [], (0.0, 0.0)) for marker_id in (1, 3)
        ]
    )
    pipeline.overview_builder = SimpleNamespace(
        expected_aruco_ids=[1, 2, 3, 4],
        is_overview=lambda markers: False,
    )
    pipeline.image_router = ImageRouter()
    pipeline.logger = logging.getLogger("test_two_marker_overview")
    routes: list[str] = []
    pipeline._process_overview = lambda *args: routes.append("overview")
    pipeline._process_low_alt = lambda *args: routes.append("low_alt")
    pipeline._process_facility_closeup = lambda *args: routes.append("closeup")
    monkeypatch.setattr(
        event_module,
        "load_image",
        lambda path: np.zeros((100, 100, 3), dtype=np.uint8),
    )

    pipeline.process_image(tmp_path / "partial_overview.jpg")

    assert routes == ["overview"]
    assert pipeline.image_timings[0]["overview_registration"] == "sift_reference"


def test_processing_deadline_reserves_final_upload_time():
    pipeline = object.__new__(EventMissionPipeline)
    pipeline.config = {
        "execution": {
            "mission_duration_sec": 180,
            "deadline_policy": "start_json",
            "finalize_reserve_sec": 8,
        }
    }
    pipeline.logger = logging.getLogger("test_deadline")

    assert pipeline._processing_deadline(1000.0) == 1172.0


def test_monitor_only_policy_does_not_stop_image_processing_at_172_seconds():
    pipeline = object.__new__(EventMissionPipeline)
    pipeline.config = {
        "execution": {
            "mission_duration_sec": 180,
            "deadline_policy": "monitor_only",
            "finalize_reserve_sec": 8,
        }
    }
    pipeline.logger = logging.getLogger("test_monitor_only")

    assert pipeline._processing_deadline(1000.0) is None


def _closeup_pipeline(status: str) -> EventMissionPipeline:
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    pipeline = object.__new__(EventMissionPipeline)
    pipeline.state = MissionState("TEST1234", mapper, load_yaml("configs/class_map.yaml"))
    target = pipeline.state.arm_facility_closeup("FA-01", (80.0, 40.0), "nadir_001")
    label = "damage" if status == "destroy" else "normal"
    detection = Detection(
        task="facility",
        label="facility",
        confidence=0.9,
        bbox_xyxy=(10.0, 10.0, 90.0, 90.0),
        center_px=(50.0, 50.0),
        center_world=target.world_cm,
        zone=target.zone,
        size=None,
        status=status,
        image_name="closeup.jpg",
        metadata={},
    )
    result = FacilityCloseupResult(
        image_name="closeup.jpg",
        target=target,
        building_candidates=[],
        selected_bbox=(10.0, 10.0, 90.0, 90.0),
        crop_bbox=(2.0, 2.0, 98.0, 98.0),
        fallback_used=False,
        fallback_reason=None,
        classification=FacilityConditionPrediction(label, 0.9, {label: 0.9}, True),
        final_detection=detection,
        classification_crop=np.zeros((96, 96, 3), dtype=np.uint8),
    )
    pipeline.facility_closeup_detector = SimpleNamespace(predict=lambda *args: result)
    pipeline.changed_sender = _Sender()
    pipeline.save_debug_images = False
    pipeline.archive = SimpleNamespace(debug_dir=Path("unused"))
    pipeline.logger = logging.getLogger("test_facility_closeup_event")
    pipeline._active_image_stages = None
    return pipeline


def test_damage_closeup_updates_only_facility_payload():
    pipeline = _closeup_pipeline("destroy")

    pipeline._process_facility_closeup(
        "closeup_001",
        Path("closeup.jpg"),
        np.zeros((100, 100, 3), dtype=np.uint8),
        pipeline.state.pending_facility_closeup,
    )

    assert pipeline.state.facilities[0].status == "destroy"
    assert pipeline.changed_sender.calls == [{"facility_status.json"}]


def test_normal_closeup_is_recorded_but_does_not_change_state():
    pipeline = _closeup_pipeline("normal")

    pipeline._process_facility_closeup(
        "closeup_001",
        Path("closeup.jpg"),
        np.zeros((100, 100, 3), dtype=np.uint8),
        pipeline.state.pending_facility_closeup,
    )

    assert pipeline.state.facilities == []
    assert pipeline.changed_sender.calls == []
