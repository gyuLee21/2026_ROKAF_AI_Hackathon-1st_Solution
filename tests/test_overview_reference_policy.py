import logging
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import bda_pipeline.pipeline.event_pipeline as event_module
from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.core.event_models import OverviewMap
from bda_pipeline.core.mission_state import MissionState
from bda_pipeline.core.models import HomographyResult
from bda_pipeline.pipeline.event_pipeline import EventMissionPipeline
from bda_pipeline.vision.zone_mapper import ZoneMapper


def _overview(source: str) -> OverviewMap:
    return OverviewMap(
        map_version=1,
        source_image_id=source,
        bev_image_path=Path("bev.jpg"),
        width_px=5000,
        height_px=4000,
        scale_px_per_cm=10.0,
        h_overview_to_world_cm=np.eye(3).tolist(),
        h_overview_to_bev_px=np.eye(3).tolist(),
        aruco_ids=[1, 2, 3, 4],
        reprojection_error=0.0,
    )


def _homography() -> HomographyResult:
    return HomographyResult(
        matrix=np.eye(3).tolist(),
        inverse_matrix=np.eye(3).tolist(),
        used_marker_ids=[1, 2, 3, 4],
        reprojection_error=0.0,
        source_image_shape=(100, 100),
        timestamp="test",
    )


def test_permanent_reference_preloads_geometry_without_fire_inference(monkeypatch, tmp_path):
    reference = tmp_path / "reference.jpg"
    reference.write_bytes(b"image")
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    pipeline = object.__new__(EventMissionPipeline)
    pipeline.event_cfg = {
        "overview": {
            "preload_reference": True,
            "reference_image": str(reference),
        }
    }
    pipeline.preprocessor = SimpleNamespace(process=lambda image: image)
    pipeline.aruco_estimator = SimpleNamespace()
    pipeline.overview_builder = SimpleNamespace(
        expected_aruco_ids=[1, 2, 3, 4],
        min_expected_markers=4,
        is_overview=lambda markers: True,
        build=lambda **kwargs: (
            _overview(kwargs["image_id"]),
            np.zeros((100, 100, 3), dtype=np.uint8),
        ),
    )
    features = SimpleNamespace(feature_count=321, map_version=1)
    pipeline.map_feature_builder = SimpleNamespace(build=lambda bev, version: features)
    pipeline.state = MissionState("TEST1234", mapper, load_yaml("configs/class_map.yaml"))
    pipeline.map_feature_cache = None
    pipeline.archive = SimpleNamespace(warped_dir=tmp_path)
    pipeline.timings = {}
    pipeline.logger = logging.getLogger("test_permanent_reference")
    pipeline._save_overview_debug = lambda *args: None
    monkeypatch.setattr(
        event_module,
        "load_image",
        lambda path: np.zeros((100, 100, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        event_module,
        "detect_expected_markers",
        lambda *args, **kwargs: [SimpleNamespace(marker_id=value) for value in (1, 2, 3, 4)],
    )

    pipeline._preload_reference_overview()

    assert pipeline.state.map_state is not None
    assert pipeline.state.map_state.source_image_id.startswith("preloaded_reference_")
    assert pipeline.map_feature_cache is features
    assert pipeline.state.facilities == []
    assert pipeline.timings["reference_image"] == str(reference.resolve())


def test_only_first_overview_creates_reference_map(monkeypatch, tmp_path):
    calls = {"build": 0, "observe": 0, "features": 0, "hazards": 0}
    worker_threads: dict[str, str] = {}
    sent: list[set[str]] = []

    class _OverviewBuilder:
        def is_overview(self, markers):
            return True

        def build(self, **kwargs):
            calls["build"] += 1
            return _overview(kwargs["image_id"]), np.zeros((100, 100, 3), dtype=np.uint8)

        def estimate_observation_homography(self, markers, source_image_shape):
            calls["observe"] += 1
            return _homography()

        def warp_observation_to_bev(self, image, image_to_world):
            return image.copy()

    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    pipeline = object.__new__(EventMissionPipeline)
    pipeline.state = MissionState("TEST1234", mapper, load_yaml("configs/class_map.yaml"))
    pipeline.config = {"class_map": load_yaml("configs/class_map.yaml")}
    pipeline.zone_mapper = mapper
    pipeline.overview_builder = _OverviewBuilder()
    def _build_features(bev, map_version):
        calls["features"] += 1
        worker_threads["features"] = threading.current_thread().name
        return SimpleNamespace(feature_count=100, map_version=map_version)

    def _classify(*args):
        worker_threads["classifier"] = threading.current_thread().name
        return SimpleNamespace(
            complete=True,
            detections=[],
            uncertain_zones=[],
            timings={},
            crops=[],
            to_dict=lambda: {"complete": True},
        )

    pipeline.map_feature_builder = SimpleNamespace(build=_build_features)
    pipeline.map_feature_cache = None
    pipeline.overview_fire_classifier = SimpleNamespace(predict=_classify)
    pipeline.overview_damage_classifier = SimpleNamespace(
        predict_crops=lambda *args: SimpleNamespace(
            detections=[], uncertain_zones=[], timings={}, predictions={},
            to_dict=lambda: {"uncertain_zones": []},
        )
    )
    pipeline.overview_hazards_detector = SimpleNamespace(
        predict_raw=lambda *args: calls.__setitem__("hazards", calls["hazards"] + 1) or []
    )
    pipeline.changed_sender = SimpleNamespace(send_changed=lambda changed: sent.append(set(changed)))
    pipeline.json_builder = SimpleNamespace()
    pipeline.report_generator = SimpleNamespace(
        generate=lambda result, json_builder: (
            "2026년 07월 16일 14시27분 기준, 활주로 폭파구 0개, "
            "가용 길이 0m. 활주로 운용 불가, 사용 불가능."
        )
    )
    pipeline.archive = SimpleNamespace(warped_dir=tmp_path, debug_dir=tmp_path)
    pipeline.event_cfg = {
        "overview": {"update_policy": "first_valid"},
        "low_alt": {"pending_reprocess_on_map_update": False},
    }
    pipeline.timings = {}
    pipeline.logger = logging.getLogger("test_overview_reference")
    pipeline._save_overview_debug = lambda *args: None
    pipeline._save_overview_observation_debug = lambda *args: None
    pipeline._refresh_report_if_changed = lambda **kwargs: True
    monkeypatch.setattr(event_module, "draw_homography_debug", lambda *args: None)
    monkeypatch.setattr(event_module, "draw_overview_fire_classifications", lambda *args: None)
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    pipeline._process_overview("overview_001", Path("one.jpg"), image, [])
    pipeline._process_overview("overview_002", Path("two.jpg"), image, [])

    assert calls == {"build": 1, "observe": 1, "features": 1, "hazards": 2}
    assert worker_threads["features"].startswith("map-sift")
    assert worker_threads["features"] != worker_threads["classifier"]
    assert pipeline.state.map_version == 1
    assert pipeline.state.map_state is not None
    assert pipeline.state.map_state.source_image_id == "overview_001"
    # The first overview now publishes both facility and zero-result hazard baselines.
    assert sent == [
        {
            "facility_status.json",
            "uxo_detect.json",
            "uxo_count.json",
            "crater_detect.json",
            "crater_count.json",
            "runway_status.json",
            "report.json",
        },
        set(),
    ]
    assert pipeline.state.runway_available_length_m is not None
    assert pipeline.state.craters == []


def test_initial_overview_uncertain_crop_does_not_commit_map_or_facility_json(tmp_path):
    class _OverviewBuilder:
        def build(self, **kwargs):
            return _overview(kwargs["image_id"]), np.zeros((100, 100, 3), dtype=np.uint8)

    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    pipeline = object.__new__(EventMissionPipeline)
    pipeline.state = MissionState("TEST1234", mapper, load_yaml("configs/class_map.yaml"))
    pipeline.zone_mapper = mapper
    pipeline.overview_builder = _OverviewBuilder()
    pipeline.map_feature_builder = SimpleNamespace(
        build=lambda bev, map_version: SimpleNamespace(feature_count=100, map_version=map_version)
    )
    pipeline.map_feature_cache = None
    pipeline.overview_fire_classifier = SimpleNamespace(
        predict=lambda *args: SimpleNamespace(
            complete=False,
            detections=[],
            uncertain_zones=["FA-03"],
            timings={"overview_crop_sec": 0.01, "overview_fire_batch_sec": 0.02},
            crops=[],
            to_dict=lambda: {"complete": False, "uncertain_zones": ["FA-03"]},
        )
    )
    pipeline.overview_damage_classifier = SimpleNamespace(
        predict_crops=lambda *args: SimpleNamespace(
            detections=[], uncertain_zones=[], timings={}, predictions={},
            to_dict=lambda: {"uncertain_zones": []},
        )
    )
    sent: list[set[str]] = []
    pipeline.changed_sender = SimpleNamespace(send_changed=lambda changed: sent.append(set(changed)))
    pipeline.archive = SimpleNamespace(warped_dir=tmp_path, debug_dir=tmp_path)
    pipeline.event_cfg = {
        "overview": {"update_policy": "first_valid"},
        "low_alt": {"pending_reprocess_on_map_update": False},
    }
    pipeline.timings = {}
    pipeline.logger = logging.getLogger("test_uncertain_overview")
    pipeline._save_overview_debug = lambda *args: None
    pipeline._save_overview_fire_debug = lambda *args: None
    pipeline._save_overview_damage_debug = lambda *args: None
    pipeline._queue_debug_artifact = lambda *args: None
    pipeline._record_active_stage = lambda *args: None

    pipeline._process_overview(
        "overview_uncertain",
        Path("uncertain.jpg"),
        np.zeros((100, 100, 3), dtype=np.uint8),
        [],
    )

    assert pipeline.state.map_state is None
    assert pipeline.map_feature_cache is None
    assert pipeline.state.facilities == []
    assert sent == []


def test_report_refreshes_only_when_report_facts_change():
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    pipeline = object.__new__(EventMissionPipeline)
    pipeline.state = MissionState("TEST1234", mapper, load_yaml("configs/class_map.yaml"))
    calls: list[int] = []
    pipeline.json_builder = SimpleNamespace()
    pipeline.report_generator = SimpleNamespace(
        generate=lambda result, json_builder: calls.append(int(result.runway_available_length_m or 0)) or "report"
    )
    pipeline._last_report_facts = None

    assert pipeline._refresh_report_if_changed() is True
    assert pipeline._refresh_report_if_changed() is False

    pipeline.state.runway_available_length_m = 1500
    assert pipeline._refresh_report_if_changed() is True
    assert calls == [0, 1500]
