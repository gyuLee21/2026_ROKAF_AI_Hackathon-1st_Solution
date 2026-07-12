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


def test_only_first_overview_creates_reference_map(monkeypatch, tmp_path):
    calls = {"build": 0, "observe": 0, "features": 0}
    worker_threads: dict[str, str] = {}
    sent: list[set[str]] = []

    class _OverviewBuilder:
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
    pipeline.zone_mapper = mapper
    pipeline.overview_builder = _OverviewBuilder()
    def _build_features(bev, map_version):
        calls["features"] += 1
        worker_threads["features"] = threading.current_thread().name
        return SimpleNamespace(feature_count=100, map_version=map_version)

    def _detect(*args):
        worker_threads["detector"] = threading.current_thread().name
        return []

    pipeline.map_feature_builder = SimpleNamespace(build=_build_features)
    pipeline.map_feature_cache = None
    pipeline.overview_damage_detector = SimpleNamespace(predict=_detect)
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
    monkeypatch.setattr(event_module, "draw_homography_debug", lambda *args: None)
    monkeypatch.setattr(event_module, "draw_detections", lambda *args: None)
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    pipeline._process_overview("overview_001", Path("one.jpg"), image, [])
    pipeline._process_overview("overview_002", Path("two.jpg"), image, [])

    assert calls == {"build": 1, "observe": 1, "features": 1}
    assert worker_threads["features"].startswith("map-sift")
    assert worker_threads["features"] != worker_threads["detector"]
    assert pipeline.state.map_version == 1
    assert pipeline.state.map_state is not None
    assert pipeline.state.map_state.source_image_id == "overview_001"
    # Deterministic scoring JSON is queued before report generation so a slow
    # Gemini/network path cannot delay crater/facility results.
    assert "facility_status.json" in sent[0]
    assert {"crater_detect.json", "crater_count.json", "runway_status.json"} <= sent[0]
    assert any("report.json" in filenames for filenames in sent)
    assert sum("report.json" in filenames for filenames in sent) == 1
    assert "report.json" not in sent[-1]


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
