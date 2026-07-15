import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bda_pipeline.core.event_models import GeoMatchResult, OverviewMap, RawDetection
from bda_pipeline.core.logging_utils import FlowStage
from bda_pipeline.core.mission_state import MissionState
from bda_pipeline.detectors.facility_closeup_detector import FacilityBuildingDetector
from bda_pipeline.pipeline.event_pipeline import EventMissionPipeline
from bda_pipeline.vision.zone_mapper import ZoneMapper
from bda_pipeline.core.config_loader import load_yaml


def test_flow_stage_logs_start_time_and_elapsed(caplog):
    logger = logging.getLogger("bda_pipeline.test.flow")
    with caplog.at_level(logging.INFO, logger=logger.name):
        stage = FlowStage(logger, "unit_stage", image_id="image-1")
        stage.finish(items=3)

    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "[FLOW] stage=unit_stage status=start" in message
        and "started_at=" in message
        for message in messages
    )
    assert any(
        "[FLOW] stage=unit_stage status=done" in message
        and "started_at=" in message
        and "elapsed=" in message
        and "items=3" in message
        for message in messages
    )


def test_facility_building_keeps_below_threshold_diagnostic_boxes():
    detector = object.__new__(FacilityBuildingDetector)
    detector.task_name = "facility_building"
    detector.conf = 0.25
    detector.diagnostic_conf = 0.10
    detector.class_names = {0: "building"}
    detector.class_thresholds = {"building": 0.25}
    detector.logger = logging.getLogger("bda_pipeline.test.building_trace")

    class _Box:
        def __init__(self, confidence: float, bbox):
            self.cls = [0]
            self.conf = [confidence]
            self.xyxy = [SimpleNamespace(tolist=lambda: list(bbox))]

    result = SimpleNamespace(
        boxes=[
            _Box(0.15, (1, 2, 10, 12)),
            _Box(0.80, (20, 22, 40, 45)),
        ]
    )
    detector.runtime = SimpleNamespace(predict=lambda image, conf: [result])

    accepted, diagnostic = detector.predict_with_diagnostics(
        np.zeros((64, 64, 3), dtype=np.uint8),
        "facility.jpg",
    )

    assert [item.confidence for item in accepted] == [0.80]
    assert [item.confidence for item in diagnostic] == [0.15, 0.80]


def test_operational_trace_writes_one_chronological_folder(tmp_path: Path):
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    state = MissionState("TEST1234", mapper, load_yaml("configs/class_map.yaml"))
    state.map_state = OverviewMap(
        map_version=1,
        source_image_id="reference",
        bev_image_path=None,
        width_px=500,
        height_px=400,
        scale_px_per_cm=1.0,
        h_overview_to_world_cm=np.eye(3).tolist(),
        h_overview_to_bev_px=np.eye(3).tolist(),
        aruco_ids=[1, 2, 3, 4],
    )
    pipeline = object.__new__(EventMissionPipeline)
    pipeline.save_run_trace = True
    pipeline.archive = SimpleNamespace(trace_dir=tmp_path)
    pipeline.artifact_writer = None
    pipeline.zone_mapper = mapper
    pipeline.state = state
    pipeline._map_bev_image = np.zeros((400, 500, 3), dtype=np.uint8)
    pipeline.low_alt_hazards_detector = SimpleNamespace(
        conf=0.20,
        class_thresholds={"cluster": 0.20, "crater_small": 0.25},
        engine=SimpleNamespace(model_confidence_floor=lambda: 0.10),
    )
    geo = GeoMatchResult(
        ok=True,
        image_id="low-1",
        registration_source="global_map",
        h_low_to_world_cm=np.eye(3).tolist(),
        h_low_to_bev_px=np.eye(3).tolist(),
    )
    below = RawDetection("cluster", 0.15, (10, 170, 20, 180))
    accepted = RawDetection("crater_small", 0.30, (60, 170, 80, 190))

    pipeline._save_low_alt_trace(
        "low-1",
        np.zeros((400, 500, 3), dtype=np.uint8),
        geo,
        [below, accepted],
        [accepted],
        outcome="hazards_processed",
        center_zone="RW-02",
    )
    pipeline._save_map_trace(
        "low-1",
        "90_final_map",
        geo=geo,
        source_image_shape=(400, 500),
        title="low-alt RW-02",
    )

    assert (tmp_path / "low-1_20_low_alt_predictions.jpg").is_file()
    assert (tmp_path / "low-1_21_low_alt_predictions.json").is_file()
    assert (tmp_path / "low-1_90_final_map.jpg").is_file()
    payload = json.loads(
        (tmp_path / "low-1_21_low_alt_predictions.json").read_text(encoding="utf-8")
    )
    assert payload["thresholds"]["diagnostic_floor"] == 0.10
    assert [item["decision"] for item in payload["detections"]] == [
        "below_threshold",
        "mapped",
    ]
    assert {path.parent for path in tmp_path.iterdir()} == {tmp_path}
