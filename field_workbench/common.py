"""현장 워크벤치 공통 경로와 처리 함수.

입력 경로:
- ``--config``: 보통 ``configs/venue.yaml``. 없으면 ``configs/mission.yaml``.
- 사진 경로는 각 명령의 ``--image``, ``--overview``, ``--low-alt``에 전달한다.

출력 경로:
- ``--out``을 생략하면 ``runs/field_workbench/<시각>/<명령>/``에 저장한다.
- 이 모듈은 서버, data/ai_outbox, MissionState를 사용하지 않는다.

확인 목적:
- 전체 파이프라인과 동일한 config, 원본 이미지 전처리, ArUco, BEV, SIFT 함수를
  독립 명령에서 안전하게 재사용하기 위한 최소 context이다.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bda_pipeline.core.config_loader import load_all_configs
from bda_pipeline.core.event_models import GlobalMapFeatures, OverviewMap
from bda_pipeline.core.models import ArucoMarker
from bda_pipeline.core.time_utils import timestamp_for_path
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.vision.aruco_homography import ArucoHomographyEstimator
from bda_pipeline.vision.global_map_features import GlobalMapFeatureBuilder
from bda_pipeline.vision.overview_map import OverviewMapBuilder
from bda_pipeline.vision.preprocess import ImagePreprocessor, load_image
from bda_pipeline.vision.zone_mapper import ZoneMapper


@dataclass
class WorkbenchContext:
    config_path: Path
    config: dict[str, Any]
    out_dir: Path
    logger: logging.Logger
    preprocessor: ImagePreprocessor
    zone_mapper: ZoneMapper


@dataclass
class ReferenceMap:
    source_path: Path
    raw_image: np.ndarray
    image: np.ndarray
    markers: list[ArucoMarker]
    overview: OverviewMap
    bev: np.ndarray
    map_features: GlobalMapFeatures


def create_context(
    command: str,
    config_path: str | Path,
    out_dir: str | Path | None,
) -> WorkbenchContext:
    config_file = Path(config_path)
    config = load_all_configs(config_file)
    output = Path(out_dir) if out_dir else Path("runs/field_workbench") / timestamp_for_path() / command
    output.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"field_workbench.{command}")
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    event_cfg = config.get("event_pipeline", {})
    preprocessor = ImagePreprocessor(event_cfg.get("preprocessing", {}), logger=logger)
    zone_mapper = ZoneMapper(
        config["field_map"],
        nearest_zone_max_distance_cm=config.get("zone_mapping", {}).get(
            "nearest_zone_max_distance_cm"
        ),
    )
    return WorkbenchContext(
        config_path=config_file,
        config=config,
        out_dir=output,
        logger=logger,
        preprocessor=preprocessor,
        zone_mapper=zone_mapper,
    )


def make_aruco_estimator(context: WorkbenchContext) -> ArucoHomographyEstimator:
    cfg = context.config.get("homography", {})
    overview_cfg = context.config.get("event_pipeline", {}).get("overview", {})
    return ArucoHomographyEstimator(
        field_map=context.config["field_map"],
        dictionary_name=str(cfg.get("aruco_dictionary", "DICT_4X4_50")),
        min_markers=int(cfg.get("min_markers", 4)),
        cache_file=None,
        allow_manual_fallback=False,
        use_marker_corners=bool(overview_cfg.get("use_marker_corners", True)),
        logger=context.logger,
    )


def make_overview_builder(context: WorkbenchContext) -> OverviewMapBuilder:
    event_cfg = context.config.get("event_pipeline", {})
    overview_cfg = event_cfg.get("overview", {})
    return OverviewMapBuilder(
        field_map=context.config["field_map"],
        scale_px_per_cm=float(event_cfg.get("map_scale_px_per_cm", 8)),
        expected_aruco_ids=list(overview_cfg.get("expected_aruco_ids", [1, 2, 3, 4])),
        min_expected_markers=int(overview_cfg.get("min_expected_markers", 4)),
        use_marker_corners=bool(overview_cfg.get("use_marker_corners", True)),
        logger=context.logger,
    )


def load_processed_image(context: WorkbenchContext, path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"image not found: {source}")
    raw = load_image(source)
    return raw, context.preprocessor.process(raw)


def build_reference_map(context: WorkbenchContext, overview_path: str | Path) -> ReferenceMap:
    source = Path(overview_path).resolve()
    raw, image = load_processed_image(context, source)
    estimator = make_aruco_estimator(context)
    markers = estimator.detect_markers(image)
    builder = make_overview_builder(context)
    if not builder.is_overview(markers):
        expected = builder.expected_aruco_ids
        seen = sorted(marker.marker_id for marker in markers)
        raise RuntimeError(f"overview markers insufficient: expected={expected}, detected={seen}")
    overview, bev = builder.build(
        image_id=source.stem,
        image=image,
        markers=markers,
        out_dir=context.out_dir / "bev",
        map_version=1,
    )
    if overview is None or bev is None:
        raise RuntimeError("overview BEV creation failed")
    registration_cfg = context.config.get("event_pipeline", {}).get("registration", {})
    map_features = GlobalMapFeatureBuilder(
        nfeatures=int(registration_cfg.get("map_sift_nfeatures", 12000)),
        logger=context.logger,
    ).build(bev, overview.map_version)
    if map_features is None:
        raise RuntimeError("overview SIFT feature cache is empty")
    return ReferenceMap(source, raw, image, markers, overview, bev, map_features)


def json_safe(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return json_safe(dataclasses.asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_safe(item) for item in value]
    return value


def save_result(context: WorkbenchContext, payload: dict[str, Any]) -> Path:
    result = {
        "tool": context.logger.name,
        "config": str(context.config_path),
        "output_dir": str(context.out_dir.resolve()),
        **payload,
    }
    return atomic_write_json(context.out_dir / "result.json", json_safe(result))
