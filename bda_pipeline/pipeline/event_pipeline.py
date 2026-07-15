"""Event-driven overview/low-altitude mission pipeline."""

from __future__ import annotations

import logging
import math
import threading
import time
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from bda_pipeline.core.event_models import FacilityCloseupTarget, GeoMatchResult, RawDetection, UxoObservation
from bda_pipeline.core.exceptions import InitialOverviewRequiredError
from bda_pipeline.core.logging_utils import FlowStage, log_flow
from bda_pipeline.core.models import Detection
from bda_pipeline.core.mission_state import (
    CRATER_CHANGED_JSONS,
    FACILITY_CHANGED_JSONS,
    MissionState,
)
from bda_pipeline.core.time_utils import timestamp_for_path
from bda_pipeline.detectors.facility_closeup_detector import FacilityCloseupDetector
from bda_pipeline.detectors.factory import (
    make_facility_closeup_detector,
    make_low_alt_hazards_detector,
    make_overview_damage_classifier,
    make_overview_fire_classifier,
    make_overview_hazards_detector,
)
from bda_pipeline.detectors.crater_sizing import (
    crater_size_from_world_area,
    world_bbox_geometry_from_matrix,
)
from bda_pipeline.detectors.overview_fire_classifier import OverviewFireClassifier
from bda_pipeline.detectors.overview_damage_classifier import OverviewDamageClassifier
from bda_pipeline.detectors.sahi_low_alt_hazards_detector import (
    CRATER_SIZE_BY_LABEL,
    UXO_LABELS,
    SahiLowAltHazardsDetector,
)
from bda_pipeline.detectors.sahi_overview_hazards_detector import SahiOverviewHazardsDetector
from bda_pipeline.io.dashboard_client import DashboardClient, resolve_dashboard_json_url
from bda_pipeline.io.async_artifacts import AsyncArtifactWriter
from bda_pipeline.io.drone_receiver import ADBDroneReceiver
from bda_pipeline.io.file_archive import RunArchive
from bda_pipeline.io.image_watcher import DirectoryImageWatcher, ImageWatchService
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.io.local_image_source import LocalImageSource
from bda_pipeline.pipeline.changed_sender import ChangedJsonSender
from bda_pipeline.pipeline.image_router import ImageRoute, ImageRouter
from bda_pipeline.reporting.async_report import AsyncReportCoordinator
from bda_pipeline.reporting.json_builder import JSON_FILENAMES, MissionJsonBuilder
from bda_pipeline.reporting.report_service import MissionReportGenerator
from bda_pipeline.reporting.report_builder import report_facts_for_result
from bda_pipeline.reporting.schema_validator import SchemaValidator
from bda_pipeline.vision.aruco_homography import (
    ArucoHomographyEstimator,
    detect_expected_markers,
)
from bda_pipeline.vision.debug_draw import (
    draw_aruco_trace,
    draw_facility_closeup_selection,
    draw_homography_debug,
    draw_low_alt_trace,
    draw_mission_map_trace,
    draw_overview_damage_classifications,
    draw_overview_fire_classifications,
)
from bda_pipeline.vision.global_map_features import GlobalMapFeatureBuilder
from bda_pipeline.vision.low_alt_registration import LowAltRegistrar
from bda_pipeline.vision.map_geometry import transform_point
from bda_pipeline.vision.overview_map import (
    OverviewMapBuilder,
    homography_result_from_overview,
)
from bda_pipeline.vision.overview_recovery import (
    homography_from_recovery,
    is_recoverable_overview,
    make_overview_recovery_registrar,
    recover_overview_bev,
    recovery_enabled,
    recovery_min_expected_markers,
)
from bda_pipeline.vision.preprocess import ImagePreprocessor, load_image, save_image, undistort_if_configured
from bda_pipeline.vision.zone_mapper import ZoneMapper


class EventMissionPipeline:
    def __init__(
        self,
        config: dict[str, Any],
        archive: RunArchive,
        logger: logging.Logger,
        dry_run: bool,
        skip_validation: bool,
        skip_gemini: bool = False,
    ):
        self.config = config
        self.archive = archive
        self.logger = logger
        self.dry_run = dry_run
        self.skip_validation = skip_validation
        self.mission_code = str(config["mission"]["mission_code"])
        self.event_cfg = config.get("event_pipeline", {})
        self.save_debug_images = bool(config.get("pipeline", {}).get("save_debug_images", False))
        self.save_input_images = bool(config.get("pipeline", {}).get("save_input_images", True))
        self.dummy_mode = bool(config.get("pipeline", {}).get("dummy_if_model_missing", False))
        self.save_run_trace = (
            bool(config.get("pipeline", {}).get("save_run_trace", True))
            and not self.dummy_mode
        )
        if self.save_run_trace:
            self.archive.trace_dir.mkdir(parents=True, exist_ok=True)
            log_flow(
                logger,
                "trace_archive",
                "ready",
                path=self.archive.trace_dir,
            )
        self.preprocessor = ImagePreprocessor(self.event_cfg.get("preprocessing", {}), logger=logger)
        self.artifact_writer = AsyncArtifactWriter(logger)
        self.zone_mapper = ZoneMapper(
            config["field_map"],
            nearest_zone_max_distance_cm=config.get("zone_mapping", {}).get("nearest_zone_max_distance_cm"),
        )
        self.json_builder = MissionJsonBuilder(
            self.zone_mapper,
            config.get("class_map", {}),
            config.get("wire_format", {}),
        )
        self.report_generator = MissionReportGenerator(
            config,
            skip_gemini=skip_gemini,
            logger=logger,
        )
        self.validator = SchemaValidator(Path(config.get("schema_dir", "configs/schemas")))
        server_cfg = config["server"]
        self.dashboard = DashboardClient(
            url=resolve_dashboard_json_url(
                server_cfg["dashboard_json_url"],
                self.mission_code,
            ),
            timeout_sec=int(server_cfg.get("timeout_sec", 10)),
            retry_count=int(server_cfg.get("retry_count", 3)),
            retry_sleep_sec=float(server_cfg.get("retry_sleep_sec", 1)),
            multipart_field=str(server_cfg.get("multipart_field", "file")),
            dry_run=dry_run,
            sent_dir=Path(config["paths"]["sent"]),
            failed_dir=Path(config["paths"]["failed"]),
            logger=logger,
        )
        self.state = MissionState(
            mission_code=self.mission_code,
            zone_mapper=self.zone_mapper,
            class_map=config.get("class_map", {}),
            uxo_merge_distance_cm=float(self.event_cfg.get("state", {}).get("uxo_merge_distance_cm", 30.0)),
            uxo_one_per_zone=bool(self.event_cfg.get("state", {}).get("uxo_one_per_zone", True)),
        )
        self.changed_sender = ChangedJsonSender(
            state=self.state,
            builder=self.json_builder,
            validator=self.validator,
            dashboard=self.dashboard,
            outbox=Path(config["paths"]["ai_outbox"]),
            archive=archive,
            skip_validation=skip_validation,
            send_report_on_change=bool(self.event_cfg.get("state", {}).get("send_report_on_change", False)),
            async_send=not dry_run,
            logger=logger,
        )
        overview_cfg = self.event_cfg.get("overview", {})
        use_marker_corners = bool(overview_cfg.get("use_marker_corners", True))
        self.aruco_estimator = ArucoHomographyEstimator(
            field_map=config["field_map"],
            dictionary_name=config.get("homography", {}).get("aruco_dictionary", "DICT_4X4_50"),
            min_markers=int(config.get("homography", {}).get("min_markers", 4)),
            cache_file=Path(config.get("homography", {}).get("cache_file", "data/archive/homography_cache.json")),
            use_marker_corners=use_marker_corners,
            logger=logger,
        )
        self.overview_builder = OverviewMapBuilder(
            field_map=config["field_map"],
            scale_px_per_cm=float(self.event_cfg.get("map_scale_px_per_cm", 10)),
            expected_aruco_ids=list(overview_cfg.get("expected_aruco_ids", [1, 2, 3, 4])),
            min_expected_markers=int(overview_cfg.get("min_expected_markers", 4)),
            use_marker_corners=use_marker_corners,
            image_writer=self._queue_bev_image if bool(overview_cfg.get("save_bev", True)) else None,
            logger=logger,
        )
        registration_cfg = self.event_cfg.get("registration", {})
        self.map_feature_builder = GlobalMapFeatureBuilder(
            nfeatures=int(registration_cfg.get("map_sift_nfeatures", 12000)),
            logger=logger,
        )
        self.registrar = LowAltRegistrar(registration_cfg, logger=logger)
        self.overview_recovery_registrar = make_overview_recovery_registrar(config, logger)
        self.image_router = ImageRouter()
        self.map_feature_cache = None
        self.overview_fire_classifier = self._make_overview_fire_classifier()
        self.overview_damage_classifier = self._make_overview_damage_classifier()
        self.overview_hazards_detector = self._make_overview_hazards_detector()
        configured_low_alt_mode = self.event_cfg.get("low_alt_hazards_mode")
        if configured_low_alt_mode is None:
            configured_low_alt_mode = (
                "real" if bool(self.event_cfg.get("low_alt_hazards_enabled", True)) else "disabled"
            )
        self.low_alt_hazards_mode = str(configured_low_alt_mode).strip().lower()
        self.low_alt_hazards_enabled = self.low_alt_hazards_mode != "disabled"
        self.low_alt_hazards_detector = (
            self._make_low_alt_hazards_detector()
            if self.low_alt_hazards_mode == "real"
            else None
        )
        self.facility_closeup_detector = self._make_facility_closeup_detector()
        self.report_coordinator = (
            AsyncReportCoordinator(self.report_generator, logger)
            if self.report_generator.gemini_enabled
            else None
        )
        self.timings: dict[str, Any] = {}
        self.image_timings: list[dict[str, Any]] = []
        self.processed_count = 0
        self._last_report_facts: dict[str, int | str] | None = None
        self._report_version = 0
        self._latest_report_requested = 0
        self._mission_clock_started: float | None = None
        self._overview_fire_observed = False
        self._map_bev_image = None
        self._preload_reference_overview()

    def run(self, source: str, max_images: int, latest_only: bool, watch: bool = False, poll_sec: float = 2.0) -> int:
        started = time.perf_counter()
        mission_started = False
        mission_clock_started: float | None = None
        prepared_source = None
        uploads_flushed = True
        mission_incomplete = False
        try:
            dummy_mode = getattr(
                self,
                "dummy_mode",
                bool(self.config.get("pipeline", {}).get("dummy_if_model_missing", False)),
            )
            if not dummy_mode:
                self._preload_models()
            else:
                self.logger.info("explicit dummy mode: operational model warmup skipped")
            if watch:
                # Snapshot pre-existing files before start.json so photos created
                # after mission start are never mistaken for prior-round files.
                prepared_source = self._prepare_watch_source(source)
            mission_clock_started = time.monotonic()
            self._mission_clock_started = mission_clock_started
            start_stage = FlowStage(self.logger, "start_json")
            try:
                self.changed_sender.send_start_once()
            except Exception as exc:
                start_stage.fail(exc)
                raise
            start_stage.finish(send=not self.dry_run)
            if not self.dry_run and "start.json" in self.changed_sender.pending_filenames:
                raise RuntimeError("start.json was not accepted by the dashboard server")
            mission_started = True
            if watch:
                watch_stage = FlowStage(self.logger, "image_watch", source=source)
                try:
                    self._watch(
                        source,
                        max_images,
                        latest_only,
                        poll_sec,
                        prepared_source,
                        self._processing_deadline(mission_clock_started),
                    )
                except Exception as exc:
                    watch_stage.fail(exc)
                    raise
                watch_stage.finish(processed=self.processed_count)
            else:
                collection_stage = FlowStage(self.logger, "image_collection", source=source)
                paths = self._collect_once(source, max_images, latest_only)
                collection_stage.finish(count=len(paths))
                for path in paths:
                    self._dispatch_image(path)
        finally:
            report_flushed = self._finalize_async_report()
            self.timings["gemini_report_flushed"] = report_flushed
            if mission_started:
                if not getattr(self, "low_alt_hazards_enabled", True):
                    self.logger.info(
                        "mission finalized without low-altitude hazards by configuration"
                    )
                    if self.state.has_valid_map():
                        self.changed_sender.send_changed(set(FACILITY_CHANGED_JSONS))
                elif self.state.low_alt_hazards_observed:
                    # A valid low-altitude zero detection is still a result.
                    self.changed_sender.send_changed(set(JSON_FILENAMES) - {"start.json"})
                else:
                    mission_incomplete = True
                    warning = "mission incomplete: no valid low-altitude RW/TW hazard observation"
                    if warning not in self.state.warnings:
                        self.state.warnings.append(warning)
                    self.logger.error(warning)
                    if self.state.has_valid_map():
                        self.changed_sender.send_changed(set(FACILITY_CHANGED_JSONS))
                self.changed_sender.retry_pending()
                uploads_flushed = self.changed_sender.flush(
                    float(self.config.get("server", {}).get("async_flush_timeout_sec", 5.0))
                )
            self.changed_sender.close()
            artifact_writer = getattr(self, "artifact_writer", None)
            artifact_flushed = True
            if artifact_writer is not None:
                artifact_stage = FlowStage(
                    self.logger,
                    "artifact_flush",
                    pending=getattr(artifact_writer, "_queue", None).unfinished_tasks
                    if getattr(artifact_writer, "_queue", None) is not None
                    else None,
                )
                artifact_flushed = artifact_writer.flush(
                    float(self.config.get("pipeline", {}).get("artifact_flush_timeout_sec", 3.0))
                )
                artifact_writer.close()
                artifact_stage.finish(flushed=artifact_flushed)
            self.timings["artifacts_flushed"] = artifact_flushed
            self.timings["total_time"] = time.perf_counter() - started
            if mission_clock_started is not None:
                self.timings["mission_elapsed_time"] = time.monotonic() - mission_clock_started
            self.archive.save_json("mission_result.json", self.state.to_mission_result().to_dict())
            self.archive.save_json("timings.json", self.timings)
            self.archive.save_json("image_timings.json", {"images": getattr(self, "image_timings", [])})
            self.archive.save_json(
                "upload_status.json",
                self.changed_sender.upload_status(uploads_flushed),
            )
            if self.state.map_state is not None:
                self.archive.save_json("map_state.json", self.state.map_state.to_dict())
        self.logger.info(
            "event pipeline done processed=%s uploads_flushed=%s archive=%s",
            self.processed_count,
            uploads_flushed,
            self.archive.root,
        )
        return 1 if mission_incomplete else 0

    def _processing_deadline(self, mission_clock_started: float) -> float | None:
        execution_cfg = self.config.get("execution", {})
        policy = str(execution_cfg.get("deadline_policy", "monitor_only")).strip().lower()
        duration = float(execution_cfg.get("mission_duration_sec", 0))
        reserve = float(execution_cfg.get("finalize_reserve_sec", 0))
        if policy == "monitor_only":
            self.logger.info(
                "mission clock started duration=%.1fs deadline_policy=monitor_only; "
                "image monitoring continues until Ctrl+C or max_images",
                duration,
            )
            return None
        if policy != "start_json":
            raise ValueError(f"unsupported execution.deadline_policy: {policy}")
        if duration <= 0:
            return None
        processing_window = max(duration - reserve, 0.0)
        deadline = mission_clock_started + processing_window
        self.logger.info(
            "mission clock started duration=%.1fs processing_window=%.1fs finalize_reserve=%.1fs",
            duration,
            processing_window,
            reserve,
        )
        return deadline

    def _preload_models(self) -> None:
        started = time.perf_counter()
        detectors = [
            ("overview_fire", self.overview_fire_classifier),
            ("overview_damage", self.overview_damage_classifier),
            ("overview_hazards", self.overview_hazards_detector),
            ("facility_building", self.facility_closeup_detector.building_detector),
            ("facility_condition", self.facility_closeup_detector.condition_classifier),
        ]
        if self.low_alt_hazards_detector is not None:
            detectors.insert(2, ("low_alt_hazards", self.low_alt_hazards_detector))
        for name, detector in detectors:
            stage = FlowStage(self.logger, "model_preload", model=name)
            try:
                detector.warmup()
            except Exception as exc:
                stage.fail(exc, model=name)
                raise
            self.timings[f"model_preload_{name}_time"] = stage.finish(model=name)
            snapshot = self._gpu_memory_snapshot()
            for metric, value in snapshot.items():
                self.timings[f"model_preload_{name}_{metric}"] = value
        self.timings["model_preload_time"] = time.perf_counter() - started
        self.logger.info(
            "%s model weights preloaded in %.3fs",
            len(detectors),
            self.timings["model_preload_time"],
        )

    @staticmethod
    def _gpu_memory_snapshot() -> dict[str, float]:
        try:
            import torch

            if not torch.cuda.is_available():
                return {}
            return {
                "allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 2),
                "reserved_mb": round(torch.cuda.memory_reserved() / 1024**2, 2),
                "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
                "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 1024**2, 2),
            }
        except Exception:
            return {}

    def _prepare_watch_source(self, source: str):
        if source == "local":
            watcher_cfg = self.event_cfg.get("watcher", {})
            return DirectoryImageWatcher(
                directory=Path(self.config["paths"]["local_inbox"]),
                stable_polls=int(watcher_cfg.get("stable_polls", 2)),
                ignore_existing_on_start=bool(watcher_cfg.get("ignore_existing_on_start", True)),
                logger=self.logger,
            )
        if source == "adb":
            return ADBDroneReceiver(
                shell_path=self.config.get("adb", {}).get("shell_path", "/sdcard/DCIM/DJI Album"),
                local_inbox=Path(self.config["paths"]["local_inbox"]),
                poll_sec=float(self.config.get("adb", {}).get("poll_sec", 3)),
                ignore_existing_on_start=bool(self.config.get("adb", {}).get("ignore_existing_on_start", True)),
            )
        raise ValueError(f"unsupported image source: {source}")

    def _dispatch_image(self, image_path: Path) -> None:
        self._drain_report_results()
        self.changed_sender.retry_pending()
        try:
            self.process_image(image_path)
        finally:
            self._drain_report_results()

    def process_image(self, image_path: Path) -> None:
        image_started = time.perf_counter()
        image_id = self._make_image_id(image_path)
        self.processed_count += 1
        if not hasattr(self, "image_timings"):
            self.image_timings = []
        image_flow = FlowStage(self.logger, "image_process", image_id=image_id, source=image_path.name)
        stages: dict[str, Any] = {"image_id": image_id, "source": str(image_path)}
        self._active_image_stages = stages
        try:
            mission_clock = getattr(self, "_mission_clock_started", None)
            if mission_clock is not None and "first_image_elapsed_sec" not in self.timings:
                self.timings["first_image_elapsed_sec"] = time.monotonic() - mission_clock
            self._queue_trace_copy(image_id, "00_raw", image_path)

            decode_stage = FlowStage(self.logger, "image_decode", image_id=image_id)
            try:
                image = load_image(image_path)
            except Exception as exc:
                decode_stage.fail(exc)
                raise
            stages["decode_sec"] = decode_stage.finish(shape=f"{image.shape[1]}x{image.shape[0]}")

            archive_stage = FlowStage(self.logger, "input_archive", image_id=image_id)
            if getattr(self, "save_input_images", True):
                writer = getattr(self, "artifact_writer", None)
                if writer is None:
                    self.archive.copy_input(image_path)
                else:
                    writer.submit_copy(image_path, self.archive.input_dir / image_path.name)
            stages["archive_queue_sec"] = archive_stage.finish()

            preprocess_stage = FlowStage(self.logger, "preprocess", image_id=image_id)
            preprocessor = getattr(self, "preprocessor", None)
            try:
                image = (
                    preprocessor.process(image)
                    if preprocessor is not None
                    else undistort_if_configured(image, self.event_cfg.get("preprocessing", {}), logger=self.logger)
                )
            except Exception as exc:
                preprocess_stage.fail(exc)
                raise
            stages["undistort_sec"] = preprocess_stage.finish()
            self._queue_trace_artifact(
                f"{image_id}:preprocessed",
                save_image,
                self._trace_path(image_id, "01_preprocessed"),
                image,
            )

            aruco_stage = FlowStage(self.logger, "aruco_detect", image_id=image_id)
            overview_cfg = self.event_cfg.get("overview", {})
            full_marker_count = int(overview_cfg.get("min_expected_markers", 4))
            marker_requirement = (
                recovery_min_expected_markers(self.config)
                if self.state.has_valid_map() and recovery_enabled(self.config)
                else full_marker_count
            )
            try:
                markers = detect_expected_markers(
                    image,
                    self.aruco_estimator,
                    self.overview_builder.expected_aruco_ids,
                    minimum_expected=marker_requirement,
                )
            except Exception as exc:
                aruco_stage.fail(exc)
                raise
            marker_ids = sorted(marker.marker_id for marker in markers)
            stages["aruco_sec"] = aruco_stage.finish(markers=marker_ids)
            self._queue_trace_artifact(
                f"{image_id}:aruco",
                draw_aruco_trace,
                image,
                markers,
                self._trace_path(image_id, "02_aruco"),
            )

            is_overview = self.overview_builder.is_overview(markers)
            is_recovered_overview = (
                self.state.has_valid_map()
                and not is_overview
                and is_recoverable_overview(
                    markers,
                    self.overview_builder.expected_aruco_ids,
                    self.config,
                )
            )
            if not self.state.has_valid_map() and not is_overview:
                raise InitialOverviewRequiredError(
                    f"initial overview required before other images: image_id={image_id}"
                )
            route = self.image_router.route(
                is_overview=is_overview or is_recovered_overview,
                facility_closeup_pending=self.state.pending_facility_closeup is not None,
            )
            log_flow(
                self.logger,
                "route",
                "selected",
                image_id=image_id,
                route=route.value,
                markers=marker_ids,
            )
            stages["route"] = route.value
            if route is ImageRoute.OVERVIEW:
                stages["overview_registration"] = "aruco_4" if is_overview else "sift_reference"

            route_stage = FlowStage(self.logger, f"route_{route.value}", image_id=image_id)
            if route is ImageRoute.OVERVIEW:
                self._process_overview(image_id, image_path, image, markers)
            elif route is ImageRoute.FACILITY_CLOSEUP:
                target = self.state.consume_facility_closeup()
                if target is not None:
                    self._process_facility_closeup(image_id, image_path, image, target)
            else:
                self._process_low_alt(image_id, image_path, image)
            stages["route_processing_sec"] = route_stage.finish()
        except Exception as exc:
            route_stage = locals().get("route_stage")
            if isinstance(route_stage, FlowStage):
                route_stage.fail(exc)
            image_flow.fail(exc)
            raise
        else:
            image_flow.finish(route=stages.get("route"))
        finally:
            stages["total_sec"] = time.perf_counter() - image_started
            self.image_timings.append(stages)
            self._queue_trace_json(image_id, "99_stages", {"stages": dict(stages)})
            self._active_image_stages = None

    def _process_overview(self, image_id: str, image_path: Path, image, markers) -> None:
        started = time.perf_counter()
        overview_cfg = self.event_cfg.get("overview", {})
        update_policy = str(overview_cfg.get("update_policy", "first_valid"))
        reference_updated = self.state.map_state is None or update_policy == "latest"
        reference_created = self.state.map_state is None
        initial_fire_observation = not getattr(self, "_overview_fire_observed", False)
        feature_executor: ThreadPoolExecutor | None = None
        feature_future = None
        feature_stage: FlowStage | None = None
        candidate_overview = None
        overview_result = None
        overview_uxos: list[UxoObservation] = []
        overview_craters: list[Detection] = []
        try:
            if reference_updated:
                bev_stage = FlowStage(self.logger, "overview_homography_bev", image_id=image_id)
                candidate_overview, bev = self.overview_builder.build(
                    image_id=image_id,
                    image=image,
                    markers=markers,
                    out_dir=self.archive.warped_dir,
                    map_version=self.state.map_version + 1,
                )
                self._record_active_stage(
                    "bev_build_sec",
                    bev_stage.finish(
                        map_version=getattr(candidate_overview, "map_version", None),
                    ),
                )
                if candidate_overview is None or bev is None:
                    self.logger.warning("initial overview failed image_id=%s", image_id)
                    return
                # Global SIFT is CPU-heavy while YOLO inference is GPU-heavy.
                # Build both from the same immutable BEV and wait before the map
                # becomes authoritative.
                feature_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="map-sift")
                feature_stage = FlowStage(self.logger, "overview_map_sift", image_id=image_id)
                feature_future = feature_executor.submit(
                    self._build_map_features_timed,
                    bev,
                    candidate_overview.map_version,
                )
                image_homography = homography_result_from_overview(
                    candidate_overview,
                    tuple(image.shape[:2]),
                )
                detection_image = bev
                detection_map = candidate_overview
            elif self.overview_builder.is_overview(markers):
                image_homography = self.overview_builder.estimate_observation_homography(
                    markers,
                    tuple(image.shape[:2]),
                )
                if image_homography is None:
                    self.logger.warning("overview observation homography failed image_id=%s", image_id)
                    return
                detection_image = self.overview_builder.warp_observation_to_bev(image, image_homography)
                if detection_image is None:
                    self.logger.warning("overview observation BEV warp failed image_id=%s", image_id)
                    return
                self._save_overview_observation_debug(image_id, image_homography)

                assert self.state.map_state is not None
                detection_map = self.state.map_state
            else:
                assert self.state.map_state is not None
                recovery_stage = FlowStage(self.logger, "overview_sift_recovery", image_id=image_id)
                match, detection_image = recover_overview_bev(
                    image_id,
                    image,
                    self.map_feature_cache,
                    self.state.map_state,
                    self.overview_recovery_registrar,
                )
                self._record_active_stage(
                    "overview_sift_recovery_sec",
                    recovery_stage.finish(ok=detection_image is not None, reason=match.reason),
                )
                if detection_image is None:
                    self.logger.warning(
                        "overview SIFT recovery failed image_id=%s reason=%s debug=%s",
                        image_id,
                        match.reason,
                        match.debug,
                    )
                    return
                image_homography = homography_from_recovery(
                    match,
                    markers,
                    tuple(image.shape[:2]),
                )
                detection_map = self.state.map_state
                self._save_overview_observation_debug(image_id, image_homography)

            self._queue_trace_artifact(
                f"{image_id}:overview_bev",
                save_image,
                self._trace_path(image_id, "10_overview_bev"),
                detection_image,
            )

            self._queue_debug_artifact(
                f"{image_id}:overview_homography",
                draw_homography_debug,
                image,
                image_homography,
                self.archive.debug_dir / f"{image_id}_overview_homography.jpg",
            )

            fire_stage = FlowStage(self.logger, "overview_fire_classification", image_id=image_id)
            try:
                overview_result = self.overview_fire_classifier.predict(
                    detection_image,
                    image_path.name,
                    detection_map,
                )
            except Exception as exc:
                fire_stage.fail(exc)
                raise
            fire_stage.finish(
                complete=overview_result.complete,
                uncertain=overview_result.uncertain_zones,
            )
            for timing_name, elapsed in overview_result.timings.items():
                self._record_active_stage(timing_name, elapsed)
            self._queue_debug_artifact(
                f"{image_id}:overview_fire_classifications",
                draw_overview_fire_classifications,
                detection_image,
                overview_result,
                self.archive.debug_dir / f"{image_id}_overview_fire_classifications.jpg",
            )
            self._queue_trace_artifact(
                f"{image_id}:overview_fire_classifications",
                draw_overview_fire_classifications,
                detection_image,
                overview_result,
                self._trace_path(image_id, "20_overview_fire_predictions"),
            )
            for crop in overview_result.crops:
                self._queue_debug_artifact(
                    f"{image_id}:overview_fire_crop:{crop.zone}",
                    save_image,
                    self.archive.debug_dir / f"{image_id}_{crop.zone}_overview_fire_crop.jpg",
                    crop.image,
                )
                prediction = crop.classification
                label = prediction.label if prediction is not None else "no_result"
                confidence = prediction.confidence if prediction is not None else 0.0
                self._queue_trace_artifact(
                    f"{image_id}:overview_crop:{crop.zone}",
                    save_image,
                    self._trace_path(
                        image_id,
                        f"30_{crop.zone}_crop_{label}_{confidence:.3f}",
                    ),
                    crop.image,
                )
            self._save_overview_fire_debug(image_id, overview_result)
            damage_stage = FlowStage(self.logger, "overview_damage_classification", image_id=image_id)
            try:
                damage_result = self.overview_damage_classifier.predict_crops(
                    overview_result.crops,
                    image_path.name,
                    detection_map,
                )
            except Exception as exc:
                damage_stage.fail(exc)
                raise
            damage_stage.finish(uncertain=damage_result.uncertain_zones)
            for timing_name, elapsed in damage_result.timings.items():
                self._record_active_stage(timing_name, elapsed)
            self._queue_debug_artifact(
                f"{image_id}:overview_damage_classifications",
                draw_overview_damage_classifications,
                detection_image,
                overview_result,
                damage_result,
                self.archive.debug_dir / f"{image_id}_overview_damage_classifications.jpg",
            )
            self._queue_trace_artifact(
                f"{image_id}:overview_damage_classifications",
                draw_overview_damage_classifications,
                detection_image,
                overview_result,
                damage_result,
                self._trace_path(image_id, "21_overview_damage_predictions"),
            )
            self._queue_trace_json(
                image_id,
                "22_overview_predictions",
                {
                    "image_id": image_id,
                    "homography": image_homography.to_dict(),
                    "fire": overview_result.to_dict(),
                    "damage": damage_result.to_dict(),
                },
            )
            self._save_overview_damage_debug(image_id, damage_result)
            if initial_fire_observation and not overview_result.complete:
                self._save_map_trace(
                    image_id,
                    "90_final_map",
                    title="overview rejected: uncertain fire",
                )
                self.logger.warning(
                    "initial current overview rejected: uncertain fire zones=%s image_id=%s",
                    overview_result.uncertain_zones,
                    image_id,
                )
                return
            if feature_future is not None:
                candidate_cache, feature_elapsed = feature_future.result()
                if feature_stage is not None:
                    feature_stage.finish(
                        features=getattr(candidate_cache, "feature_count", 0),
                    )
                self._record_active_stage("map_sift_sec", feature_elapsed)
                if candidate_cache is None:
                    self.logger.warning(
                        "initial overview rejected: global SIFT cache failed image_id=%s",
                        image_id,
                    )
                    return
                self.map_feature_cache = candidate_cache
                assert candidate_overview is not None
                self.state.update_map(candidate_overview)
                self._map_bev_image = bev
                self._save_overview_debug(image_id, candidate_overview)

            overview_uxos, overview_craters = self._run_overview_hazards(
                image_id,
                image_path,
                detection_image,
                detection_map,
                image_homography,
            )
        finally:
            if feature_executor is not None:
                feature_executor.shutdown(wait=True)

        assert overview_result is not None
        facility_results = [*overview_result.detections, *damage_result.detections]
        state_stage = FlowStage(self.logger, "overview_state_merge", image_id=image_id)
        changed = self.state.update_overview_classifications(facility_results)
        changed |= self.state.begin_hazards_observation()
        changed |= self.state.update_uxos(overview_uxos)
        changed |= self.state.update_craters(overview_craters)
        self._overview_fire_observed = True
        if initial_fire_observation:
            changed |= FACILITY_CHANGED_JSONS
        if changed & CRATER_CHANGED_JSONS and self._refresh_report_if_changed(force=True):
            changed.add("report.json")
        state_stage.finish(changed=sorted(changed))
        self._save_map_trace(image_id, "90_final_map", title="overview state")
        # Queue scoring-critical deterministic JSON immediately. Gemini report
        # generation may take tens of seconds and must not delay these files.
        json_stage = FlowStage(self.logger, "json_update", image_id=image_id, files=sorted(changed))
        self.changed_sender.send_changed(changed)
        json_stage.finish(files=sorted(changed))
        self.timings["last_overview_time"] = time.perf_counter() - started
        mission_clock = getattr(self, "_mission_clock_started", None)
        if mission_clock is not None and "first_overview_elapsed_sec" not in self.timings:
            self.timings["first_overview_elapsed_sec"] = time.monotonic() - mission_clock
        self.logger.info(
            "overview processed image_id=%s reference_created=%s reference_map_version=%s map_features=%s reprojection_error=%s",
            image_id,
            reference_created,
            self.state.map_version,
            self.map_feature_cache.feature_count if self.map_feature_cache else 0,
            image_homography.reprojection_error,
        )
        if reference_updated and self.event_cfg.get("low_alt", {}).get("pending_reprocess_on_map_update", True):
            for pending in self.state.pop_pending_low_alt():
                self.logger.info("reprocess pending low-alt image=%s", pending)
                self.process_image(pending)

    def _run_overview_hazards(
        self,
        image_id: str,
        image_path: Path,
        detection_image,
        detection_map,
        image_homography,
    ) -> tuple[list[UxoObservation], list[Detection]]:
        crop, origin = self._overview_hazard_crop(detection_image, detection_map)
        stage = FlowStage(self.logger, "overview_hazards_inference", image_id=image_id)
        try:
            if hasattr(self.overview_hazards_detector, "predict_with_diagnostics"):
                raw_hazards, diagnostic_hazards = self.overview_hazards_detector.predict_with_diagnostics(
                    crop,
                    image_path.name,
                )
            else:
                raw_hazards = self.overview_hazards_detector.predict_raw(crop, image_path.name)
                diagnostic_hazards = list(raw_hazards)
        except Exception as exc:
            stage.fail(exc)
            raise

        raw_hazards = self._restore_overview_detection_coordinates(raw_hazards, origin)
        diagnostic_hazards = self._restore_overview_detection_coordinates(diagnostic_hazards, origin)
        self._record_active_stage(
            "overview_hazards_inference_sec",
            stage.finish(
                accepted_threshold=len(raw_hazards),
                diagnostic=len(diagnostic_hazards),
                crop_origin=origin,
                crop_shape=tuple(crop.shape[:2]),
            ),
        )

        scale = float(detection_map.scale_px_per_cm)
        marker_count = len(getattr(image_homography, "used_marker_ids", []))
        expected_count = max(len(getattr(self.overview_builder, "expected_aruco_ids", [])), 1)
        bev_geo = GeoMatchResult(
            ok=True,
            image_id=image_id,
            registration_source="overview_bev",
            h_low_to_world_cm=[
                [1.0 / scale, 0.0, 0.0],
                [0.0, 1.0 / scale, 0.0],
                [0.0, 0.0, 1.0],
            ],
            h_low_to_bev_px=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            inlier_count=max(marker_count, 1),
            inlier_ratio=min(marker_count / expected_count, 1.0),
            reprojection_error=getattr(image_homography, "reprojection_error", None),
            footprint_ok=True,
        )
        raw_uxos = [detection for detection in raw_hazards if detection.label in UXO_LABELS]
        raw_craters = [detection for detection in raw_hazards if detection.label in CRATER_SIZE_BY_LABEL]
        accepted_uxos, rejected_uxos = self._map_and_filter_uxos(image_id, raw_uxos, bev_geo)
        accepted_craters, rejected_craters = self._map_and_filter_craters(image_id, raw_craters, bev_geo)
        self._save_overview_hazards_trace(
            image_id,
            detection_image,
            bev_geo,
            diagnostic_hazards,
            raw_hazards,
            origin,
            tuple(crop.shape[:2]),
        )
        self.logger.info(
            "overview hazards image_id=%s accepted_uxo=%s rejected_uxo=%s accepted_crater=%s rejected_crater=%s",
            image_id,
            len(accepted_uxos),
            rejected_uxos,
            len(accepted_craters),
            rejected_craters,
        )
        return accepted_uxos, accepted_craters

    def _overview_hazard_crop(self, bev, detection_map):
        cfg = self.event_cfg.get("overview_hazards", {})
        if not bool(cfg.get("crop_to_rw_tw", True)):
            return bev, (0, 0)

        scale = float(detection_map.scale_px_per_cm)
        padding = max(float(cfg.get("crop_padding_cm", 0.0)), 0.0)
        points: list[tuple[float, float]] = []
        for zones in self.zone_mapper.zones.values():
            for name, polygon in zones.items():
                if name.startswith(("RW-", "TW-")):
                    points.extend(polygon)
        if not points:
            return bev, (0, 0)

        height, width = bev.shape[:2]
        x1 = max(int(math.floor((min(point[0] for point in points) - padding) * scale)), 0)
        y1 = max(int(math.floor((min(point[1] for point in points) - padding) * scale)), 0)
        x2 = min(int(math.ceil((max(point[0] for point in points) + padding) * scale)), width)
        y2 = min(int(math.ceil((max(point[1] for point in points) + padding) * scale)), height)
        if x2 <= x1 or y2 <= y1:
            return bev, (0, 0)
        return bev[y1:y2, x1:x2], (x1, y1)

    @staticmethod
    def _restore_overview_detection_coordinates(
        detections: list[RawDetection],
        origin: tuple[int, int],
    ) -> list[RawDetection]:
        offset_x, offset_y = origin
        restored: list[RawDetection] = []
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox_xyxy
            restored.append(
                RawDetection(
                    label=detection.label,
                    confidence=detection.confidence,
                    bbox_xyxy=(x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y),
                    metadata={
                        **detection.metadata,
                        "source": "overview_hazards",
                        "overview_crop_origin_xy": [offset_x, offset_y],
                    },
                )
            )
        return restored

    def _build_map_features_timed(self, bev, map_version: int):
        started = time.perf_counter()
        cache = self.map_feature_builder.build(bev, map_version)
        return cache, time.perf_counter() - started

    def _preload_reference_overview(self) -> None:
        overview_cfg = self.event_cfg.get("overview", {})
        if not bool(overview_cfg.get("preload_reference", False)):
            return
        raw_path = str(overview_cfg.get("reference_image", "")).strip()
        if not raw_path:
            raise ValueError("overview.reference_image is required when preload_reference is true")
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"overview reference image not found: {path}")

        reference_id = "0000_reference"
        preload_stage = FlowStage(self.logger, "reference_preload", image_id=reference_id, source=path.name)
        self._queue_trace_copy(reference_id, "00_raw", path)
        load_stage = FlowStage(self.logger, "reference_decode_preprocess", image_id=reference_id)
        try:
            image = self.preprocessor.process(load_image(path))
        except Exception as exc:
            load_stage.fail(exc)
            preload_stage.fail(exc)
            raise
        load_stage.finish()
        self._queue_trace_artifact(
            f"{reference_id}:preprocessed",
            save_image,
            self._trace_path(reference_id, "01_preprocessed"),
            image,
        )
        aruco_stage = FlowStage(self.logger, "reference_aruco", image_id=reference_id)
        markers = detect_expected_markers(
            image,
            self.aruco_estimator,
            self.overview_builder.expected_aruco_ids,
            minimum_expected=self.overview_builder.min_expected_markers,
        )
        aruco_stage.finish(markers=sorted(marker.marker_id for marker in markers))
        self._queue_trace_artifact(
            f"{reference_id}:aruco",
            draw_aruco_trace,
            image,
            markers,
            self._trace_path(reference_id, "02_aruco"),
        )
        if not self.overview_builder.is_overview(markers):
            raise RuntimeError(
                "permanent overview reference requires all expected ArUco markers: "
                f"path={path}, detected={sorted(marker.marker_id for marker in markers)}"
            )
        bev_stage = FlowStage(self.logger, "reference_homography_bev", image_id=reference_id)
        map_state, bev = self.overview_builder.build(
            image_id=f"preloaded_reference_{path.stem}",
            image=image,
            markers=markers,
            out_dir=self.archive.warped_dir,
            map_version=1,
        )
        bev_stage.finish()
        if map_state is None or bev is None:
            raise RuntimeError(f"failed to build permanent overview reference: {path}")
        self._queue_trace_artifact(
            f"{reference_id}:bev",
            save_image,
            self._trace_path(reference_id, "10_bev"),
            bev,
        )
        sift_stage = FlowStage(self.logger, "reference_sift", image_id=reference_id)
        features = self.map_feature_builder.build(bev, map_state.map_version)
        sift_stage.finish(features=getattr(features, "feature_count", 0))
        if features is None:
            raise RuntimeError(f"permanent overview reference has no SIFT features: {path}")
        self.state.update_map(map_state)
        self.map_feature_cache = features
        self._map_bev_image = bev
        self.timings["reference_preload_sec"] = preload_stage.finish(
            markers=sorted(marker.marker_id for marker in markers),
            features=features.feature_count,
        )
        self.timings["reference_image"] = str(path)
        self._queue_trace_json(
            reference_id,
            "20_reference_map",
            {
                "source": str(path),
                "map": map_state.to_dict(),
                "feature_count": features.feature_count,
            },
        )
        self._save_map_trace(reference_id, "90_final_map", title="preloaded reference")
        self._save_overview_debug(map_state.source_image_id, map_state)
        self.logger.info(
            "permanent overview reference loaded path=%s markers=%s features=%s time=%.3fs",
            path,
            sorted(marker.marker_id for marker in markers),
            features.feature_count,
            self.timings["reference_preload_sec"],
        )

    def _refresh_report(self) -> None:
        self._refresh_report_if_changed(force=True)

    def _refresh_report_if_changed(self, *, force: bool = False) -> bool:
        result = self.state.to_mission_result()
        facts = report_facts_for_result(result)
        previous = getattr(self, "_last_report_facts", None)
        if not force and facts == previous:
            return False
        coordinator = getattr(self, "report_coordinator", None)
        if coordinator is None:
            self.state.report_text = self.report_generator.generate(result, self.json_builder)
        else:
            summary, fallback = self.report_generator.prepare(result, self.json_builder)
            # Publish a valid deterministic report immediately. Gemini works on
            # the immutable snapshot and may replace it later without blocking
            # the next image.
            self.state.report_text = fallback
            self._report_version = getattr(self, "_report_version", 0) + 1
            self._latest_report_requested = self._report_version
            coordinator.submit(
                self._report_version,
                summary,
                result.mission_code,
                fallback,
            )
        self._last_report_facts = facts
        return True

    def _drain_report_results(self) -> int:
        coordinator = getattr(self, "report_coordinator", None)
        if coordinator is None:
            return 0
        applied = 0
        latest = getattr(self, "_latest_report_requested", 0)
        for result in coordinator.poll_results():
            if result.version != latest:
                self.logger.info(
                    "discarding stale Gemini report version=%s latest=%s",
                    result.version,
                    latest,
                )
                continue
            if result.report != self.state.report_text:
                self.state.report_text = result.report
                self.changed_sender.send_changed({"report.json"})
                applied += 1
            self.logger.info(
                "Gemini report completed version=%s applied=%s fallback_error=%s",
                result.version,
                bool(applied),
                bool(result.error),
            )
        return applied

    def _finalize_async_report(self) -> bool:
        coordinator = getattr(self, "report_coordinator", None)
        if coordinator is None:
            return True
        timeout = float(self.config.get("gemini", {}).get("async_flush_timeout_sec", 25.0))
        flushed = coordinator.flush(timeout)
        self._drain_report_results()
        coordinator.close(timeout_sec=0.2)
        self._drain_report_results()
        if not flushed:
            self.logger.warning(
                "Gemini report did not finish within %.1fs; validated template remains active",
                timeout,
            )
        return flushed

    def _process_low_alt(self, image_id: str, image_path: Path, image) -> None:
        started = time.perf_counter()
        if not self.state.has_valid_map() or self.state.map_state is None or self.map_feature_cache is None:
            self.state.add_pending_low_alt(image_path)
            self._save_low_alt_trace(
                image_id,
                image,
                None,
                [],
                [],
                outcome="pending_no_map",
                center_zone=None,
            )
            self.logger.warning("low-alt pending image_id=%s reason=no_valid_overview_map", image_id)
            return

        registration_stage = FlowStage(self.logger, "low_alt_registration", image_id=image_id)
        try:
            geo = self.registrar.estimate(image_id, image, self.map_feature_cache, self.state.map_state)
        except Exception as exc:
            registration_stage.fail(exc)
            raise
        self._record_active_stage(
            "registration_sec",
            registration_stage.finish(
                ok=geo.ok,
                reason=geo.reason,
                inliers=geo.inlier_count,
                reprojection_error=geo.reprojection_error,
            ),
        )
        if not geo.ok:
            self._save_low_alt_debug(image_id, geo, [], [], [], 0, 0)
            self._save_low_alt_trace(
                image_id,
                image,
                geo,
                [],
                [],
                outcome=f"geo_failed:{geo.reason}",
                center_zone=None,
            )
            self._save_map_trace(
                image_id,
                "90_final_map",
                geo=geo,
                source_image_shape=image.shape[:2],
                title=f"geo failed: {geo.reason}",
            )
            self.logger.warning("low-alt geo failed image_id=%s reason=%s", image_id, geo.reason)
            self.timings["last_low_alt_time"] = time.perf_counter() - started
            return

        position = self._image_center_position(image, geo)
        if position is None:
            self._save_low_alt_trace(
                image_id,
                image,
                geo,
                [],
                [],
                outcome="missing_world_transform",
                center_zone=None,
            )
            self.logger.warning("low-alt missing world transform image_id=%s", image_id)
            return
        world, zone = position
        if zone is not None and zone.startswith("FA-"):
            target = self.state.arm_facility_closeup(zone, world, image_id)
            self._save_facility_target_debug(image_id, geo, target)
            self._save_low_alt_trace(
                image_id,
                image,
                geo,
                [],
                [],
                outcome="facility_closeup_armed",
                center_zone=zone,
            )
            self._save_map_trace(
                image_id,
                "90_final_map",
                geo=geo,
                source_image_shape=image.shape[:2],
                title=f"facility target {zone}",
            )
            self.timings["last_low_alt_time"] = time.perf_counter() - started
            self.logger.info(
                "facility position confirmed image_id=%s zone=%s; next non-overview image is close-up",
                image_id,
                zone,
            )
            return
        if zone is None or not zone.startswith(("RW-", "TW-")):
            self._save_low_alt_debug(image_id, geo, [], [], [], 0, 0)
            self._save_low_alt_trace(
                image_id,
                image,
                geo,
                [],
                [],
                outcome="ignored_outside_hazard_zone",
                center_zone=zone,
            )
            self._save_map_trace(
                image_id,
                "90_final_map",
                geo=geo,
                source_image_shape=image.shape[:2],
                title=f"ignored center={zone}",
            )
            self.timings["last_low_alt_time"] = time.perf_counter() - started
            self.logger.info("low-alt ignored image_id=%s center_zone=%s", image_id, zone)
            return

        low_alt_mode = getattr(self, "low_alt_hazards_mode", "real")
        if low_alt_mode == "disabled":
            self._save_low_alt_debug(image_id, geo, [], [], [], 0, 0)
            self._save_low_alt_trace(
                image_id,
                image,
                geo,
                [],
                [],
                outcome="hazards_disabled",
                center_zone=zone,
            )
            self._save_map_trace(
                image_id,
                "90_final_map",
                geo=geo,
                source_image_shape=image.shape[:2],
                title=f"hazards disabled center={zone}",
            )
            self.timings["last_low_alt_time"] = time.perf_counter() - started
            self.logger.info(
                "low-alt registration only image_id=%s center_zone=%s reason=hazards_disabled",
                image_id,
                zone,
            )
            return

        inference_stage = FlowStage(self.logger, "low_alt_hazards_inference", image_id=image_id)
        if low_alt_mode == "dummy":
            h, w = image.shape[:2]
            half = max(12.0, min(h, w) * 0.04)
            bbox = (
                w / 2.0 - half,
                h / 2.0 - half,
                w / 2.0 + half,
                h / 2.0 + half,
            )
            dummy_cfg = self.event_cfg.get("dummy_low_alt_hazards", {})
            confidence = float(dummy_cfg.get("confidence", 0.99))
            raw_hazards = [
                RawDetection(
                    label=str(dummy_cfg.get("uxo_type", "missile")),
                    confidence=confidence,
                    bbox_xyxy=bbox,
                    metadata={"mode": "dummy", "source": "dummy_low_alt_hazards"},
                ),
                RawDetection(
                    label=str(dummy_cfg.get("crater_class", "crater_medium")),
                    confidence=confidence,
                    bbox_xyxy=bbox,
                    metadata={"mode": "dummy", "source": "dummy_low_alt_hazards"},
                ),
            ]
            diagnostic_hazards = list(raw_hazards)
            self.logger.warning(
                "[LIVE] DUMMY low-alt hazards image_id=%s zone=%s uxo=%s crater=%s",
                image_id,
                zone,
                raw_hazards[0].label,
                raw_hazards[1].label,
            )
        else:
            try:
                if hasattr(self.low_alt_hazards_detector, "predict_with_diagnostics"):
                    raw_hazards, diagnostic_hazards = self.low_alt_hazards_detector.predict_with_diagnostics(
                        image,
                        image_path.name,
                    )
                else:
                    raw_hazards = self.low_alt_hazards_detector.predict_raw(image, image_path.name)
                    diagnostic_hazards = list(raw_hazards)
            except Exception as exc:
                inference_stage.fail(exc)
                raise
        self._record_active_stage(
            "low_alt_hazards_inference_sec",
            inference_stage.finish(
                accepted_threshold=len(raw_hazards),
                diagnostic=len(diagnostic_hazards),
            ),
        )
        raw_uxos = [detection for detection in raw_hazards if detection.label in UXO_LABELS]
        raw_craters = [detection for detection in raw_hazards if detection.label in CRATER_SIZE_BY_LABEL]
        accepted_uxos, rejected_uxos = self._map_and_filter_uxos(image_id, raw_uxos, geo)
        accepted_craters, rejected_craters = self._map_and_filter_craters(image_id, raw_craters, geo)
        state_stage = FlowStage(self.logger, "low_alt_state_merge", image_id=image_id)
        changed = self.state.begin_low_alt_hazards_observation()
        changed |= self.state.update_uxos(accepted_uxos)
        changed |= self.state.update_craters(accepted_craters)
        if changed & CRATER_CHANGED_JSONS and self._refresh_report_if_changed(force=True):
            changed.add("report.json")
        state_stage.finish(changed=sorted(changed))
        json_stage = FlowStage(self.logger, "json_update", image_id=image_id, files=sorted(changed))
        self.changed_sender.send_changed(changed)
        json_stage.finish(files=sorted(changed))
        self._save_low_alt_debug(
            image_id,
            geo,
            raw_hazards,
            accepted_uxos,
            accepted_craters,
            rejected_uxos,
            rejected_craters,
        )
        self._save_low_alt_trace(
            image_id,
            image,
            geo,
            diagnostic_hazards,
            raw_hazards,
            outcome="hazards_processed",
            center_zone=zone,
        )
        self._save_map_trace(
            image_id,
            "90_final_map",
            geo=geo,
            source_image_shape=image.shape[:2],
            title=f"low-alt {zone}",
        )
        self.timings["last_low_alt_time"] = time.perf_counter() - started
        self.logger.info(
            "low-alt processed image_id=%s geo_ok=%s registration_source=%s "
            "accepted_uxo=%s rejected_uxo=%s accepted_crater=%s rejected_crater=%s",
            image_id,
            geo.ok,
            geo.registration_source,
            len(accepted_uxos),
            rejected_uxos,
            len(accepted_craters),
            rejected_craters,
        )

    def _image_center_position(
        self,
        image,
        geo: GeoMatchResult,
    ) -> tuple[tuple[float, float], str | None] | None:
        if geo.h_low_to_world_cm is None:
            return None
        h, w = image.shape[:2]
        center_world = transform_point(geo.h_low_to_world_cm, (w / 2.0, h / 2.0))
        return center_world, self.zone_mapper.point_to_zone(*center_world)

    def _process_facility_closeup(
        self,
        image_id: str,
        image_path: Path,
        image,
        target: FacilityCloseupTarget,
    ) -> None:
        inference_stage = FlowStage(self.logger, "facility_closeup_inference", image_id=image_id)
        try:
            result = self.facility_closeup_detector.predict(image, image_path.name, target)
        except Exception as exc:
            inference_stage.fail(exc)
            raise
        self._record_active_stage(
            "facility_inference_sec",
            inference_stage.finish(
                target=target.zone,
                buildings=len(result.building_candidates),
                diagnostic_buildings=len(result.building_diagnostic_candidates),
                classification=result.classification.label if result.classification else None,
            ),
        )
        for key, value in result.timings.items():
            self._record_active_stage(f"facility_{key}", value)
        self._queue_debug_artifact(
            f"{image_id}:facility_selection",
            draw_facility_closeup_selection,
            image,
            result,
            self.archive.debug_dir / f"{image_id}_facility_closeup_selection.jpg",
        )
        self._queue_trace_artifact(
            f"{image_id}:facility_selection",
            draw_facility_closeup_selection,
            image,
            result,
            self._trace_path(image_id, "20_facility_building_and_condition"),
        )
        if result.classification_crop is not None:
            self._queue_debug_artifact(
                f"{image_id}:facility_crop",
                save_image,
                self.archive.debug_dir / f"{image_id}_facility_closeup_crop.jpg",
                result.classification_crop,
            )
            label = result.classification.label if result.classification else "no_result"
            confidence = result.classification.confidence if result.classification else 0.0
            self._queue_trace_artifact(
                f"{image_id}:facility_crop",
                save_image,
                self._trace_path(
                    image_id,
                    f"30_facility_condition_crop_{label}_{confidence:.3f}",
                ),
                result.classification_crop,
            )
        changed: set[str] = set()
        det = result.final_detection
        state_stage = FlowStage(self.logger, "facility_state_merge", image_id=image_id)
        if det is not None and det.status == "destroy":
            if det.zone is None:
                self.logger.info("facility_closeup no zone resolved image_id=%s", image_id)
            else:
                changed |= self.state.apply_facility_closeup(det.zone, "destroy")
        state_stage.finish(changed=sorted(changed))
        if changed:
            json_stage = FlowStage(self.logger, "json_update", image_id=image_id, files=sorted(changed))
            self.changed_sender.send_changed(changed)
            json_stage.finish(files=sorted(changed))
        self._save_facility_closeup_debug(image_id, result)
        self._queue_trace_json(
            image_id,
            "21_facility_predictions",
            {"image_id": image_id, **result.to_dict()},
        )
        self._save_map_trace(image_id, "90_final_map", title=f"facility {target.zone}")
        self.logger.info(
            "facility_closeup processed image_id=%s target_zone=%s buildings=%s "
            "fallback=%s classification=%s changed=%s",
            image_id,
            target.zone,
            len(result.building_candidates),
            result.fallback_used,
            result.classification.label if result.classification else None,
            sorted(changed),
        )

    def _map_and_filter_uxos(
        self,
        image_id: str,
        raw_uxos: list[RawDetection],
        geo: GeoMatchResult,
    ) -> tuple[list[UxoObservation], int]:
        if not geo.ok or geo.h_low_to_world_cm is None or self.state.map_state is None:
            return [], len(raw_uxos)
        accepted: list[UxoObservation] = []
        rejected = 0
        for det in raw_uxos:
            x1, y1, x2, y2 = det.bbox_xyxy
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            world = transform_point(geo.h_low_to_world_cm, (cx, cy))
            zone = self.zone_mapper.point_to_zone(*world)
            if zone is None or not zone.startswith(("RW-", "TW-")):
                rejected += 1
                continue
            accepted.append(
                UxoObservation(
                    uxo_type=det.label,
                    confidence=det.confidence,
                    bbox_xyxy=det.bbox_xyxy,
                    center_low_xy=(float(cx), float(cy)),
                    center_world_cm=world,
                    zone=zone,
                    source_image=image_id,
                    map_version=self.state.map_version,
                    registration_source=(
                        f"dummy:{geo.registration_source}"
                        if det.metadata.get("mode") == "dummy"
                        else geo.registration_source
                    ),
                    inlier_count=geo.inlier_count,
                    inlier_ratio=geo.inlier_ratio,
                    reprojection_error=geo.reprojection_error,
                )
            )
        return accepted, rejected

    def _map_and_filter_craters(
        self,
        image_id: str,
        raw_craters: list[RawDetection],
        geo: GeoMatchResult,
    ) -> tuple[list[Detection], int]:
        if not geo.ok or geo.h_low_to_world_cm is None or self.state.map_state is None:
            return [], len(raw_craters)
        accepted: list[Detection] = []
        rejected = 0
        size_config = self.config.get("class_map", {}).get("crater", {}).get("size_by_area", {})
        for raw in raw_craters:
            size = CRATER_SIZE_BY_LABEL.get(raw.label)
            if size is None:
                rejected += 1
                continue
            x1, y1, x2, y2 = raw.bbox_xyxy
            center_low = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            center_world = transform_point(geo.h_low_to_world_cm, center_low)
            zone = self.zone_mapper.point_to_zone(*center_world)
            if zone is None or not zone.startswith(("RW-", "TW-")):
                rejected += 1
                continue
            metadata: dict[str, Any] = {
                "mode": raw.metadata.get("mode", "sahi"),
                "source": raw.metadata.get(
                    "source",
                    raw.metadata.get("task", "low_alt_hazards"),
                ),
                "source_class": raw.label,
                "size_source": "model_class",
                "map_version": self.state.map_version,
                "registration_source": geo.registration_source,
                "inlier_count": geo.inlier_count,
                "inlier_ratio": geo.inlier_ratio,
                "reprojection_error": geo.reprojection_error,
            }
            geometry = world_bbox_geometry_from_matrix(raw.bbox_xyxy, geo.h_low_to_world_cm)
            if geometry is not None:
                world_area, polygon = geometry
                geometry_size = crater_size_from_world_area(world_area, size_config)
                metadata.update(
                    {
                        "bbox_world_area_cm2": world_area,
                        "bbox_world_polygon_cm": polygon,
                        "bbox_geometry_size_estimate": geometry_size,
                        "size_geometry_agrees": size == geometry_size,
                    }
                )
            accepted.append(
                Detection(
                    task="crater",
                    label="crater",
                    confidence=raw.confidence,
                    bbox_xyxy=raw.bbox_xyxy,
                    center_px=(float(center_low[0]), float(center_low[1])),
                    center_world=center_world,
                    zone=zone,
                    size=size,
                    status=None,
                    image_name=image_id,
                    metadata=metadata,
                )
            )
        return accepted, rejected

    def _collect_once(self, source: str, max_images: int, latest_only: bool) -> list[Path]:
        local_inbox = Path(self.config["paths"]["local_inbox"])
        if source == "adb":
            receiver = ADBDroneReceiver(
                shell_path=self.config.get("adb", {}).get("shell_path", "/sdcard/DCIM/DJI Album"),
                local_inbox=local_inbox,
                poll_sec=float(self.config.get("adb", {}).get("poll_sec", 3)),
                ignore_existing_on_start=bool(self.config.get("adb", {}).get("ignore_existing_on_start", True)),
            )
            images = receiver.poll_new_images()
            if not images:
                try:
                    images = [receiver.wait_for_new_image(timeout_sec=15)]
                except Exception as exc:
                    self.logger.warning("ADB image wait failed: %s", exc)
                    images = []
        else:
            source_obj = LocalImageSource(local_inbox)
            if latest_only:
                latest = source_obj.get_latest_image()
                images = [latest] if latest else []
            else:
                images = source_obj.get_unprocessed_images()
        if max_images > 0:
            images = images[:max_images]
        return [path for path in images if path is not None]

    def _watch(
        self,
        source: str,
        max_images: int,
        latest_only: bool,
        poll_sec: float,
        prepared_source=None,
        processing_deadline: float | None = None,
    ) -> None:
        if source == "local":
            if latest_only:
                self.logger.warning("latest_only is ignored in watch mode so incoming images are not dropped")
            watcher_cfg = self.event_cfg.get("watcher", {})
            watcher = prepared_source or DirectoryImageWatcher(
                directory=Path(self.config["paths"]["local_inbox"]),
                stable_polls=int(watcher_cfg.get("stable_polls", 2)),
                ignore_existing_on_start=bool(watcher_cfg.get("ignore_existing_on_start", True)),
                logger=self.logger,
            )
            service = ImageWatchService(
                watcher=watcher,
                poll_sec=poll_sec,
                queue_size=int(watcher_cfg.get("queue_size", 0)),
                status_interval_sec=float(watcher_cfg.get("status_interval_sec", 10.0)),
                logger=self.logger,
            )
            stop_event = threading.Event()
            deadline_timer = None
            if processing_deadline is not None:
                remaining = max(processing_deadline - time.monotonic(), 0.0)
                deadline_timer = threading.Timer(remaining, stop_event.set)
                deadline_timer.daemon = True
                deadline_timer.start()
            try:
                stats = service.run(
                    self._dispatch_image,
                    max_images=max_images,
                    stop_event=stop_event,
                    idle_handler=self._drain_report_results,
                )
            finally:
                if deadline_timer is not None:
                    deadline_timer.cancel()
            self.logger.info(
                "local image watch stopped discovered=%s processed=%s failed=%s",
                stats.discovered,
                stats.processed,
                stats.failed,
            )
            return

        processed = 0
        receiver = prepared_source
        if source == "adb":
            receiver = receiver or ADBDroneReceiver(
                shell_path=self.config.get("adb", {}).get("shell_path", "/sdcard/DCIM/DJI Album"),
                local_inbox=Path(self.config["paths"]["local_inbox"]),
                poll_sec=float(self.config.get("adb", {}).get("poll_sec", 3)),
                ignore_existing_on_start=bool(self.config.get("adb", {}).get("ignore_existing_on_start", True)),
            )
        while (
            (max_images <= 0 or processed < max_images)
            and (processing_deadline is None or time.monotonic() < processing_deadline)
        ):
            self._drain_report_results()
            if source == "adb" and receiver is not None:
                images = receiver.poll_new_images()
            else:
                images = []
            for path in images:
                self._dispatch_image(path)
                processed += 1
                if max_images > 0 and processed >= max_images:
                    return
            time.sleep(poll_sec)

    def _save_overview_debug(self, image_id: str, overview) -> None:
        if not getattr(self, "save_debug_images", False):
            return
        atomic_write_json(
            self.archive.debug_dir / f"{image_id}_overview.json",
            {
                "image_id": image_id,
                "overview": overview.to_dict(),
                "global_map_feature_count": self.map_feature_cache.feature_count if self.map_feature_cache else 0,
            },
        )

    def _save_low_alt_debug(
        self,
        image_id: str,
        geo: GeoMatchResult,
        raw_hazards: list[RawDetection],
        accepted_uxos: list[UxoObservation],
        accepted_craters: list[Detection],
        rejected_uxos: int,
        rejected_craters: int,
    ) -> None:
        if not getattr(self, "save_debug_images", False):
            return
        atomic_write_json(
            self.archive.debug_dir / f"{image_id}_low_alt.json",
            {
                "image_id": image_id,
                "geo": geo.to_dict(),
                "raw_hazard_count": len(raw_hazards),
                "raw_uxo_count": sum(detection.label in UXO_LABELS for detection in raw_hazards),
                "raw_crater_count": sum(detection.label in CRATER_SIZE_BY_LABEL for detection in raw_hazards),
                "accepted_uxo_count": len(accepted_uxos),
                "accepted_crater_count": len(accepted_craters),
                "rejected_uxo_count": rejected_uxos,
                "rejected_crater_count": rejected_craters,
                "accepted_uxos": [observation.to_dict() for observation in accepted_uxos],
                "accepted_craters": [detection.to_dict() for detection in accepted_craters],
            },
        )

    def _save_facility_target_debug(
        self,
        image_id: str,
        geo: GeoMatchResult,
        target: FacilityCloseupTarget,
    ) -> None:
        if not getattr(self, "save_debug_images", False):
            return
        atomic_write_json(
            self.archive.debug_dir / f"{image_id}_facility_target.json",
            {"image_id": image_id, "geo": geo.to_dict(), "target": target.to_dict()},
        )

    def _save_overview_observation_debug(self, image_id: str, homography) -> None:
        if not getattr(self, "save_debug_images", False):
            return
        atomic_write_json(
            self.archive.debug_dir / f"{image_id}_overview_observation.json",
            {
                "image_id": image_id,
                "reference_map_source_image_id": (
                    self.state.map_state.source_image_id if self.state.map_state is not None else None
                ),
                "reference_map_version": self.state.map_version,
                "observation_homography": homography.to_dict(),
            },
        )

    def _save_overview_fire_debug(self, image_id: str, result) -> None:
        if not getattr(self, "save_debug_images", False):
            return
        atomic_write_json(
            self.archive.debug_dir / f"{image_id}_overview_fire.json",
            {"image_id": image_id, **result.to_dict()},
        )

    def _save_overview_damage_debug(self, image_id: str, result) -> None:
        if not getattr(self, "save_debug_images", False):
            return
        atomic_write_json(
            self.archive.debug_dir / f"{image_id}_overview_damage.json",
            {"image_id": image_id, **result.to_dict()},
        )

    def _save_facility_closeup_debug(
        self,
        image_id: str,
        result,
    ) -> None:
        if not getattr(self, "save_debug_images", False):
            return
        atomic_write_json(
            self.archive.debug_dir / f"{image_id}_facility_closeup.json",
            {
                "image_id": image_id,
                **result.to_dict(),
            },
        )

    def _queue_bev_image(self, path: Path, image) -> None:
        self.artifact_writer.submit(f"bev:{path.name}", save_image, path, image)

    def _trace_path(self, image_id: str, step: str, suffix: str = ".jpg") -> Path:
        safe_step = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in step)
        trace_dir = getattr(getattr(self, "archive", None), "trace_dir", Path("unused_trace"))
        return trace_dir / f"{image_id}_{safe_step}{suffix}"

    def _queue_trace_copy(self, image_id: str, step: str, source: Path) -> None:
        if not getattr(self, "save_run_trace", False):
            return
        suffix = source.suffix.lower() or ".bin"
        destination = self._trace_path(image_id, step, suffix)
        writer = getattr(self, "artifact_writer", None)
        if writer is None:
            import shutil

            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        else:
            writer.submit_copy(source, destination)

    def _queue_trace_artifact(self, name: str, callback, *args) -> None:
        if not getattr(self, "save_run_trace", False):
            return
        writer = getattr(self, "artifact_writer", None)
        if writer is None:
            callback(*args)
        else:
            writer.submit(f"trace:{name}", callback, *args)

    def _queue_trace_json(self, image_id: str, step: str, data: dict[str, Any]) -> None:
        if not getattr(self, "save_run_trace", False):
            return
        path = self._trace_path(image_id, step, ".json")
        self._queue_trace_artifact(
            f"{image_id}:{step}:json",
            atomic_write_json,
            path,
            deepcopy(data),
        )

    @staticmethod
    def _raw_detection_key(detection: RawDetection) -> tuple[Any, ...]:
        return (
            detection.label,
            round(float(detection.confidence), 6),
            tuple(round(float(value), 3) for value in detection.bbox_xyxy),
        )

    def _low_alt_trace_records(
        self,
        diagnostic_detections: list[RawDetection],
        threshold_accepted: list[RawDetection],
        geo: GeoMatchResult | None,
    ) -> list[dict[str, Any]]:
        accepted_keys = {
            self._raw_detection_key(detection) for detection in threshold_accepted
        }
        records: list[dict[str, Any]] = []
        for detection in diagnostic_detections:
            x1, y1, x2, y2 = detection.bbox_xyxy
            center_low = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            world = None
            zone = None
            if geo is not None and geo.h_low_to_world_cm is not None:
                world = transform_point(geo.h_low_to_world_cm, center_low)
                zone = self.zone_mapper.point_to_zone(*world)
            threshold_passed = self._raw_detection_key(detection) in accepted_keys
            if not threshold_passed:
                decision = "below_threshold"
            elif zone is None or not zone.startswith(("RW-", "TW-")):
                decision = "zone_rejected"
            else:
                decision = "mapped"
            records.append(
                {
                    **detection.to_dict(),
                    "center_low_xy": center_low,
                    "center_world_cm": world,
                    "zone": zone,
                    "threshold_passed": threshold_passed,
                    "decision": decision,
                }
            )
        return records

    def _save_low_alt_trace(
        self,
        image_id: str,
        image,
        geo: GeoMatchResult | None,
        diagnostic_detections: list[RawDetection],
        threshold_accepted: list[RawDetection],
        *,
        outcome: str,
        center_zone: str | None,
    ) -> None:
        if not getattr(self, "save_run_trace", False):
            return
        records = self._low_alt_trace_records(
            diagnostic_detections,
            threshold_accepted,
            geo,
        )
        header = (
            f"{outcome} center={center_zone or '?'} "
            f"geo={'ok' if geo is not None and geo.ok else 'failed'}"
        )
        self._queue_trace_artifact(
            f"{image_id}:low_alt_predictions",
            draw_low_alt_trace,
            image,
            records,
            header,
            self._trace_path(image_id, "20_low_alt_predictions"),
        )
        detector = getattr(self, "low_alt_hazards_detector", None)
        engine = getattr(detector, "engine", None)
        diagnostic_floor = None
        if engine is not None and hasattr(engine, "model_confidence_floor"):
            diagnostic_floor = engine.model_confidence_floor()
        self._queue_trace_json(
            image_id,
            "21_low_alt_predictions",
            {
                "image_id": image_id,
                "outcome": outcome,
                "center_zone": center_zone,
                "geo": geo.to_dict() if geo is not None else None,
                "thresholds": {
                    "default": getattr(detector, "conf", None),
                    "classes": getattr(detector, "class_thresholds", {}),
                    "diagnostic_floor": diagnostic_floor,
                },
                "detections": records,
            },
        )

    def _save_overview_hazards_trace(
        self,
        image_id: str,
        image,
        geo: GeoMatchResult,
        diagnostic_detections: list[RawDetection],
        threshold_accepted: list[RawDetection],
        crop_origin: tuple[int, int],
        crop_shape: tuple[int, int],
    ) -> None:
        if not getattr(self, "save_run_trace", False):
            return
        records = self._low_alt_trace_records(
            diagnostic_detections,
            threshold_accepted,
            geo,
        )
        header = f"overview hazards crop={crop_origin} shape={crop_shape}"
        self._queue_trace_artifact(
            f"{image_id}:overview_hazards_predictions",
            draw_low_alt_trace,
            image,
            records,
            header,
            self._trace_path(image_id, "23_overview_hazards_predictions"),
        )
        detector = getattr(self, "overview_hazards_detector", None)
        engine = getattr(detector, "engine", None)
        diagnostic_floor = None
        if engine is not None and hasattr(engine, "model_confidence_floor"):
            diagnostic_floor = engine.model_confidence_floor()
        self._queue_trace_json(
            image_id,
            "24_overview_hazards_predictions",
            {
                "image_id": image_id,
                "crop_origin_xy": crop_origin,
                "crop_shape_hw": crop_shape,
                "geo": geo.to_dict(),
                "thresholds": {
                    "default": getattr(detector, "conf", None),
                    "classes": getattr(detector, "class_thresholds", {}),
                    "diagnostic_floor": diagnostic_floor,
                },
                "detections": records,
            },
        )

    def _save_map_trace(
        self,
        image_id: str,
        step: str,
        *,
        geo: GeoMatchResult | None = None,
        source_image_shape: tuple[int, int] | None = None,
        title: str = "",
    ) -> None:
        if not getattr(self, "save_run_trace", False):
            return
        bev = getattr(self, "_map_bev_image", None)
        if bev is None:
            return
        self._queue_trace_artifact(
            f"{image_id}:map_state",
            draw_mission_map_trace,
            bev,
            self.zone_mapper,
            deepcopy(self.state),
            self._trace_path(image_id, step),
            deepcopy(geo),
            source_image_shape,
            title,
        )

    def _queue_debug_artifact(self, name: str, callback, *args) -> None:
        if not getattr(self, "save_debug_images", False):
            return
        writer = getattr(self, "artifact_writer", None)
        if writer is None:
            callback(*args)
        else:
            writer.submit(name, callback, *args)

    def _record_active_stage(self, key: str, value: float) -> None:
        stages = getattr(self, "_active_image_stages", None)
        if isinstance(stages, dict):
            stages[key] = float(value)

    def _make_image_id(self, path: Path) -> str:
        safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in path.stem)
        return f"{timestamp_for_path()}_{self.processed_count + 1:04d}_{safe_stem}"

    def _make_overview_fire_classifier(self) -> OverviewFireClassifier:
        return make_overview_fire_classifier(self.config, self.logger)

    def _make_overview_damage_classifier(self) -> OverviewDamageClassifier:
        return make_overview_damage_classifier(self.config, self.logger)

    def _make_overview_hazards_detector(self) -> SahiOverviewHazardsDetector:
        return make_overview_hazards_detector(self.config, self.logger)

    def _make_facility_closeup_detector(self) -> FacilityCloseupDetector:
        return make_facility_closeup_detector(self.config, self.logger)

    def _make_low_alt_hazards_detector(self) -> SahiLowAltHazardsDetector:
        return make_low_alt_hazards_detector(self.config, self.logger)
