"""Mission pipeline orchestrator."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

from bda_pipeline.analysis.result_aggregator import ResultAggregator
from bda_pipeline.analysis.runway_analyzer import RunwayAnalyzer
from bda_pipeline.core.config_loader import ensure_directories, load_all_configs
from bda_pipeline.core.execution_settings import ExecutionSettings
from bda_pipeline.core.logging_utils import FlowStage, log_flow, log_operator, setup_logging
from bda_pipeline.core.models import MissionResult
from bda_pipeline.core.runtime_preflight import assert_operational_ready
from bda_pipeline.io.dashboard_client import DashboardClient, resolve_dashboard_json_url
from bda_pipeline.io.drone_receiver import ADBDroneReceiver
from bda_pipeline.io.file_archive import RunArchive
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.io.local_image_source import LocalImageSource
from bda_pipeline.pipeline.event_pipeline import EventMissionPipeline
from bda_pipeline.reporting.json_builder import JSON_FILENAMES, MissionJsonBuilder
from bda_pipeline.reporting.report_service import MissionReportGenerator
from bda_pipeline.reporting.schema_validator import SchemaValidator
from bda_pipeline.vision.aruco_homography import ArucoHomographyEstimator
from bda_pipeline.vision.debug_draw import draw_detections, draw_homography_debug
from bda_pipeline.vision.preprocess import create_synthetic_field_image, load_image
from bda_pipeline.vision.zone_mapper import ZoneMapper


STATES = [
    "IDLE",
    "START_JSON_CREATED",
    "WAITING_IMAGE",
    "IMAGE_RECEIVED",
    "HOMOGRAPHY_READY",
    "DETECTION_DONE",
    "ANALYSIS_DONE",
    "REPORT_DONE",
    "JSON_WRITTEN",
    "JSON_VALIDATED",
    "SENT",
    "DONE",
    "ERROR",
]


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        return


def _state(logger: logging.Logger, name: str) -> None:
    log_flow(logger, name.lower(), "done")


def _collect_images(config: dict[str, Any], source: str, max_images: int, latest_only: bool, logger: logging.Logger) -> list[Path]:
    local_inbox = Path(config["paths"]["local_inbox"])
    if source == "adb":
        receiver = ADBDroneReceiver(
            shell_path=config.get("adb", {}).get("shell_path", "/sdcard/DCIM/DJI Album"),
            local_inbox=local_inbox,
            poll_sec=float(config.get("adb", {}).get("poll_sec", 3)),
            ignore_existing_on_start=bool(config.get("adb", {}).get("ignore_existing_on_start", True)),
        )
        logger.info("waiting for ADB image source")
        images = receiver.poll_new_images()
        if not images:
            images = [receiver.wait_for_new_image(timeout_sec=15)]
    else:
        source_obj = LocalImageSource(local_inbox)
        images = source_obj.get_unprocessed_images()
        if latest_only:
            latest = source_obj.get_latest_image()
            images = [latest] if latest else []
    images = images[:max_images] if max_images > 0 else images
    return [p for p in images if p is not None]


def run_pipeline(args: argparse.Namespace) -> int:
    _load_dotenv()
    config = load_all_configs(args.config)
    ensure_directories(config)

    if args.allow_dummy_models:
        config.setdefault("pipeline", {})["dummy_if_model_missing"] = True

    if args.mission_code:
        config["mission"]["mission_code"] = args.mission_code

    mode_override = None
    if args.event_mode is True:
        mode_override = "event"
    elif args.event_mode is False:
        mode_override = "batch"
    settings = ExecutionSettings.from_config(config).with_overrides(
        mode=mode_override,
        source=args.source,
        watch=args.watch,
        send=args.send,
        max_images=args.max_images,
        latest_only=args.latest_only,
        poll_sec=args.poll_sec,
        skip_gemini=args.skip_gemini,
        skip_validation=args.skip_validation,
        debug=args.debug,
    )
    if settings.debug:
        config.setdefault("pipeline", {})["save_debug_images"] = True
    if settings.send and config.get("pipeline", {}).get("dummy_if_model_missing", False):
        raise ValueError("dummy model mode is forbidden when server sending is enabled")
    if settings.send and not settings.event_mode:
        raise ValueError("real server sending requires event mode for the staged 180-second mission")
    if settings.send and not settings.watch:
        raise ValueError("real server sending requires watch mode so every new mission image is processed")
    if settings.send and settings.skip_validation:
        raise ValueError("JSON schema validation cannot be disabled when server sending is enabled")
    if settings.send:
        if settings.source == "local":
            isolate_round = bool(
                config.get("event_pipeline", {})
                .get("watcher", {})
                .get("ignore_existing_on_start", True)
            )
        else:
            isolate_round = bool(config.get("adb", {}).get("ignore_existing_on_start", True))
        if not isolate_round:
            raise ValueError("real server sending requires ignore_existing_on_start=true")

    mission_code = config["mission"]["mission_code"]
    dry_run = not settings.send
    outbox = Path(config["paths"]["ai_outbox"])
    archive = RunArchive(Path(config["paths"]["runs"]), run_id=args.run_id)
    logger = setup_logging(
        archive.logs_dir / "pipeline.log",
        debug=settings.debug,
        concise_console=args.concise_console,
    )
    log_operator(logger, "[PREP] mission runtime preparation started")
    run_stage = FlowStage(
        logger,
        "mission_run",
        mode=settings.mode,
        source=settings.source,
        send=settings.send,
    )
    logger.info(
        "execution mode=%s source=%s watch=%s send=%s max_images=%s",
        settings.mode,
        settings.source,
        settings.watch,
        settings.send,
        settings.max_images,
    )
    log_flow(
        logger,
        "run_start",
        "done",
        mode=settings.mode,
        source=settings.source,
        watch=settings.watch,
        send=settings.send,
        archive=archive.root,
    )
    if not settings.event_mode:
        logger.warning(
            "batch mode is schema/offline smoke only; staged overview/low-alt state policy requires event mode"
        )
    _state(logger, "IDLE")

    if settings.send:
        preflight_stage = FlowStage(logger, "operational_preflight")
        try:
            preflight = assert_operational_ready(
                config,
                require_gemini=(
                    bool(config.get("gemini", {}).get("enabled", False))
                    and not settings.skip_gemini
                ),
            )
        except Exception as exc:
            preflight_stage.fail(exc)
            run_stage.fail(exc)
            raise
        preflight_stage.finish(checks=len(preflight.checks))
        logger.info("competition preflight passed checks=%s", ",".join(preflight.checks))
        log_operator(logger, "[PREP] preflight passed | checks=%s", len(preflight.checks))

    if settings.event_mode:
        try:
            pipeline = EventMissionPipeline(
                config=config,
                archive=archive,
                logger=logger,
                dry_run=dry_run,
                skip_validation=settings.skip_validation,
                skip_gemini=settings.skip_gemini,
            )
            exit_code = pipeline.run(
                source=settings.source,
                max_images=settings.max_images,
                latest_only=settings.latest_only,
                watch=settings.watch,
                poll_sec=settings.poll_sec,
                start_already_sent=args.start_already_sent,
                mission_clock_started=args.start_sent_monotonic,
            )
        except Exception as exc:
            run_stage.fail(exc)
            raise
        run_stage.finish(exit_code=exit_code, archive=archive.root)
        return exit_code

    timings: dict[str, float] = {}
    total_start = time.perf_counter()
    zone_mapper = ZoneMapper(
        config["field_map"],
        nearest_zone_max_distance_cm=config.get("zone_mapping", {}).get("nearest_zone_max_distance_cm"),
    )
    json_builder = MissionJsonBuilder(
        zone_mapper,
        config.get("class_map", {}),
        config.get("wire_format", {}),
    )
    validator = SchemaValidator(Path(config.get("schema_dir", "configs/schemas")))

    start_stage = FlowStage(logger, "start_json")
    start_payload = {"mission_code": mission_code}
    start_path = atomic_write_json(outbox / "start.json", start_payload)
    archive.copy_json(start_path)
    timings["start_json_time"] = start_stage.finish(path=start_path)
    _state(logger, "START_JSON_CREATED")

    if not settings.skip_validation:
        validator.validate_file(start_path)

    server_cfg = config["server"]
    dashboard = DashboardClient(
        url=resolve_dashboard_json_url(server_cfg["dashboard_json_url"], mission_code),
        timeout_sec=int(server_cfg.get("timeout_sec", 10)),
        retry_count=int(server_cfg.get("retry_count", 3)),
        retry_sleep_sec=float(server_cfg.get("retry_sleep_sec", 1)),
        multipart_field=str(server_cfg.get("multipart_field", "file")),
        dry_run=dry_run,
        sent_dir=Path(config["paths"]["sent"]),
        failed_dir=Path(config["paths"]["failed"]),
        logger=logger,
    )
    if settings.send:
        dashboard.send_json_file(start_path)

    _state(logger, "WAITING_IMAGE")
    image_stage = FlowStage(logger, "image_collection", source=settings.source)
    try:
        images = _collect_images(
            config,
            source=settings.source,
            max_images=settings.max_images,
            latest_only=settings.latest_only,
            logger=logger,
        )
    except Exception as exc:
        logger.warning("image collection failed; using synthetic image: %s", exc)
        images = []
    timings["image_wait_time"] = image_stage.finish(count=len(images))

    synthetic = False
    if not images and not args.allow_dummy_models:
        raise RuntimeError("no input images found; synthetic input is allowed only by the dry-run entrypoint")
    if not images:
        synthetic = True
        logger.warning("no input images found; using explicit dry-run synthetic image")
    _state(logger, "IMAGE_RECEIVED")

    # Batch mode is intentionally limited to JSON/schema smoke tests. Operational
    # overview classification requires the event-mode ArUco -> BEV -> six-ROI flow.
    detectors: tuple[Any, ...] = ()
    homography_cfg = config.get("homography", {})
    overview_cfg = config.get("event_pipeline", {}).get("overview", {})
    estimator = ArucoHomographyEstimator(
        field_map=config["field_map"],
        dictionary_name=homography_cfg.get("aruco_dictionary", "DICT_4X4_50"),
        min_markers=int(homography_cfg.get("min_markers", 4)),
        cache_file=Path(homography_cfg.get("cache_file", "data/archive/homography_cache.json")),
        allow_manual_fallback=bool(homography_cfg.get("allow_manual_fallback", True)),
        use_marker_corners=bool(overview_cfg.get("use_marker_corners", True)),
        logger=logger,
    )

    all_craters = []
    all_facilities = []
    all_uxos = []
    warnings: list[str] = []

    process_items = [None] if synthetic else images
    homography_time = 0.0
    detection_time = 0.0
    for item in process_items:
        image_name = "synthetic_field.png" if item is None else item.name
        item_stage = FlowStage(logger, "batch_image", image_id=image_name)
        image = create_synthetic_field_image() if item is None else load_image(item)
        if item is not None:
            archive.copy_input(item)

        homography_stage = FlowStage(logger, "homography", image_id=image_name)
        homography = estimator.estimate(image)
        homography_elapsed = homography_stage.finish(
            markers=homography.used_marker_ids,
            reprojection_error=homography.reprojection_error,
        )
        homography_time += homography_elapsed
        warnings.extend(homography.warnings)
        _state(logger, "HOMOGRAPHY_READY")
        if config["pipeline"].get("save_debug_images", True):
            draw_homography_debug(image, homography, archive.debug_dir / f"{image_name}_homography.jpg")

        detection_stage = FlowStage(logger, "detection", image_id=image_name)
        image_detections = []
        for detector in detectors:
            image_detections.extend(detector.predict(image, image_name, homography, zone_mapper))
        detection_time += detection_stage.finish(count=len(image_detections))
        all_craters.extend([d for d in image_detections if d.task == "crater"])
        all_facilities.extend([d for d in image_detections if d.task == "facility"])
        all_uxos.extend([d for d in image_detections if d.task == "uxo"])
        if config["pipeline"].get("save_debug_images", True):
            draw_detections(image, image_detections, archive.debug_dir / f"{image_name}_detections.jpg")
        item_stage.finish(detections=len(image_detections))

    timings["homography_time"] = homography_time
    timings["detection_time"] = detection_time
    _state(logger, "DETECTION_DONE")

    analysis_stage = FlowStage(logger, "analysis")
    result = ResultAggregator().build_result(mission_code, all_craters, all_facilities, all_uxos, warnings)
    result.runway_available_length_m = RunwayAnalyzer(zone_mapper).available_length_m(result.craters)
    timings["analysis_time"] = analysis_stage.finish(
        craters=len(result.craters),
        facilities=len(result.facilities),
        uxos=len(result.uxos),
    )
    _state(logger, "ANALYSIS_DONE")

    report_stage = FlowStage(logger, "report")
    result.report_text = MissionReportGenerator(
        config,
        skip_gemini=settings.skip_gemini,
        logger=logger,
    ).generate(result, json_builder)
    timings["gemini_report_time"] = report_stage.finish()
    _state(logger, "REPORT_DONE")

    write_stage = FlowStage(logger, "json_write")
    json_paths = json_builder.write_all(result, outbox)
    for path in json_paths:
        archive.copy_json(path)
    timings["json_write_time"] = write_stage.finish(count=len(json_paths))
    _state(logger, "JSON_WRITTEN")

    if not settings.skip_validation:
        validation_stage = FlowStage(logger, "json_validation")
        validator.validate_files(json_paths)
        validation_stage.finish(count=len(json_paths))
        _state(logger, "JSON_VALIDATED")

    send_stage = FlowStage(logger, "json_send", enabled=settings.send)
    send_paths = [outbox / name for name in JSON_FILENAMES]
    dashboard.send_json_files(send_paths if settings.send else [])
    timings["send_time"] = send_stage.finish(count=len(send_paths) if settings.send else 0)
    if settings.send:
        _state(logger, "SENT")

    timings["total_time"] = time.perf_counter() - total_start
    result.timings = timings
    archive.save_json("mission_result.json", result.to_dict())
    archive.save_json("timings.json", timings)
    logger.info("JSON files: %s", ", ".join(p.name for p in json_paths))
    logger.info("run archive: %s", archive.root)
    logger.info("total time %.3fs", timings["total_time"])
    _state(logger, "DONE")
    run_stage.finish(exit_code=0, archive=archive.root)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the BDA mission pipeline.")
    parser.add_argument("--mission-code", required=False)
    parser.add_argument("--source", choices=["local", "adb"], default=None)
    parser.add_argument("--config", default="configs/mission.yaml")
    send_group = parser.add_mutually_exclusive_group()
    send_group.add_argument("--send", dest="send", action="store_true", default=None, help="Override YAML and send JSON files.")
    send_group.add_argument("--dry-run", dest="send", action="store_false", help="Override YAML and disable network sends.")
    parser.add_argument("--max-images", type=int, default=None)
    latest_group = parser.add_mutually_exclusive_group()
    latest_group.add_argument("--latest-only", dest="latest_only", action="store_true", default=None)
    latest_group.add_argument("--all-images", dest="latest_only", action="store_false")
    gemini_group = parser.add_mutually_exclusive_group()
    gemini_group.add_argument("--skip-gemini", dest="skip_gemini", action="store_true", default=None)
    gemini_group.add_argument("--use-gemini", dest="skip_gemini", action="store_false")
    validation_group = parser.add_mutually_exclusive_group()
    validation_group.add_argument("--skip-validation", dest="skip_validation", action="store_true", default=None)
    validation_group.add_argument("--validate", dest="skip_validation", action="store_false")
    parser.add_argument("--debug", action="store_true", default=None)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--event-mode", dest="event_mode", action="store_true", default=None, help="Override YAML and use event routing.")
    mode_group.add_argument("--batch-mode", dest="event_mode", action="store_false", help="Override YAML and use one-shot batch analysis.")
    watch_group = parser.add_mutually_exclusive_group()
    watch_group.add_argument("--watch", dest="watch", action="store_true", default=None, help="Override YAML and keep watching for images.")
    watch_group.add_argument("--no-watch", dest="watch", action="store_false", help="Override YAML and collect images once.")
    parser.add_argument("--poll-sec", type=float, default=None, help="Polling interval for --watch event mode.")
    parser.add_argument("--allow-dummy-models", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--start-already-sent", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--start-sent-monotonic", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--run-id", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--concise-console", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
