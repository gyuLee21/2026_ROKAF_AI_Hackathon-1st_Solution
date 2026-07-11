"""Event-driven overview/low-altitude mission pipeline."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from bda_pipeline.core.event_models import FacilityCloseupTarget, GeoMatchResult, RawDetection, UxoObservation
from bda_pipeline.core.exceptions import InitialOverviewRequiredError
from bda_pipeline.core.mission_state import CRATER_CHANGED_JSONS, FACILITY_CHANGED_JSONS, MissionState
from bda_pipeline.core.time_utils import timestamp_for_path
from bda_pipeline.detectors.facility_closeup_detector import FacilityCloseupDetector
from bda_pipeline.detectors.overview_damage_detector import OverviewDamageDetector
from bda_pipeline.detectors.sahi_uxo_detector import SahiUXODetector
from bda_pipeline.io.dashboard_client import DashboardClient
from bda_pipeline.io.drone_receiver import ADBDroneReceiver
from bda_pipeline.io.file_archive import RunArchive
from bda_pipeline.io.image_watcher import DirectoryImageWatcher, ImageWatchService
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.io.local_image_source import LocalImageSource
from bda_pipeline.pipeline.changed_sender import ChangedJsonSender
from bda_pipeline.pipeline.image_router import ImageRoute, ImageRouter
from bda_pipeline.reporting.json_builder import MissionJsonBuilder
from bda_pipeline.reporting.report_service import MissionReportGenerator
from bda_pipeline.reporting.schema_validator import SchemaValidator
from bda_pipeline.vision.aruco_homography import ArucoHomographyEstimator
from bda_pipeline.vision.candidate_crops import CandidateCropBuilder
from bda_pipeline.vision.debug_draw import draw_detections, draw_homography_debug
from bda_pipeline.vision.low_alt_registration import LowAltRegistrar
from bda_pipeline.vision.map_geometry import transform_point
from bda_pipeline.vision.overview_map import (
    OverviewMapBuilder,
    homography_result_from_bev,
    homography_result_from_overview,
)
from bda_pipeline.vision.preprocess import load_image, undistort_if_configured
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
        self.zone_mapper = ZoneMapper(
            config["field_map"],
            nearest_zone_max_distance_cm=config.get("zone_mapping", {}).get("nearest_zone_max_distance_cm"),
        )
        self.json_builder = MissionJsonBuilder(self.zone_mapper, config.get("class_map", {}))
        self.report_generator = MissionReportGenerator(
            config,
            skip_gemini=skip_gemini,
            logger=logger,
        )
        self.validator = SchemaValidator(Path("configs/schemas"))
        server_cfg = config["server"]
        self.dashboard = DashboardClient(
            url=server_cfg["dashboard_json_url"],
            timeout_sec=int(server_cfg.get("timeout_sec", 10)),
            retry_count=int(server_cfg.get("retry_count", 3)),
            retry_sleep_sec=float(server_cfg.get("retry_sleep_sec", 1)),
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
            logger=logger,
        )
        self.aruco_estimator = ArucoHomographyEstimator(
            field_map=config["field_map"],
            dictionary_name=config.get("homography", {}).get("aruco_dictionary", "DICT_4X4_50"),
            min_markers=int(config.get("homography", {}).get("min_markers", 4)),
            cache_file=Path(config.get("homography", {}).get("cache_file", "data/archive/homography_cache.json")),
            logger=logger,
        )
        overview_cfg = self.event_cfg.get("overview", {})
        self.overview_builder = OverviewMapBuilder(
            field_map=config["field_map"],
            scale_px_per_cm=float(self.event_cfg.get("map_scale_px_per_cm", 10)),
            expected_aruco_ids=list(overview_cfg.get("expected_aruco_ids", [1, 2, 3, 4])),
            min_expected_markers=int(overview_cfg.get("min_expected_markers", 4)),
            logger=logger,
        )
        registration_cfg = self.event_cfg.get("registration", {})
        crop_cfg = self.event_cfg.get("candidate_crops", {})
        self.crop_builder = CandidateCropBuilder(
            zone_mapper=self.zone_mapper,
            scale_px_per_cm=float(self.event_cfg.get("map_scale_px_per_cm", 10)),
            margin_px=int(crop_cfg.get("margin_px", 250)),
            max_crops=int(crop_cfg.get("max_crops", 6)),
            logger=logger,
        )
        self.crop_sift_nfeatures = int(crop_cfg.get("sift_nfeatures", 4000))
        self.registrar = LowAltRegistrar(registration_cfg, logger=logger)
        self.image_router = ImageRouter()
        self.crop_cache = []
        self.overview_damage_detector = self._make_overview_damage_detector()
        self.uxo_detector = self._make_sahi_uxo_detector()
        self.facility_closeup_detector = self._make_facility_closeup_detector()
        self.timings: dict[str, float] = {}
        self.processed_count = 0

    def run(self, source: str, max_images: int, latest_only: bool, watch: bool = False, poll_sec: float = 2.0) -> int:
        started = time.perf_counter()
        self.changed_sender.send_start_once()
        if watch:
            self._watch(source, max_images, latest_only, poll_sec)
        else:
            for path in self._collect_once(source, max_images, latest_only):
                self._dispatch_image(path)
        self.changed_sender.retry_pending()
        self.timings["total_time"] = time.perf_counter() - started
        self.archive.save_json("mission_result.json", self.state.to_mission_result().to_dict())
        self.archive.save_json("timings.json", self.timings)
        if self.state.map_state is not None:
            self.archive.save_json("map_state.json", self.state.map_state.to_dict())
        self.logger.info("event pipeline done processed=%s archive=%s", self.processed_count, self.archive.root)
        return 0

    def _dispatch_image(self, image_path: Path) -> None:
        self.changed_sender.retry_pending()
        self.process_image(image_path)

    def process_image(self, image_path: Path) -> None:
        image_id = self._make_image_id(image_path)
        self.processed_count += 1
        image = load_image(image_path)
        self.archive.copy_input(image_path)
        image = undistort_if_configured(image, self.event_cfg.get("preprocessing", {}), logger=self.logger)
        markers = self.aruco_estimator.detect_markers(image)
        self.logger.info("image_id=%s markers=%s", image_id, sorted(m.marker_id for m in markers))
        is_overview = self.overview_builder.is_overview(markers)
        if not self.state.has_valid_map() and not is_overview:
            raise InitialOverviewRequiredError(
                f"initial overview required before other images: image_id={image_id}"
            )
        route = self.image_router.route(
            is_overview=is_overview,
            facility_closeup_pending=self.state.pending_facility_closeup is not None,
        )
        self.logger.info("image_id=%s route=%s", image_id, route.value)
        if route is ImageRoute.OVERVIEW:
            self._process_overview(image_id, image_path, image, markers)
        elif route is ImageRoute.FACILITY_CLOSEUP:
            target = self.state.consume_facility_closeup()
            if target is not None:
                self._process_facility_closeup(image_id, image_path, image, target)
        else:
            self._process_low_alt(image_id, image_path, image)

    def _process_overview(self, image_id: str, image_path: Path, image, markers) -> None:
        started = time.perf_counter()
        overview_cfg = self.event_cfg.get("overview", {})
        update_policy = str(overview_cfg.get("update_policy", "first_valid"))
        reference_updated = self.state.map_state is None or update_policy == "latest"
        reference_created = self.state.map_state is None
        if reference_updated:
            overview, bev = self.overview_builder.build(
                image_id=image_id,
                image=image,
                markers=markers,
                out_dir=self.archive.warped_dir,
                map_version=self.state.map_version + 1,
            )
            if overview is None or bev is None:
                self.logger.warning("initial overview failed image_id=%s", image_id)
                return
            crop_dir = self.archive.debug_dir / f"candidate_crops_map_{overview.map_version}"
            crops = self.crop_builder.build(bev, crop_dir)
            self.crop_cache = self.crop_builder.build_cache(
                bev,
                crops,
                sift_nfeatures=self.crop_sift_nfeatures,
            )
            if not any(cached.descriptors is not None and cached.keypoints for cached in self.crop_cache):
                self.logger.warning("initial overview rejected: candidate crop SIFT cache failed image_id=%s", image_id)
                return
            self.state.update_map(overview)
            image_homography = homography_result_from_overview(overview, tuple(image.shape[:2]))
            detection_image = bev
            self._save_overview_debug(image_id, overview, crops)
        else:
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

        draw_homography_debug(
            image,
            image_homography,
            self.archive.debug_dir / f"{image_id}_overview_homography.jpg",
        )

        assert self.state.map_state is not None
        bev_homography = homography_result_from_bev(self.state.map_state)
        overview_results = self.overview_damage_detector.predict(
            detection_image,
            image_path.name,
            bev_homography,
            self.zone_mapper,
        )
        crater_results = [result for result in overview_results if result.task == "crater"]
        facility_results = [result for result in overview_results if result.task == "facility"]
        draw_detections(
            detection_image,
            overview_results,
            self.archive.debug_dir / f"{image_id}_overview_bev_detections.jpg",
        )
        changed = self.state.update_overview_detections(crater_results, facility_results)
        if not facility_results:
            changed |= FACILITY_CHANGED_JSONS
        if reference_created or changed.intersection(CRATER_CHANGED_JSONS):
            self._refresh_report()
            changed.add("report.json")
        self.changed_sender.send_changed(changed)
        self.timings["last_overview_time"] = time.perf_counter() - started
        self.logger.info(
            "overview processed image_id=%s reference_created=%s reference_map_version=%s candidate_crops=%s reprojection_error=%s",
            image_id,
            reference_created,
            self.state.map_version,
            len(self.crop_cache),
            image_homography.reprojection_error,
        )
        if reference_updated and self.event_cfg.get("low_alt", {}).get("pending_reprocess_on_map_update", True):
            for pending in self.state.pop_pending_low_alt():
                self.logger.info("reprocess pending low-alt image=%s", pending)
                self.process_image(pending)

    def _refresh_report(self) -> None:
        result = self.state.to_mission_result()
        self.state.report_text = self.report_generator.generate(result, self.json_builder)

    def _process_low_alt(self, image_id: str, image_path: Path, image) -> None:
        started = time.perf_counter()
        if not self.state.has_valid_map() or self.state.map_state is None or not self.crop_cache:
            self.state.add_pending_low_alt(image_path)
            self.logger.warning("low-alt pending image_id=%s reason=no_valid_overview_map", image_id)
            return

        geo = self.registrar.estimate(image_id, image, self.crop_cache, self.state.map_state)
        if not geo.ok:
            self._save_low_alt_debug(image_id, geo, [], [], 0)
            self.logger.warning("low-alt geo failed image_id=%s reason=%s", image_id, geo.reason)
            self.timings["last_low_alt_time"] = time.perf_counter() - started
            return

        position = self._image_center_position(image, geo)
        if position is None:
            self.logger.warning("low-alt missing world transform image_id=%s", image_id)
            return
        world, zone = position
        if zone is not None and zone.startswith("FA-"):
            target = self.state.arm_facility_closeup(zone, world, image_id)
            self._save_facility_target_debug(image_id, geo, target)
            self.timings["last_low_alt_time"] = time.perf_counter() - started
            self.logger.info(
                "facility position confirmed image_id=%s zone=%s; next non-overview image is close-up",
                image_id,
                zone,
            )
            return
        if zone is None or not zone.startswith(("RW-", "TW-")):
            self._save_low_alt_debug(image_id, geo, [], [], 0)
            self.timings["last_low_alt_time"] = time.perf_counter() - started
            self.logger.info("low-alt ignored image_id=%s center_zone=%s", image_id, zone)
            return

        raw_uxos = self.uxo_detector.predict_raw(image, image_path.name)
        accepted, rejected = self._map_and_filter_uxos(image_id, raw_uxos, geo)
        changed = self.state.update_uxos(accepted)
        self.changed_sender.send_changed(changed)
        self._save_low_alt_debug(image_id, geo, raw_uxos, accepted, rejected)
        self.timings["last_low_alt_time"] = time.perf_counter() - started
        self.logger.info(
            "low-alt processed image_id=%s geo_ok=%s best_crop=%s accepted_uxo=%s rejected_uxo=%s",
            image_id,
            geo.ok,
            geo.best_crop_id,
            len(accepted),
            rejected,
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
        results = self.facility_closeup_detector.predict(image, image_path.name, target)
        draw_detections(image, results, self.archive.debug_dir / f"{image_id}_facility_closeup_detections.jpg")
        changed: set[str] = set()
        for det in results:
            if det.zone is None:
                self.logger.info("facility_closeup no zone resolved image_id=%s", image_id)
                continue
            changed |= self.state.apply_facility_closeup(det.zone, det.status or "normal")
        if changed:
            self.changed_sender.send_changed(changed)
        self._save_facility_closeup_debug(image_id, target, results)
        self.logger.info(
            "facility_closeup processed image_id=%s target_zone=%s detections=%s changed=%s",
            image_id,
            target.zone,
            len(results),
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
                    registration_source=geo.registration_source,
                    inlier_count=geo.inlier_count,
                    inlier_ratio=geo.inlier_ratio,
                    reprojection_error=geo.reprojection_error,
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

    def _watch(self, source: str, max_images: int, latest_only: bool, poll_sec: float) -> None:
        if source == "local":
            if latest_only:
                self.logger.warning("latest_only is ignored in watch mode so incoming images are not dropped")
            watcher_cfg = self.event_cfg.get("watcher", {})
            watcher = DirectoryImageWatcher(
                directory=Path(self.config["paths"]["local_inbox"]),
                stable_polls=int(watcher_cfg.get("stable_polls", 2)),
                ignore_existing_on_start=bool(watcher_cfg.get("ignore_existing_on_start", False)),
                logger=self.logger,
            )
            service = ImageWatchService(
                watcher=watcher,
                poll_sec=poll_sec,
                queue_size=int(watcher_cfg.get("queue_size", 0)),
                logger=self.logger,
            )
            stats = service.run(self._dispatch_image, max_images=max_images)
            self.logger.info(
                "local image watch stopped discovered=%s processed=%s failed=%s",
                stats.discovered,
                stats.processed,
                stats.failed,
            )
            return

        processed = 0
        receiver = None
        if source == "adb":
            receiver = ADBDroneReceiver(
                shell_path=self.config.get("adb", {}).get("shell_path", "/sdcard/DCIM/DJI Album"),
                local_inbox=Path(self.config["paths"]["local_inbox"]),
                poll_sec=float(self.config.get("adb", {}).get("poll_sec", 3)),
                ignore_existing_on_start=bool(self.config.get("adb", {}).get("ignore_existing_on_start", True)),
            )
        while max_images <= 0 or processed < max_images:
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

    def _save_overview_debug(self, image_id: str, overview, crops) -> None:
        atomic_write_json(
            self.archive.debug_dir / f"{image_id}_overview.json",
            {
                "image_id": image_id,
                "overview": overview.to_dict(),
                "candidate_crops": [crop.to_dict() for crop in crops],
                "candidate_crop_features": {
                    cached.crop.crop_id: cached.feature_count for cached in self.crop_cache
                },
            },
        )

    def _save_low_alt_debug(
        self,
        image_id: str,
        geo: GeoMatchResult,
        raw_uxos: list[RawDetection],
        accepted: list[UxoObservation],
        rejected: int,
    ) -> None:
        atomic_write_json(
            self.archive.debug_dir / f"{image_id}_low_alt.json",
            {
                "image_id": image_id,
                "geo": geo.to_dict(),
                "raw_uxo_count": len(raw_uxos),
                "accepted_uxo_count": len(accepted),
                "rejected_uxo_count": rejected,
                "accepted_uxos": [obs.to_dict() for obs in accepted],
            },
        )

    def _save_facility_target_debug(
        self,
        image_id: str,
        geo: GeoMatchResult,
        target: FacilityCloseupTarget,
    ) -> None:
        atomic_write_json(
            self.archive.debug_dir / f"{image_id}_facility_target.json",
            {"image_id": image_id, "geo": geo.to_dict(), "target": target.to_dict()},
        )

    def _save_overview_observation_debug(self, image_id: str, homography) -> None:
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

    def _save_facility_closeup_debug(
        self,
        image_id: str,
        target: FacilityCloseupTarget,
        results,
    ) -> None:
        atomic_write_json(
            self.archive.debug_dir / f"{image_id}_facility_closeup.json",
            {
                "image_id": image_id,
                "target": target.to_dict(),
                "detections": [det.to_dict() for det in results],
            },
        )

    def _make_image_id(self, path: Path) -> str:
        safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in path.stem)
        return f"{timestamp_for_path()}_{self.processed_count + 1:04d}_{safe_stem}"

    def _make_overview_damage_detector(self) -> OverviewDamageDetector:
        class_map = self.config.get("class_map", {})
        model_paths = self.config.get("model_paths", {}).get("models", {})
        dummy = bool(self.config.get("pipeline", {}).get("dummy_if_model_missing", False))
        damage_cfg = model_paths.get("overview_damage", {})
        return OverviewDamageDetector(
            Path(damage_cfg.get("path", "models/overview_damage/best.pt")),
            int(damage_cfg.get("imgsz", 1280)),
            float(damage_cfg.get("conf", 0.25)),
            class_map,
            dummy_if_missing=dummy,
            logger=self.logger,
        )

    def _make_facility_closeup_detector(self) -> FacilityCloseupDetector:
        model_paths = self.config.get("model_paths", {}).get("models", {})
        dummy = bool(self.config.get("pipeline", {}).get("dummy_if_model_missing", False))
        closeup_model_cfg = model_paths.get("facility_closeup", {})
        closeup_cfg = self.event_cfg.get("facility_closeup", {})
        return FacilityCloseupDetector(
            Path(closeup_model_cfg.get("path", "models/building_exterior/best.pt")),
            int(closeup_model_cfg.get("imgsz", 640)),
            float(closeup_model_cfg.get("conf", 0.25)),
            self.config.get("class_map", {}),
            sahi_config=closeup_cfg.get("sahi", {}),
            dummy_if_missing=dummy,
            logger=self.logger,
        )

    def _make_sahi_uxo_detector(self) -> SahiUXODetector:
        model_paths = self.config.get("model_paths", {}).get("models", {})
        uxo_cfg = model_paths.get("uxo", {})
        return SahiUXODetector(
            model_path=Path(uxo_cfg.get("path", "models/uxo/best.pt")),
            class_map=self.config.get("class_map", {}),
            config=self.event_cfg.get("sahi_uxo", {}),
            dummy_if_missing=bool(self.config.get("pipeline", {}).get("dummy_if_model_missing", False)),
            logger=self.logger,
        )
