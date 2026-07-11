"""Register a low-altitude image against cached BEV candidate crops."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import CachedCandidateCrop, GeoMatchResult, OverviewMap
from bda_pipeline.vision.map_geometry import (
    inlier_coverage_ratio,
    matrix_to_list,
    mean_reprojection_error,
    projected_footprint_ok,
    world_to_bev_matrix,
)


def translation_homography(x_px: float, y_px: float) -> np.ndarray:
    return np.array(
        [[1.0, 0.0, x_px], [0.0, 1.0, y_px], [0.0, 0.0, 1.0]],
        dtype=float,
    )


def compose_bev_to_world(h_low_to_bev_px: np.ndarray, scale_px_per_cm: float) -> np.ndarray:
    h_bev_to_world = np.linalg.inv(world_to_bev_matrix(scale_px_per_cm))
    return h_bev_to_world @ h_low_to_bev_px


def compose_low_to_world(
    h_low_to_crop_px: np.ndarray,
    crop_x0_px: float,
    crop_y0_px: float,
    scale_px_per_cm: float,
) -> tuple[np.ndarray, np.ndarray]:
    h_low_to_bev = translation_homography(crop_x0_px, crop_y0_px) @ h_low_to_crop_px
    return h_low_to_bev, compose_bev_to_world(h_low_to_bev, scale_px_per_cm)


class LowAltRegistrar:
    def __init__(self, config: dict[str, Any], logger: logging.Logger | None = None):
        self.config = config
        self.logger = logger or logging.getLogger("bda_pipeline")
        self.low_sift_nfeatures = int(config.get("low_sift_nfeatures", config.get("sift_nfeatures", 4000)))
        self.lowe_ratio = float(config.get("lowe_ratio", 0.75))
        self.matcher = str(config.get("matcher", "flann"))
        self.min_good_matches = int(config.get("min_good_matches", 50))
        self.min_inliers = int(config.get("min_inliers", 35))
        self.min_inlier_ratio = float(config.get("min_inlier_ratio", 0.25))
        self.max_reprojection_error_px = float(config.get("max_reprojection_error_px", 5.0))
        self.ransac_threshold = float(config.get("ransac_reproj_threshold_px", 4.0))
        self.footprint_margin_px = float(config.get("footprint_margin_px", 200))
        self.min_inlier_coverage_ratio = float(config.get("min_inlier_coverage_ratio", 0.30))

    def estimate(
        self,
        image_id: str,
        low_img: np.ndarray,
        crop_cache: list[CachedCandidateCrop],
        map_state: OverviewMap,
    ) -> GeoMatchResult:
        started = time.perf_counter()
        usable_crops = [
            cached
            for cached in crop_cache
            if cached.descriptors is not None and cached.keypoints
        ]
        if not usable_crops:
            return GeoMatchResult(ok=False, image_id=image_id, reason="no_candidate_crop_features")

        try:
            import cv2

            sift = cv2.SIFT_create(nfeatures=self.low_sift_nfeatures)
            low_gray = cv2.cvtColor(low_img, cv2.COLOR_BGR2GRAY) if low_img.ndim == 3 else low_img
            low_keypoints, low_descriptors = sift.detectAndCompute(low_gray, None)
        except Exception as exc:
            return GeoMatchResult(ok=False, image_id=image_id, reason=f"sift_unavailable: {exc}")

        if low_descriptors is None or not low_keypoints:
            return GeoMatchResult(ok=False, image_id=image_id, reason="no_low_alt_features")

        results = [
            self._evaluate_crop(low_img, low_keypoints, low_descriptors, cached, map_state)
            for cached in usable_crops
        ]
        valid = [item for item in results if "h_low_to_world_cm" in item]
        debug = {
            "elapsed_sec": time.perf_counter() - started,
            "low_feature_count": len(low_keypoints),
            "crop_results": [self._jsonable_result(item) for item in results],
        }
        if not valid:
            return GeoMatchResult(
                ok=False,
                image_id=image_id,
                reason="no_valid_crop_match",
                debug=debug,
            )

        valid.sort(
            key=lambda item: (
                -int(item["inlier_count"]),
                -float(item["inlier_ratio"]),
                float(item["reprojection_error"] or 999.0),
            )
        )
        best = valid[0]
        debug["best"] = self._jsonable_result(best)
        ok, reason = self._passes_threshold(best)
        if not ok:
            return GeoMatchResult(ok=False, image_id=image_id, reason=reason, debug=debug)

        crop_id = str(best["crop_id"])
        self.logger.info(
            "candidate crop registration image_id=%s crop=%s matches=%s inliers=%s error=%.3f time=%.3fs",
            image_id,
            crop_id,
            best["matches"],
            best["inlier_count"],
            float(best["reprojection_error"] or 0.0),
            debug["elapsed_sec"],
        )
        return GeoMatchResult(
            ok=True,
            image_id=image_id,
            registration_source=f"candidate_crop:{crop_id}",
            best_crop_id=crop_id,
            h_low_to_world_cm=matrix_to_list(best["h_low_to_world_cm"]),
            h_low_to_bev_px=matrix_to_list(best["h_low_to_bev_px"]),
            inlier_count=int(best["inlier_count"]),
            inlier_ratio=float(best["inlier_ratio"]),
            reprojection_error=best["reprojection_error"],
            footprint_ok=bool(best["footprint_ok"]),
            debug=debug,
        )

    def _evaluate_crop(
        self,
        low_img: np.ndarray,
        low_keypoints,
        low_descriptors: np.ndarray,
        cached: CachedCandidateCrop,
        map_state: OverviewMap,
    ) -> dict[str, Any]:
        matches = self._match_descriptors(low_descriptors, cached.descriptors)
        result: dict[str, Any] = {
            "crop_id": cached.crop.crop_id,
            "crop_feature_count": cached.feature_count,
            "matches": len(matches),
        }
        if len(matches) < self.min_good_matches:
            result["reason"] = "not_enough_good_matches"
            return result

        src_points = np.float32([low_keypoints[match.queryIdx].pt for match in matches]).reshape(-1, 2)
        dst_points = np.float32([cached.keypoints[match.trainIdx].pt for match in matches]).reshape(-1, 2)
        h_low_to_crop, inlier_mask = self._find_homography(src_points, dst_points)
        if h_low_to_crop is None or inlier_mask is None:
            result["reason"] = "homography_failed"
            return result

        inlier_count = int(inlier_mask.reshape(-1).sum())
        h_low_to_bev, h_low_to_world = compose_low_to_world(
            h_low_to_crop,
            cached.crop.x0_px,
            cached.crop.y0_px,
            map_state.scale_px_per_cm,
        )
        result.update(
            {
                "inlier_count": inlier_count,
                "inlier_ratio": inlier_count / max(len(matches), 1),
                "reprojection_error": mean_reprojection_error(
                    src_points,
                    dst_points,
                    h_low_to_crop,
                    inlier_mask,
                ),
                "footprint_ok": projected_footprint_ok(
                    h_low_to_bev,
                    low_img.shape,
                    map_state.width_px,
                    map_state.height_px,
                    self.footprint_margin_px,
                ),
                "inlier_coverage_ratio": inlier_coverage_ratio(
                    src_points,
                    inlier_mask,
                    low_img.shape,
                ),
                "h_low_to_bev_px": h_low_to_bev,
                "h_low_to_world_cm": h_low_to_world,
            }
        )
        return result

    def _match_descriptors(self, low_descriptors: np.ndarray, crop_descriptors: np.ndarray):
        import cv2

        if self.matcher == "bf":
            matcher = cv2.BFMatcher(cv2.NORM_L2)
        else:
            matcher = cv2.FlannBasedMatcher(
                {"algorithm": 1, "trees": 5},
                {"checks": 50},
            )
        pairs = matcher.knnMatch(
            low_descriptors.astype(np.float32),
            crop_descriptors.astype(np.float32),
            k=2,
        )
        return [
            first
            for pair in pairs
            if len(pair) >= 2
            for first, second in [pair]
            if first.distance < self.lowe_ratio * second.distance
        ]

    def _find_homography(self, src_points: np.ndarray, dst_points: np.ndarray):
        import cv2

        method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        return cv2.findHomography(src_points, dst_points, method, self.ransac_threshold)

    def _passes_threshold(self, item: dict[str, Any]) -> tuple[bool, str | None]:
        if int(item["matches"]) < self.min_good_matches:
            return False, "min_good_matches_failed"
        if int(item["inlier_count"]) < self.min_inliers:
            return False, "min_inliers_failed"
        if float(item["inlier_ratio"]) < self.min_inlier_ratio:
            return False, "min_inlier_ratio_failed"
        reprojection_error = item["reprojection_error"]
        if reprojection_error is None or float(reprojection_error) > self.max_reprojection_error_px:
            return False, "max_reprojection_error_failed"
        if not bool(item["footprint_ok"]):
            return False, "footprint_failed"
        coverage_ratio = item.get("inlier_coverage_ratio")
        if coverage_ratio is None or float(coverage_ratio) < self.min_inlier_coverage_ratio:
            return False, "inlier_coverage_failed"
        return True, None

    def _jsonable_result(self, item: dict[str, Any]) -> dict[str, Any]:
        data = dict(item)
        for key in ("h_low_to_bev_px", "h_low_to_world_cm"):
            if key in data:
                data[key] = matrix_to_list(data[key])
        return data
