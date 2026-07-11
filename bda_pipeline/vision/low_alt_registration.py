"""Register a low-altitude image directly against the complete BEV map."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from bda_pipeline.core.event_models import GeoMatchResult, GlobalMapFeatures, OverviewMap
from bda_pipeline.vision.map_geometry import (
    inlier_coverage_ratio,
    matrix_to_list,
    mean_reprojection_error,
    projected_footprint_ok,
    world_to_bev_matrix,
)


def compose_bev_to_world(h_low_to_bev_px: np.ndarray, scale_px_per_cm: float) -> np.ndarray:
    h_bev_to_world = np.linalg.inv(world_to_bev_matrix(scale_px_per_cm))
    return h_bev_to_world @ h_low_to_bev_px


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
        self._map_matcher = None
        self._matcher_map_version: int | None = None

    def estimate(
        self,
        image_id: str,
        low_img: np.ndarray,
        map_features: GlobalMapFeatures | None,
        map_state: OverviewMap,
    ) -> GeoMatchResult:
        started = time.perf_counter()
        if map_features is None or map_features.descriptors is None or not map_features.keypoints:
            return GeoMatchResult(ok=False, image_id=image_id, reason="no_global_map_features")
        if map_features.map_version != map_state.map_version:
            return GeoMatchResult(ok=False, image_id=image_id, reason="stale_global_map_features")

        try:
            import cv2

            sift = cv2.SIFT_create(nfeatures=self.low_sift_nfeatures)
            low_gray = cv2.cvtColor(low_img, cv2.COLOR_BGR2GRAY) if low_img.ndim == 3 else low_img
            low_kp, low_desc = sift.detectAndCompute(low_gray, None)
        except Exception as exc:
            return GeoMatchResult(ok=False, image_id=image_id, reason=f"sift_unavailable: {exc}")

        if low_desc is None or not low_kp:
            return GeoMatchResult(ok=False, image_id=image_id, reason="no_low_alt_features")

        matches = self._match_descriptors(low_desc, map_features)
        if len(matches) < self.min_good_matches:
            return GeoMatchResult(
                ok=False,
                image_id=image_id,
                reason="not_enough_good_matches",
                debug={"matches": len(matches), "map_features": map_features.feature_count},
            )

        src_pts = np.float32([low_kp[match.queryIdx].pt for match in matches]).reshape(-1, 2)
        dst_pts = np.float32([map_features.keypoints[match.trainIdx].pt for match in matches]).reshape(-1, 2)
        h_low_to_bev, inlier_mask = self._find_homography(src_pts, dst_pts)
        if h_low_to_bev is None or inlier_mask is None:
            return GeoMatchResult(
                ok=False,
                image_id=image_id,
                reason="homography_failed",
                debug={"matches": len(matches), "map_features": map_features.feature_count},
            )

        inliers = int(inlier_mask.reshape(-1).sum())
        inlier_ratio = inliers / max(len(matches), 1)
        reprojection_error = mean_reprojection_error(src_pts, dst_pts, h_low_to_bev, inlier_mask)
        footprint_ok = projected_footprint_ok(
            h_low_to_bev,
            low_img.shape,
            map_state.width_px,
            map_state.height_px,
            self.footprint_margin_px,
        )
        coverage_ratio = inlier_coverage_ratio(src_pts, inlier_mask, low_img.shape)
        result = {
            "matches": len(matches),
            "map_features": map_features.feature_count,
            "inlier_count": inliers,
            "inlier_ratio": inlier_ratio,
            "reprojection_error": reprojection_error,
            "footprint_ok": footprint_ok,
            "inlier_coverage_ratio": coverage_ratio,
            "elapsed_sec": time.perf_counter() - started,
        }
        ok, reason = self._passes_threshold(result)
        if not ok:
            return GeoMatchResult(ok=False, image_id=image_id, reason=reason, debug=result)

        h_low_to_world = compose_bev_to_world(h_low_to_bev, map_state.scale_px_per_cm)
        self.logger.info(
            "global map registration image_id=%s matches=%s inliers=%s error=%.3f time=%.3fs",
            image_id,
            len(matches),
            inliers,
            float(reprojection_error or 0.0),
            result["elapsed_sec"],
        )
        return GeoMatchResult(
            ok=True,
            image_id=image_id,
            registration_source="global_map",
            h_low_to_world_cm=matrix_to_list(h_low_to_world),
            h_low_to_bev_px=matrix_to_list(h_low_to_bev),
            inlier_count=inliers,
            inlier_ratio=inlier_ratio,
            reprojection_error=reprojection_error,
            footprint_ok=footprint_ok,
            debug=result,
        )

    def _match_descriptors(self, low_desc: np.ndarray, map_features: GlobalMapFeatures):
        matcher = self._matcher_for_map(map_features)
        raw_matches = matcher.knnMatch(low_desc.astype(np.float32), k=2)
        good = []
        for pair in raw_matches:
            if len(pair) < 2:
                continue
            first, second = pair
            if first.distance < self.lowe_ratio * second.distance:
                good.append(first)
        return good

    def _matcher_for_map(self, map_features: GlobalMapFeatures):
        if self._map_matcher is not None and self._matcher_map_version == map_features.map_version:
            return self._map_matcher

        import cv2

        if self.matcher == "bf":
            matcher = cv2.BFMatcher(cv2.NORM_L2)
        else:
            matcher = cv2.FlannBasedMatcher(
                {"algorithm": 1, "trees": 5},
                {"checks": 50},
            )
        matcher.add([map_features.descriptors.astype(np.float32)])
        matcher.train()
        self._map_matcher = matcher
        self._matcher_map_version = map_features.map_version
        return matcher

    def _find_homography(self, src_pts: np.ndarray, dst_pts: np.ndarray):
        import cv2

        method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        return cv2.findHomography(src_pts, dst_pts, method, self.ransac_threshold)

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
