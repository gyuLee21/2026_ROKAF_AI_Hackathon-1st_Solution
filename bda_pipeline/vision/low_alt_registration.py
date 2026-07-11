"""Low-altitude image registration against BEV candidate crops."""

from __future__ import annotations

import logging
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
    return np.array([[1.0, 0.0, x_px], [0.0, 1.0, y_px], [0.0, 0.0, 1.0]], dtype=float)


def compose_low_to_world(
    h_low_to_crop_px: np.ndarray,
    crop_x0_px: float,
    crop_y0_px: float,
    scale_px_per_cm: float,
) -> tuple[np.ndarray, np.ndarray]:
    h_low_to_bev = translation_homography(crop_x0_px, crop_y0_px) @ h_low_to_crop_px
    h_bev_to_world = np.linalg.inv(world_to_bev_matrix(scale_px_per_cm))
    h_low_to_world = h_bev_to_world @ h_low_to_bev
    return h_low_to_bev, h_low_to_world


class LowAltRegistrar:
    def __init__(self, config: dict[str, Any], logger: logging.Logger | None = None):
        self.config = config
        self.logger = logger or logging.getLogger("bda_pipeline")
        self.sift_nfeatures = int(config.get("sift_nfeatures", 4000))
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
        if not crop_cache:
            return GeoMatchResult(ok=False, image_id=image_id, reason="no_candidate_crops")

        try:
            import cv2

            sift = cv2.SIFT_create(nfeatures=self.sift_nfeatures)
            low_gray = cv2.cvtColor(low_img, cv2.COLOR_BGR2GRAY) if low_img.ndim == 3 else low_img
            low_kp, low_desc = sift.detectAndCompute(low_gray, None)
        except Exception as exc:
            return GeoMatchResult(ok=False, image_id=image_id, reason=f"sift_unavailable: {exc}")

        if low_desc is None or not low_kp:
            return GeoMatchResult(ok=False, image_id=image_id, reason="no_low_alt_features")

        results: list[dict[str, Any]] = []
        for cached in crop_cache:
            if cached.descriptors is None or not cached.keypoints:
                continue
            matches = self._match_descriptors(low_desc, cached.descriptors)
            if len(matches) < self.min_good_matches:
                results.append({"crop_id": cached.crop.crop_id, "reason": "not_enough_good_matches", "matches": len(matches)})
                continue
            src_pts = np.float32([low_kp[m.queryIdx].pt for m in matches]).reshape(-1, 2)
            dst_pts = np.float32([cached.keypoints[m.trainIdx].pt for m in matches]).reshape(-1, 2)
            h_low_to_crop, inlier_mask = self._find_homography(src_pts, dst_pts)
            if h_low_to_crop is None or inlier_mask is None:
                results.append({"crop_id": cached.crop.crop_id, "reason": "homography_failed", "matches": len(matches)})
                continue
            inliers = int(inlier_mask.reshape(-1).sum())
            inlier_ratio = inliers / max(len(matches), 1)
            reprojection_error = mean_reprojection_error(src_pts, dst_pts, h_low_to_crop, inlier_mask)
            h_low_to_bev, h_low_to_world = compose_low_to_world(
                h_low_to_crop,
                cached.crop.x0_px,
                cached.crop.y0_px,
                map_state.scale_px_per_cm,
            )
            footprint_ok = projected_footprint_ok(
                h_low_to_bev,
                low_img.shape,
                map_state.width_px,
                map_state.height_px,
                self.footprint_margin_px,
            )
            coverage_ratio = inlier_coverage_ratio(src_pts, inlier_mask, low_img.shape)
            results.append(
                {
                    "crop_id": cached.crop.crop_id,
                    "matches": len(matches),
                    "inlier_count": inliers,
                    "inlier_ratio": inlier_ratio,
                    "reprojection_error": reprojection_error,
                    "footprint_ok": footprint_ok,
                    "inlier_coverage_ratio": coverage_ratio,
                    "h_low_to_bev_px": h_low_to_bev,
                    "h_low_to_world_cm": h_low_to_world,
                }
            )

        valid = [item for item in results if "h_low_to_world_cm" in item]
        if not valid:
            return GeoMatchResult(ok=False, image_id=image_id, reason="no_valid_crop_match", debug={"crop_results": results})
        valid.sort(key=lambda r: (-int(r["inlier_count"]), -float(r["inlier_ratio"]), float(r["reprojection_error"] or 999.0)))
        best = valid[0]
        ok, reason = self._passes_threshold(best)
        debug = {
            "crop_results": [self._jsonable_result(item) for item in results],
            "best": self._jsonable_result(best),
        }
        if not ok:
            return GeoMatchResult(ok=False, image_id=image_id, reason=reason, debug=debug)
        return GeoMatchResult(
            ok=True,
            image_id=image_id,
            best_crop_id=str(best["crop_id"]),
            h_low_to_world_cm=matrix_to_list(best["h_low_to_world_cm"]),
            h_low_to_bev_px=matrix_to_list(best["h_low_to_bev_px"]),
            inlier_count=int(best["inlier_count"]),
            inlier_ratio=float(best["inlier_ratio"]),
            reprojection_error=best["reprojection_error"],
            footprint_ok=bool(best["footprint_ok"]),
            debug=debug,
        )

    def _match_descriptors(self, low_desc: np.ndarray, crop_desc: np.ndarray):
        import cv2

        if self.matcher == "bf":
            matcher = cv2.BFMatcher(cv2.NORM_L2)
        else:
            index_params = {"algorithm": 1, "trees": 5}
            search_params = {"checks": 50}
            matcher = cv2.FlannBasedMatcher(index_params, search_params)
        raw_matches = matcher.knnMatch(low_desc.astype(np.float32), crop_desc.astype(np.float32), k=2)
        good = []
        for pair in raw_matches:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self.lowe_ratio * n.distance:
                good.append(m)
        return good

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

    def _jsonable_result(self, item: dict[str, Any]) -> dict[str, Any]:
        data = dict(item)
        for key in ("h_low_to_bev_px", "h_low_to_world_cm"):
            if key in data:
                data[key] = matrix_to_list(data[key])
        return data
