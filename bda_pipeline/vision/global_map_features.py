"""Build one reusable SIFT feature cache for the complete BEV map."""

from __future__ import annotations

import logging
import time

import numpy as np

from bda_pipeline.core.event_models import GlobalMapFeatures


class GlobalMapFeatureBuilder:
    def __init__(self, nfeatures: int = 12000, logger: logging.Logger | None = None):
        if nfeatures < 4:
            raise ValueError("nfeatures must be at least 4")
        self.nfeatures = int(nfeatures)
        self.logger = logger or logging.getLogger("bda_pipeline")

    def build(self, bev_image: np.ndarray, map_version: int) -> GlobalMapFeatures | None:
        started = time.perf_counter()
        try:
            import cv2

            gray = cv2.cvtColor(bev_image, cv2.COLOR_BGR2GRAY) if bev_image.ndim == 3 else bev_image
            sift = cv2.SIFT_create(nfeatures=self.nfeatures)
            keypoints, descriptors = sift.detectAndCompute(gray, None)
        except Exception as exc:
            self.logger.warning("global BEV SIFT cache failed: %s", exc)
            return None

        if descriptors is None or not keypoints:
            self.logger.warning("global BEV SIFT cache is empty map_version=%s", map_version)
            return None
        cache = GlobalMapFeatures(
            map_version=int(map_version),
            keypoints=keypoints,
            descriptors=descriptors.astype(np.float32),
            feature_count=len(keypoints),
        )
        self.logger.info(
            "global BEV SIFT cache ready map_version=%s features=%s time=%.3fs",
            cache.map_version,
            cache.feature_count,
            time.perf_counter() - started,
        )
        return cache
