"""Homography calibration CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

from bda_pipeline.core.config_loader import load_all_configs
from bda_pipeline.core.logging_utils import setup_logging
from bda_pipeline.vision.aruco_homography import ArucoHomographyEstimator
from bda_pipeline.vision.debug_draw import draw_homography_debug
from bda_pipeline.vision.homography_store import save_homography
from bda_pipeline.vision.preprocess import load_image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate ArUco homography.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--config", default="configs/mission.yaml")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    config = load_all_configs(args.config)
    logger = setup_logging(debug=True)
    image_path = Path(args.image)
    image = load_image(image_path)
    homography_cfg = config.get("homography", {})
    overview_cfg = config.get("event_pipeline", {}).get("overview", {})
    cache_file = Path(args.output or homography_cfg.get("cache_file", "data/archive/homography_cache.json"))
    estimator = ArucoHomographyEstimator(
        field_map=config["field_map"],
        dictionary_name=homography_cfg.get("aruco_dictionary", "DICT_4X4_50"),
        min_markers=int(homography_cfg.get("min_markers", 4)),
        cache_file=None,
        use_marker_corners=bool(overview_cfg.get("use_marker_corners", True)),
        logger=logger,
    )
    result = estimator.estimate(image)
    save_homography(cache_file, result)
    draw_homography_debug(image, result, cache_file.with_suffix(".debug.jpg"))
    logger.info("saved homography cache: %s", cache_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

