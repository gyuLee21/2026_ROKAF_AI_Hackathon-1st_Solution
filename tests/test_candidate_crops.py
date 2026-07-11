from pathlib import Path

import numpy as np

from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.vision.candidate_crops import CandidateCropBuilder
from bda_pipeline.vision.zone_mapper import ZoneMapper


def test_candidate_crop_builder_creates_six_expected_regions(tmp_path: Path):
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))
    builder = CandidateCropBuilder(mapper, scale_px_per_cm=10, margin_px=250, max_crops=6)
    bev = np.zeros((4000, 5000, 3), dtype=np.uint8)

    crops = builder.build(bev, tmp_path)

    assert [crop.crop_id for crop in crops] == ["rw", "tw_a", "tw_b", "rw_tw", "fa_top", "fa_bottom"]
    assert all(crop.width_px > 0 and crop.height_px > 0 for crop in crops)
    assert any("RW-01" in crop.zones for crop in crops if crop.crop_id == "rw")
