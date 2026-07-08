import numpy as np

from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.vision.candidate_crops import CandidateCropBuilder
from bda_pipeline.vision.zone_mapper import ZoneMapper


def test_candidate_crops_focus_rw_tw_zones(tmp_path):
    field_map = load_yaml("configs/field_map.yaml")
    zone_mapper = ZoneMapper(field_map)
    builder = CandidateCropBuilder(zone_mapper, scale_px_per_cm=10, margin_px=100, max_crops=4)
    bev = np.zeros((4000, 5000, 3), dtype=np.uint8)

    crops = builder.build(bev, tmp_path)

    assert 3 <= len(crops) <= 4
    assert all(crop.width_px > 0 and crop.height_px > 0 for crop in crops)
    assert any(any(zone.startswith("RW-") for zone in crop.zones) for crop in crops)
    assert all(not any(zone.startswith("FA-") for zone in crop.zones) for crop in crops)
