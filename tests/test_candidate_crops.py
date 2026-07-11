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
    # the "rw" crop itself sits far from the facility band and should not pick up FA- zones
    rw_crop = next(crop for crop in crops if crop.crop_id == "rw")
    assert not any(zone.startswith("FA-") for zone in rw_crop.zones)


def test_candidate_crops_include_separate_fa_top_and_bottom(tmp_path):
    field_map = load_yaml("configs/field_map.yaml")
    zone_mapper = ZoneMapper(field_map)
    builder = CandidateCropBuilder(zone_mapper, scale_px_per_cm=10, margin_px=100, max_crops=6)
    bev = np.zeros((4000, 5000, 3), dtype=np.uint8)

    crops = builder.build(bev, tmp_path)
    by_id = {crop.crop_id: crop for crop in crops}

    assert "fa_top" in by_id
    assert "fa_bottom" in by_id
    assert set(by_id["fa_top"].zones) >= {"FA-01", "FA-02", "FA-03"}
    assert set(by_id["fa_bottom"].zones) >= {"FA-04", "FA-05", "FA-06"}
    # top and bottom are on opposite ends of the field, separated by the runway/taxiway band
    assert by_id["fa_top"].y0_px < by_id["fa_bottom"].y0_px
    assert not (set(by_id["fa_top"].zones) & set(by_id["fa_bottom"].zones))
