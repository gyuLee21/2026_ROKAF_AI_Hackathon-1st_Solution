from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.vision.zone_mapper import ZoneMapper


def test_zone_mapper_known_points():
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))

    assert mapper.point_to_zone(25, 200) == "RW-01"
    assert mapper.point_to_zone(250, 120) == "TW-A3"
    assert mapper.point_to_zone(420, 360) == "FA-06"
    assert mapper.point_to_zone(-1, -1) is None


def test_zone_mapper_fallback_disabled_by_default():
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))

    # RW-01 center is (25, 200); a point just outside the field with no
    # threshold configured must still resolve to no zone.
    assert mapper.point_to_zone(-5, 200) is None


def test_zone_mapper_nearest_fallback_within_threshold():
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"), nearest_zone_max_distance_cm=35.0)

    # (-5, 200) is 30cm from the RW-01 center (25, 200) and outside every polygon.
    assert mapper.point_to_zone(-5, 200, allow_nearest=True) == "RW-01"
    # (505, 200) is 30cm from the RW-10 center (475, 200).
    assert mapper.point_to_zone(505, 200, allow_nearest=True) == "RW-10"


def test_zone_mapper_nearest_fallback_respects_max_distance():
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"), nearest_zone_max_distance_cm=10.0)

    # Same point as above (30cm from RW-01 center) now exceeds the threshold.
    assert mapper.point_to_zone(-5, 200, allow_nearest=True) is None


def test_zone_mapper_does_not_apply_nearest_fallback_unless_requested():
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"), nearest_zone_max_distance_cm=35.0)

    assert mapper.point_to_zone(-5, 200) is None

