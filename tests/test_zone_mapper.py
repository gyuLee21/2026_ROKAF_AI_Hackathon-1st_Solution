from bda_pipeline.core.config_loader import load_yaml
from bda_pipeline.vision.zone_mapper import ZoneMapper


def test_zone_mapper_known_points():
    mapper = ZoneMapper(load_yaml("configs/field_map.yaml"))

    assert mapper.point_to_zone(25, 200) == "RW-01"
    assert mapper.point_to_zone(250, 120) == "TW-A3"
    assert mapper.point_to_zone(420, 360) == "FA-06"
    assert mapper.point_to_zone(-1, -1) is None

