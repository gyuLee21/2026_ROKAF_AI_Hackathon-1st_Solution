from bda_pipeline.pipeline.image_router import ImageRoute, ImageRouter


def test_overview_has_priority_over_pending_closeup():
    route = ImageRouter().route(is_overview=True, facility_closeup_pending=True)
    assert route is ImageRoute.OVERVIEW


def test_pending_closeup_routes_next_non_overview_image():
    route = ImageRouter().route(is_overview=False, facility_closeup_pending=True)
    assert route is ImageRoute.FACILITY_CLOSEUP


def test_regular_non_overview_image_is_geolocated_first():
    route = ImageRouter().route(is_overview=False, facility_closeup_pending=False)
    assert route is ImageRoute.GEOLOCATE
