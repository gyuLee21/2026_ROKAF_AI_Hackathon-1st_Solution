"""Small, explicit routing decisions for incoming mission images."""

from __future__ import annotations

from enum import Enum


class ImageRoute(str, Enum):
    OVERVIEW = "overview"
    GEOLOCATE = "geolocate"
    FACILITY_CLOSEUP = "facility_closeup"


class ImageRouter:
    """Choose the next replaceable flow without running vision code itself."""

    def route(self, *, is_overview: bool, facility_closeup_pending: bool) -> ImageRoute:
        if is_overview:
            return ImageRoute.OVERVIEW
        if facility_closeup_pending:
            return ImageRoute.FACILITY_CLOSEUP
        return ImageRoute.GEOLOCATE
