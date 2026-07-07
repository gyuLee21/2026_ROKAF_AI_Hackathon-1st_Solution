"""Time helpers."""

from __future__ import annotations

from datetime import datetime


def timestamp_for_path() -> str:
    """Return a stable timestamp for run directory and archive names."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def iso_timestamp() -> str:
    """Return a human-readable local timestamp."""
    return datetime.now().isoformat(timespec="seconds")

