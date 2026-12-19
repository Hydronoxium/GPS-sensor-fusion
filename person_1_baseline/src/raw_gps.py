"""Unfiltered GPS reference."""

from ._gps import copy_gps


def run_filter(data):
    """Return a validated copy of the original timestamp, x, y samples."""
    return copy_gps(data)
