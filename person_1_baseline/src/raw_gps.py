"""Unfiltered GPS reference."""

from ._gps import copy_gps


def run_filter(data):
    """Return a validated copy of the original timestamp, x, y samples."""
    return copy_gps(data)


def run_filter_standard(gps, *, acceleration=None):
    """Shared integration/README.md contract returning dict outputs.

    Expects a nonempty (N, 3) array [timestamp, x_east, y_north].
    """
    if acceleration is not None:
        raise ValueError("The raw GPS baseline accepts GPS measurements only.")
    track = copy_gps(gps)
    if len(track) == 0:
        raise ValueError("Expected a nonempty GPS array with shape (N, 3).")
    return {
        "timestamps": track[:, 0].copy(),
        "positions": track[:, 1:].copy(),
        "velocities": None,
    }

