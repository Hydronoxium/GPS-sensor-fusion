"""Causal moving average of two-dimensional GPS positions."""

import numpy as np

from ._gps import copy_gps


def run_filter(data, *, window):
    """Smooth x and y over the last window samples, preserving timestamps."""
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("window must be a positive integer")
    window = int(window)
    result = copy_gps(data)
    if window == 1 or len(result) == 0:
        return result

    # Save original positions before overwriting them with their estimates.
    history = np.empty((min(window, len(result)), 2), dtype=np.float64)
    total = np.zeros(2, dtype=np.float64)
    for i, position in enumerate(result[:, 1:]):
        slot = i % window
        if i >= window:
            # This slot still holds the sample that just left the window.
            total -= history[slot]
        history[slot] = position
        total += position
        # During startup only i + 1 measurements exist.
        position[:] = total / min(i + 1, window)
    return result


def run_filter_standard(gps, *, window, acceleration=None):
    """Shared integration/README.md contract returning dict outputs.

    Expects a nonempty (N, 3) array [timestamp, x_east, y_north].
    """
    if acceleration is not None:
        raise ValueError("The moving average baseline accepts GPS measurements only.")
    track = run_filter(gps, window=window)
    if len(track) == 0:
        raise ValueError("Expected a nonempty GPS array with shape (N, 3).")
    return {
        "timestamps": track[:, 0].copy(),
        "positions": track[:, 1:].copy(),
        "velocities": None,
    }
