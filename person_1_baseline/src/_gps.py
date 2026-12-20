"""Local input contract for the two GPS baselines."""

import numpy as np


def copy_gps(data):
    """Make an independent float64 output with columns time (s), x (m), y (m)."""
    gps = np.array(data, dtype=np.float64, copy=True)
    if gps.ndim != 2 or gps.shape[1] != 3:
        raise ValueError("Expected shape (N, 3) with columns timestamp, x, y")
    if not np.isfinite(gps).all():
        raise ValueError("GPS timestamps and coordinates must be finite")
    if np.any(gps[1:, 0] <= gps[:-1, 0]):
        raise ValueError("GPS timestamps must be strictly increasing")
    return gps
