"""Coordinate frame transforms for GPS sensor fusion.

Team standard horizontal frame (see integration/README.md):
    ENU (East-North-Up) in metres: column 0 = x (east), column 1 = y (north).

NCLT's published local projection and ground-truth poses use NED:
    (north, east) in metres. Use `ned_to_enu` / `enu_to_ned` or the direct
    `nclt_latlon_to_enu` and `nclt_antenna_enu` helpers when ingesting NCLT.
"""

from __future__ import annotations

import numpy as np

# NCLT paper Table 3 reference origin (degrees) and ellipsoid axes (metres).
NCLT_LAT0_DEG = 42.293227
NCLT_LON0_DEG = -83.709657
NCLT_SEMI_MAJOR_M = 6378135.0
NCLT_SEMI_MINOR_M = 6356750.0


def _validate_xy(xy: np.ndarray) -> np.ndarray:
    arr = np.asarray(xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected shape (N, 2), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Coordinates must be finite.")
    return arr


def ned_to_enu(ned_xy: np.ndarray) -> np.ndarray:
    """Convert horizontal (north, east) coordinates to standard (east, north)."""
    arr = _validate_xy(ned_xy)
    return arr[:, [1, 0]].copy()


def enu_to_ned(enu_xy: np.ndarray) -> np.ndarray:
    """Convert standard (east, north) coordinates to (north, east)."""
    arr = _validate_xy(enu_xy)
    return arr[:, [1, 0]].copy()


def nclt_latlon_to_ned(
    lat_rad: np.ndarray,
    lon_rad: np.ndarray,
    *,
    lat0_deg: float = NCLT_LAT0_DEG,
    lon0_deg: float = NCLT_LON0_DEG,
) -> np.ndarray:
    """Project latitude/longitude (radians) to NCLT local (north, east) metres.

    Implements NCLT paper equations (1)-(2) and Table 3 parameters.
    """
    lat = np.asarray(lat_rad, dtype=np.float64)
    lon = np.asarray(lon_rad, dtype=np.float64)
    if lat.shape != lon.shape or lat.ndim != 1:
        raise ValueError("lat_rad and lon_rad must be 1D arrays of matching shape.")
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError("Latitude and longitude must be finite.")

    lat0, lon0 = np.deg2rad([lat0_deg, lon0_deg])
    a, b = NCLT_SEMI_MAJOR_M, NCLT_SEMI_MINOR_M
    radius = np.hypot(a * np.cos(lat0), b * np.sin(lat0))
    north = np.sin(lat - lat0) * (a * b) ** 2 / radius**3
    east = np.sin(lon - lon0) * a**2 / radius * np.cos(lat0)
    return np.column_stack((north, east))


def nclt_latlon_to_enu(
    lat_rad: np.ndarray,
    lon_rad: np.ndarray,
    *,
    lat0_deg: float = NCLT_LAT0_DEG,
    lon0_deg: float = NCLT_LON0_DEG,
) -> np.ndarray:
    """Project latitude/longitude (radians) to team-standard (east, north) metres."""
    return ned_to_enu(
        nclt_latlon_to_ned(lat_rad, lon_rad, lat0_deg=lat0_deg, lon0_deg=lon0_deg)
    )


def nclt_antenna_ned(pose: np.ndarray) -> np.ndarray:
    """Rotate NCLT Table 4 Garmin antenna offset (0, -0.25, -0.51) m into NED.

    Expects `pose` with shape (N, >=7): [utime, north, east, down, roll, pitch, yaw].
    Returns (N, 2) array with columns [north, east] in metres.
    """
    arr = np.asarray(pose, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 7:
        raise ValueError(f"Expected pose array with shape (N, >=7), got {arr.shape}")
    if not np.isfinite(arr[:, [1, 2, 4, 5, 6]]).all():
        raise ValueError("Pose north, east, roll, pitch, and yaw must be finite.")

    roll, pitch, yaw = arr[:, 4:7].T
    # Body offset (0, -0.25, -0.51) m; apply Rx(roll), Ry(pitch), Rz(yaw).
    y = -0.25 * np.cos(roll) + 0.51 * np.sin(roll)
    z = -0.25 * np.sin(roll) - 0.51 * np.cos(roll)
    x = np.sin(pitch) * z
    north = arr[:, 1] + np.cos(yaw) * x - np.sin(yaw) * y
    east = arr[:, 2] + np.sin(yaw) * x + np.cos(yaw) * y
    return np.column_stack((north, east))


def nclt_antenna_enu(pose: np.ndarray) -> np.ndarray:
    """Rotate NCLT Table 4 Garmin antenna offset into team-standard (east, north)."""
    return ned_to_enu(nclt_antenna_ned(pose))


def rotate_body_to_enu(
    body_xyz: np.ndarray,
    roll: np.ndarray,
    pitch: np.ndarray,
    yaw_ned: np.ndarray,
) -> np.ndarray:
    """Rotate 3D body-frame vectors (e.g. acceleration) into local ENU (east, north, up).

    Uses NCLT ZYX Euler convention (roll about x, pitch about y, yaw about z-down)
    then converts NED (north, east, down) to ENU (east, north, up).
    """
    vec = np.asarray(body_xyz, dtype=np.float64)
    r = np.asarray(roll, dtype=np.float64)
    p = np.asarray(pitch, dtype=np.float64)
    y = np.asarray(yaw_ned, dtype=np.float64)
    if vec.ndim != 2 or vec.shape[1] != 3:
        raise ValueError(f"Expected body_xyz shape (N, 3), got {vec.shape}")
    n = len(vec)
    if r.shape != (n,) or p.shape != (n,) or y.shape != (n,):
        raise ValueError("roll, pitch, yaw_ned must be 1D arrays matching body_xyz length.")
    if not (np.isfinite(vec).all() and np.isfinite(r).all() and np.isfinite(p).all() and np.isfinite(y).all()):
        raise ValueError("Inputs to rotate_body_to_enu must be finite.")

    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)

    vx, vy, vz = vec[:, 0], vec[:, 1], vec[:, 2]
    # Rx(roll)
    x1 = vx
    y1 = cr * vy - sr * vz
    z1 = sr * vy + cr * vz
    # Ry(pitch)
    x2 = cp * x1 + sp * z1
    y2 = y1
    z2 = -sp * x1 + cp * z1
    # Rz(yaw) -> NED
    north = cy * x2 - sy * y2
    east = sy * x2 + cy * y2
    down = z2
    return np.column_stack((east, north, -down))
