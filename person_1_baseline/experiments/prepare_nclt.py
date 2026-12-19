"""Prepare a provisional GPS and antenna reference pair, without scoring."""
import hashlib
from pathlib import Path
import tarfile

import numpy as np

from .parameter_experiments import check_tracks

SESSION = "2012-01-08"
RAW = Path("data/raw/nclt") / SESSION
OUTPUT = Path("data/processed/nclt") / SESSION / "mode2"
SENSOR = RAW / "2012-01-08_sen.tar.gz"
POSE = RAW / "groundtruth_2012-01-08.csv"
HASHES = {
    SENSOR: "13a0d43bd41402a38bbedf7d59e4ebf37bb304f535fdae3e69828dac0f12414c",
    POSE: "4a4f3406026a3b65b858eb0a75e22a5192c209a67619cb301605de1333f8e941",
}


def north_east(lat, lon):
    """NCLT paper, equations 1-2 and Table 3. Input angles are radians."""
    lat0, lon0 = np.deg2rad([42.293227, -83.709657])
    a, b = 6378135.0, 6356750.0
    radius = np.hypot(a * np.cos(lat0), b * np.sin(lat0))
    north = np.sin(lat - lat0) * (a * b)**2 / radius**3
    east = np.sin(lon - lon0) * a**2 / radius * np.cos(lat0)
    return np.column_stack((north, east))


def antenna_xy(pose):
    """Rotate Table 4 Garmin offset into NED for the reference path only."""
    roll, pitch, yaw = pose[:, 4:7].T
    # Body offset (0, -0.25, -0.51) m. Apply Rx, then Ry, then Rz.
    y = -0.25 * np.cos(roll) + 0.51 * np.sin(roll)
    z = -0.25 * np.sin(roll) - 0.51 * np.cos(roll)
    x = np.sin(pitch) * z
    north = pose[:, 1] + np.cos(yaw) * x - np.sin(yaw) * y
    east = pose[:, 2] + np.sin(yaw) * x + np.cos(yaw) * y
    return np.column_stack((north, east))


def prepare(fixes, poses):
    """Keep the longest eligible mode-2 run by sample count, earliest on ties."""
    for stream in (fixes, poses):
        time = stream[:, 0]
        if len(time) < 2 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
            raise ValueError("Expected at least two strictly increasing timestamps")
    fixes = fixes[fixes[:, 1] == 2]
    t = fixes[:, 0].astype(np.int64)
    ref = poses[:, 0].astype(np.int64)
    right = np.searchsorted(ref, t).clip(1, len(ref) - 1)
    left = right - 1
    # Never bridge nonfinite poses, extrapolate or cross a reference outage.
    valid_pose = np.isfinite(poses).all(axis=1)
    valid = (t >= ref[0]) & (t <= ref[-1]) & np.isfinite(fixes[:, 3:5]).all(axis=1)
    valid &= valid_pose[left] & valid_pose[right] & (ref[right] - ref[left] <= 100_000)
    breaks = np.cumsum((~valid_pose) | (np.diff(ref, prepend=ref[0]) > 100_000))
    ids = np.flatnonzero(valid)
    split = ((np.diff(ids) > 1) | (np.diff(t[ids]) > 1_000_000)
             | (np.diff(breaks[right[ids]]) > 0))
    idx = max(np.split(ids, np.flatnonzero(split) + 1), key=len)
    if len(idx) < 2:
        raise ValueError("No usable contiguous overlap")
    lo, hi = left[idx], right[idx]
    weight = ((t[idx] - ref[lo]) / (ref[hi] - ref[lo]))[:, None]
    truth = (1 - weight) * antenna_xy(poses[lo]) + weight * antenna_xy(poses[hi])
    gps = north_east(fixes[idx, 3], fixes[idx, 4])
    origin = t[idx[0]]
    elapsed = (t[idx] - origin) / 1e6
    pair = check_tracks(np.column_stack((elapsed, gps)), np.column_stack((elapsed, truth)), 1)
    return pair[0], pair[1], origin


def main(output=OUTPUT):
    for path, expected in HASHES.items():
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected SHA-256 for {path}")
    with tarfile.open(SENSOR) as archive:
        with archive.extractfile(f"{SESSION}/gps.csv") as source:
            fixes = np.loadtxt(source, delimiter=",")
    poses = np.loadtxt(POSE, delimiter=",")
    gps, truth, origin = prepare(fixes, poses)
    output.mkdir(parents=True, exist_ok=True)
    for name, track in (("gps", gps), ("truth", truth)):
        np.savetxt(output / f"{name}.csv", track, delimiter=",", header="timestamp,x,y",
                   comments="", fmt=["%.6f", "%.12f", "%.12f"])
    (output / "origin_us.txt").write_text(f"{origin}\n", encoding="ascii")


if __name__ == "__main__":
    main()
