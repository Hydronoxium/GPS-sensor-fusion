"""Prepare an ENU NCLT segment with GPS, reference, and IMU acceleration.

Reads the NED pilot outputs from `data/processed/nclt/2012-01-08/mode2/`
and extracts `ms25.csv` + `ms25_euler.csv` from the raw NCLT sensor archive
to produce an ENU-aligned segment directory compatible with `common.data_loader`
and `person_4_evaluation.experiments.evaluate_all`.
"""

from __future__ import annotations

from pathlib import Path
import tarfile

import numpy as np

from common.coordinate_transforms import ned_to_enu
from common.data_loader import (
    load_gps_csv,
    load_origin_us,
    load_reference_csv,
    save_stream_csv,
)

RAW_ARCHIVE = Path("data/raw/nclt/2012-01-08/2012-01-08_sen.tar.gz")
MODE2_DIR = Path("data/processed/nclt/2012-01-08/mode2")
ENU_DIR = Path("data/processed/nclt/2012-01-08/enu_mode2")


def _rotate_body_to_ned(
    f_body: np.ndarray, roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray
) -> np.ndarray:
    """Vectorized Rz(yaw) @ Ry(pitch) @ Rx(roll) @ f_body for (N, 3) vectors."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    fx, fy, fz = f_body[:, 0], f_body[:, 1], f_body[:, 2]

    # Rx(roll) @ f
    x1 = fx
    y1 = cr * fy - sr * fz
    z1 = sr * fy + cr * fz

    # Ry(pitch) @ v1
    x2 = cp * x1 + sp * z1
    y2 = y1
    # z2 = -sp * x1 + cp * z1  (not needed for horizontal NED components)

    # Rz(yaw) @ v2 -> [north, east]
    north = cy * x2 - sy * y2
    east = sy * x2 + cy * y2
    return np.column_stack([north, east])


def _filter_min_dt(timestamps: np.ndarray, min_dt_s: float = 0.05) -> np.ndarray:
    """Return boolean mask keeping samples separated by at least `min_dt_s`."""
    keep = np.zeros(len(timestamps), dtype=bool)
    last_t = -np.inf
    for i, t in enumerate(timestamps):
        if t - last_t >= min_dt_s:
            keep[i] = True
            last_t = float(t)
    return keep


def prepare_nclt_enu(
    raw_archive: Path = RAW_ARCHIVE,
    mode2_dir: Path = MODE2_DIR,
    output_dir: Path = ENU_DIR,
    min_gps_dt_s: float = 0.05,
) -> Path:
    """Convert `mode2` NED files to ENU and extract ENU `acceleration.csv`."""
    gps_ned = load_gps_csv(mode2_dir / "gps.csv")
    ref_ned = load_reference_csv(mode2_dir / "truth.csv")
    origin_us = load_origin_us(mode2_dir / "origin_us.txt")

    keep = _filter_min_dt(gps_ned[:, 0], min_dt_s=min_gps_dt_s)
    gps_ned = gps_ned[keep]
    ref_ned = ref_ned[keep]

    gps_enu = np.column_stack([gps_ned[:, 0], ned_to_enu(gps_ned[:, 1:3])])
    ref_enu = np.column_stack([ref_ned[:, 0], ned_to_enu(ref_ned[:, 1:3])])

    t_start = float(gps_enu[0, 0]) - 0.5
    t_end = float(gps_enu[-1, 0]) + 0.5

    with tarfile.open(raw_archive, "r:gz") as tf:
        ms25_member = next(m for m in tf.getmembers() if m.name.endswith("/ms25.csv"))
        euler_member = next(m for m in tf.getmembers() if m.name.endswith("/ms25_euler.csv"))

        with tf.extractfile(ms25_member) as f_ms25:  # type: ignore[arg-type]
            ms25 = np.loadtxt(f_ms25, delimiter=",", dtype=np.float64)
        with tf.extractfile(euler_member) as f_euler:  # type: ignore[arg-type]
            euler = np.loadtxt(f_euler, delimiter=",", dtype=np.float64)

    t_ms25 = (ms25[:, 0] - origin_us) * 1e-6
    t_euler = (euler[:, 0] - origin_us) * 1e-6

    # Ensure strictly increasing timestamps for interpolation & loader validation
    _, ms_keep = np.unique(t_ms25, return_index=True)
    t_ms25 = t_ms25[ms_keep]
    f_body = ms25[ms_keep, 4:7]

    _, eu_keep = np.unique(t_euler, return_index=True)
    t_euler = t_euler[eu_keep]
    rpy = euler[eu_keep, 1:4]

    # Slice to the segment window (keeping at least one sample <= gps[0, 0])
    win = (t_ms25 >= t_start) & (t_ms25 <= t_end)
    t_acc = t_ms25[win]
    f_win = f_body[win]

    # Interpolate unwrapped Euler angles onto accelerometer timestamps
    roll = np.interp(t_acc, t_euler, np.unwrap(rpy[:, 0]))
    pitch = np.interp(t_acc, t_euler, np.unwrap(rpy[:, 1]))
    yaw = np.interp(t_acc, t_euler, np.unwrap(rpy[:, 2]))

    a_ned_horiz = _rotate_body_to_ned(f_win, roll, pitch, yaw)
    a_enu_horiz = ned_to_enu(a_ned_horiz)
    accel_enu = np.column_stack([t_acc, a_enu_horiz])

    output_dir.mkdir(parents=True, exist_ok=True)
    save_stream_csv(output_dir / "gps.csv", gps_enu, header=("timestamp", "x", "y"))
    save_stream_csv(output_dir / "reference.csv", ref_enu, header=("timestamp", "x", "y"))
    save_stream_csv(
        output_dir / "acceleration.csv", accel_enu, header=("timestamp", "ax", "ay")
    )
    (output_dir / "origin_us.txt").write_text(f"{origin_us}\n", encoding="ascii")

    print(
        f"Prepared ENU segment at {output_dir}: "
        f"gps={len(gps_enu)}, reference={len(ref_enu)}, accel={len(accel_enu)}"
    )
    return output_dir


if __name__ == "__main__":
    prepare_nclt_enu()
