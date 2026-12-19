"""Strict CSV loaders for the shared GPS sensor fusion trajectory format.

Follows integration/README.md:
- gps.csv:          header `timestamp,x,y`, shape (N, 3), float64
- acceleration.csv: header `timestamp,ax,ay`, shape (M, 3), float64
- reference.csv:    header `timestamp,x,y`, shape (K, 3), float64
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def _load_stream_csv(
    path: str | Path,
    expected_header: list[str],
    *,
    allow_empty: bool = False,
    allow_nonfinite_values: bool = False,
) -> np.ndarray:
    """Read a headered 3-column numeric CSV without sorting or dropping rows."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        header = next(reader, None)
        if header != expected_header:
            raise ValueError(
                f"{file_path}: expected header {','.join(expected_header)}, got {header}"
            )
        rows = list(reader)

    if not rows:
        if allow_empty:
            return np.empty((0, 3), dtype=np.float64)
        raise ValueError(f"{file_path}: expected at least one data row.")

    try:
        data = np.array(rows, dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"{file_path}: non-numeric data encountered.") from exc

    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(f"{file_path}: expected 3 columns per row, got shape {data.shape}.")
    if not np.isfinite(data[:, 0]).all():
        raise ValueError(f"{file_path}: timestamps must be finite.")
    if not allow_nonfinite_values and not np.isfinite(data[:, 1:]).all():
        raise ValueError(f"{file_path}: values must be finite.")
    if np.any(data[1:, 0] <= data[:-1, 0]):
        raise ValueError(f"{file_path}: timestamps must be strictly increasing.")
    return data


def load_gps_csv(path: str | Path, *, allow_nonfinite_values: bool = False) -> np.ndarray:
    """Load `gps.csv` with columns `timestamp,x,y` (east, north in metres)."""
    return _load_stream_csv(
        path,
        ["timestamp", "x", "y"],
        allow_nonfinite_values=allow_nonfinite_values,
    )


def load_acceleration_csv(
    path: str | Path, *, allow_nonfinite_values: bool = False
) -> np.ndarray:
    """Load `acceleration.csv` with columns `timestamp,ax,ay` (m/s^2, ENU)."""
    return _load_stream_csv(
        path,
        ["timestamp", "ax", "ay"],
        allow_nonfinite_values=allow_nonfinite_values,
    )


def load_reference_csv(
    path: str | Path, *, allow_nonfinite_values: bool = False
) -> np.ndarray:
    """Load `reference.csv` with columns `timestamp,x,y` (east, north in metres)."""
    return _load_stream_csv(
        path,
        ["timestamp", "x", "y"],
        allow_nonfinite_values=allow_nonfinite_values,
    )


def save_stream_csv(
    path: str | Path,
    data: np.ndarray,
    header: tuple[str, str, str] = ("timestamp", "x", "y"),
) -> None:
    """Write a 3-column float64 stream CSV with consistent precision."""
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected shape (N, 3), got {arr.shape}")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        out_path,
        arr,
        delimiter=",",
        header=",".join(header),
        comments="",
        fmt=["%.6f", "%.12f", "%.12f"],
    )


def load_origin_us(path: str | Path) -> int:
    """Read an integer microsecond time origin from `origin_us.txt`."""
    return int(Path(path).read_text(encoding="ascii").strip())


def load_segment_dir(
    folder: str | Path,
    *,
    require_acceleration: bool = False,
) -> dict[str, np.ndarray | int | None]:
    """Load a standardized segment directory (`gps.csv`, optional `acceleration.csv`, `reference.csv`)."""
    root = Path(folder)
    gps = load_gps_csv(root / "gps.csv")
    ref_path = root / "reference.csv"
    if not ref_path.exists():
        # Support Person 1's provisional filename `truth.csv` if present.
        ref_path = root / "truth.csv"
    reference = load_reference_csv(ref_path)

    accel_path = root / "acceleration.csv"
    if accel_path.exists():
        acceleration: np.ndarray | None = load_acceleration_csv(accel_path)
    elif require_acceleration:
        raise FileNotFoundError(f"Required acceleration file not found: {accel_path}")
    else:
        acceleration = None

    origin_path = root / "origin_us.txt"
    origin_us = load_origin_us(origin_path) if origin_path.exists() else None
    return {
        "gps": gps,
        "acceleration": acceleration,
        "reference": reference,
        "origin_us": origin_us,
    }
