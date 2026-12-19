"""Shared preprocessing, gap splitting, and reference alignment.

Implements the fair-evaluation rules in integration/README.md:
- Never extrapolate reference positions outside valid coverage.
- Never silently bridge outages longer than the agreed gap limit.
- Never replace missing acceleration with zero.
- Never pass reference data into filter calls.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PreparedSegment:
    """One continuous, aligned evaluation segment in ENU metres."""

    gps: np.ndarray           # (N, 3) [t, x_east, y_north]
    reference: np.ndarray     # (N, 3) [t, x_east, y_north] aligned to gps[:, 0]
    acceleration: np.ndarray | None  # (M, 3) [t, ax_east, ay_north] or None
    time_origin_s: float = 0.0


def validate_stream(stream: np.ndarray, name: str = "stream", *, allow_empty: bool = False) -> np.ndarray:
    """Validate a finite (N, 3) float64 stream with strictly increasing timestamps."""
    arr = np.asarray(stream, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name}: expected shape (N, 3), got {arr.shape}")
    if len(arr) == 0:
        if allow_empty:
            return arr.copy()
        raise ValueError(f"{name}: array must be nonempty.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name}: timestamps and values must be finite.")
    if np.any(arr[1:, 0] <= arr[:-1, 0]):
        raise ValueError(f"{name}: timestamps must be strictly increasing.")
    return arr.copy()


def split_continuous_indices(timestamps: np.ndarray, max_gap_s: float) -> list[np.ndarray]:
    """Return index arrays for maximal contiguous runs with consecutive dt <= max_gap_s."""
    t = np.asarray(timestamps, dtype=np.float64)
    if t.ndim != 1 or len(t) == 0:
        raise ValueError("timestamps must be a nonempty 1D array.")
    if not np.isfinite(max_gap_s) or max_gap_s <= 0.0:
        raise ValueError("max_gap_s must be finite and positive.")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("timestamps must be strictly increasing.")
    tolerance = 4.0 * np.spacing(max(1.0, float(np.max(np.abs(t)))))
    breaks = np.flatnonzero(np.diff(t) > max_gap_s + tolerance) + 1
    return np.split(np.arange(len(t)), breaks)


def interpolate_reference(
    gps_timestamps: np.ndarray,
    reference: np.ndarray,
    *,
    max_ref_gap_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate reference (x, y) onto GPS timestamps without extrapolation.

    Returns
    -------
    aligned_xy : (N, 2) float64 array (NaN where reference coverage is invalid)
    valid_mask : (N,) bool array indicating timestamps with valid reference brackets
    """
    t = np.asarray(gps_timestamps, dtype=np.float64)
    ref = validate_stream(reference, name="reference")
    if t.ndim != 1 or len(t) == 0:
        raise ValueError("gps_timestamps must be a nonempty 1D array.")
    if not np.isfinite(max_ref_gap_s) or max_ref_gap_s <= 0.0:
        raise ValueError("max_ref_gap_s must be finite and positive.")

    ref_t = ref[:, 0]
    ref_xy = ref[:, 1:]
    n = len(t)
    aligned = np.full((n, 2), np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)

    if len(ref_t) == 1:
        exact = t == ref_t[0]
        aligned[exact] = ref_xy[0]
        valid[exact] = True
        return aligned, valid

    right = np.searchsorted(ref_t, t).clip(1, len(ref_t) - 1)
    left = right - 1
    in_bounds = (t >= ref_t[0]) & (t <= ref_t[-1])
    gap_ok = (ref_t[right] - ref_t[left]) <= (
        max_ref_gap_s + 4.0 * np.spacing(max(1.0, float(np.max(np.abs(ref_t)))))
    )
    exact_left = t == ref_t[left]
    exact_right = t == ref_t[right]
    mask = in_bounds & (gap_ok | exact_left | exact_right)

    idx = np.flatnonzero(mask)
    lo, hi = left[idx], right[idx]
    denom = ref_t[hi] - ref_t[lo]
    w = np.where(denom > 0.0, (t[idx] - ref_t[lo]) / denom, 0.0)[:, None]
    aligned[idx] = (1.0 - w) * ref_xy[lo] + w * ref_xy[hi]
    valid[idx] = True
    return aligned, valid


def check_aligned_pair(
    gps: np.ndarray,
    reference: np.ndarray,
    *,
    max_gap_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate an already-aligned (gps, reference) pair on identical timestamps."""
    g = validate_stream(gps, name="gps")
    r = validate_stream(reference, name="reference")
    if not np.array_equal(g[:, 0], r[:, 0]):
        raise ValueError("GPS and reference timestamps must match exactly.")
    if max_gap_s is not None:
        if not np.isfinite(max_gap_s) or max_gap_s <= 0.0:
            raise ValueError("max_gap_s must be finite and positive.")
        tol = 4.0 * np.spacing(max(1.0, float(np.max(np.abs(g[:, 0])))))
        gaps = np.flatnonzero(np.diff(g[:, 0]) > max_gap_s + tol)
        if gaps.size:
            raise ValueError(
                f"Gap exceeds max_gap_s ({max_gap_s} s) after sample {gaps[0] + 1}."
            )
    return g, r


def prepare_segments(
    gps: np.ndarray,
    reference: np.ndarray,
    *,
    acceleration: np.ndarray | None = None,
    max_gps_gap_s: float = 1.0,
    max_ref_gap_s: float = 0.2,
    min_segment_samples: int = 2,
) -> list[PreparedSegment]:
    """Split raw GPS, reference, and optional acceleration into clean ENU segments.

    Ensures all timestamps are shifted to a shared session origin, GPS gaps and
    reference coverage breaks split segments cleanly, and acceleration (if given)
    covers the start of each segment without future-sample backfilling.
    """
    g = validate_stream(gps, name="gps")
    r = validate_stream(reference, name="reference")
    acc = validate_stream(acceleration, name="acceleration") if acceleration is not None else None

    aligned_xy, ref_valid = interpolate_reference(
        g[:, 0], r, max_ref_gap_s=max_ref_gap_s
    )
    if not np.any(ref_valid):
        return []

    origin = float(g[np.flatnonzero(ref_valid)[0], 0])
    valid_ids = np.flatnonzero(ref_valid)
    t = g[:, 0]
    tol = 4.0 * np.spacing(max(1.0, float(np.max(np.abs(t)))))
    split_points = np.flatnonzero(
        (np.diff(valid_ids) > 1) | (np.diff(t[valid_ids]) > max_gps_gap_s + tol)
    ) + 1

    segments: list[PreparedSegment] = []
    for idx in np.split(valid_ids, split_points):
        if len(idx) < min_segment_samples:
            continue
        t_seg = g[idx, 0] - origin
        g_seg = np.column_stack((t_seg, g[idx, 1:]))
        r_seg = np.column_stack((t_seg, aligned_xy[idx]))

        acc_seg: np.ndarray | None = None
        if acc is not None:
            t_start, t_end = g[idx[0], 0], g[idx[-1], 0]
            # Include latest sample at or before t_start (for zero-order hold) through t_end.
            start_pos = int(np.searchsorted(acc[:, 0], t_start, side="right")) - 1
            if start_pos < 0:
                continue  # No causal IMU sample at or before segment start.
            end_pos = int(np.searchsorted(acc[:, 0], t_end, side="right"))
            acc_seg = np.column_stack((acc[start_pos:end_pos, 0] - origin, acc[start_pos:end_pos, 1:]))

        segments.append(
            PreparedSegment(
                gps=g_seg,
                reference=r_seg,
                acceleration=acc_seg,
                time_origin_s=origin,
            )
        )
    return segments


def train_eval_split(
    segment: PreparedSegment,
    *,
    tuning_fraction: float = 0.4,
) -> tuple[PreparedSegment, PreparedSegment]:
    """Split a continuous segment into disjoint tuning and evaluation halves."""
    if not (0.1 <= tuning_fraction <= 0.9):
        raise ValueError("tuning_fraction must be between 0.1 and 0.9.")
    n = len(segment.gps)
    split = int(np.floor(n * tuning_fraction))
    if split < 2 or (n - split) < 2:
        raise ValueError("Segment too short to split into tuning and evaluation parts.")

    def _slice_acc(t_start: float, t_end: float) -> np.ndarray | None:
        if segment.acceleration is None:
            return None
        acc = segment.acceleration
        lo = int(np.searchsorted(acc[:, 0], t_start, side="right")) - 1
        lo = max(lo, 0)
        hi = int(np.searchsorted(acc[:, 0], t_end, side="right"))
        return acc[lo:hi].copy()

    tune = PreparedSegment(
        gps=segment.gps[:split].copy(),
        reference=segment.reference[:split].copy(),
        acceleration=_slice_acc(segment.gps[0, 0], segment.gps[split - 1, 0]),
        time_origin_s=segment.time_origin_s,
    )
    eval_seg = PreparedSegment(
        gps=segment.gps[split:].copy(),
        reference=segment.reference[split:].copy(),
        acceleration=_slice_acc(segment.gps[split, 0], segment.gps[-1, 0]),
        time_origin_s=segment.time_origin_s,
    )
    return tune, eval_seg
