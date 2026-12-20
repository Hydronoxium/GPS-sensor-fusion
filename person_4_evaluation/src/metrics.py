"""Accuracy, error distribution, and lag metrics for 2D trajectory tracking."""

from __future__ import annotations

from typing import Any

import numpy as np


def radial_errors(estimated_xy: np.ndarray, reference_xy: np.ndarray) -> np.ndarray:
    """Return per-timestamp Euclidean position error in metres."""
    est = np.asarray(estimated_xy, dtype=np.float64)
    ref = np.asarray(reference_xy, dtype=np.float64)
    if est.shape != ref.shape or est.ndim != 2 or est.shape[1] != 2:
        raise ValueError(f"Expected matching (N, 2) position arrays, got {est.shape} vs {ref.shape}")
    if len(est) == 0:
        raise ValueError("Cannot score empty position arrays.")
    if not (np.isfinite(est).all() and np.isfinite(ref).all()):
        raise ValueError("Positions must be finite before scoring.")
    return np.hypot(est[:, 0] - ref[:, 0], est[:, 1] - ref[:, 1])


def warmup_mask(timestamps: np.ndarray, *, warmup_s: float = 0.0) -> np.ndarray:
    """Return boolean mask keeping samples at `t >= t[0] + warmup_s`."""
    t = np.asarray(timestamps, dtype=np.float64)
    if t.ndim != 1 or len(t) == 0:
        raise ValueError("timestamps must be a nonempty 1D array.")
    if not np.isfinite(warmup_s) or warmup_s < 0.0:
        raise ValueError("warmup_s must be finite and non-negative.")
    return t >= (t[0] + warmup_s - 4.0 * np.spacing(max(1.0, float(np.max(np.abs(t))))))


def compute_error_metrics(
    estimated_xy: np.ndarray,
    reference_xy: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Compute radial accuracy metrics on one shared scoring mask."""
    est = np.asarray(estimated_xy, dtype=np.float64)
    ref = np.asarray(reference_xy, dtype=np.float64)
    errs = radial_errors(est, ref)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != (len(errs),):
            raise ValueError(f"mask shape {m.shape} does not match length {len(errs)}")
        if not np.any(m):
            raise ValueError("Scoring mask left zero samples.")
        errs = errs[m]
        est_m, ref_m = est[m], ref[m]
    else:
        est_m, ref_m = est, ref

    diff = est_m - ref_m
    return {
        "samples": int(len(errs)),
        "rmse_m": float(np.sqrt(np.mean(errs**2))),
        "mean_error_m": float(np.mean(errs)),
        "median_error_m": float(np.median(errs)),
        "p95_error_m": float(np.percentile(errs, 95)),
        "max_error_m": float(np.max(errs)),
        "rmse_east_m": float(np.sqrt(np.mean(diff[:, 0] ** 2))),
        "rmse_north_m": float(np.sqrt(np.mean(diff[:, 1] ** 2))),
    }


def checkpoint_crossing_delay_s(
    timestamps: np.ndarray,
    values: np.ndarray,
    reference_values: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Measure time delay (estimate - reference) to first reach `threshold`.

    Uses linear interpolation between adjacent samples. Never treats an
    unreached crossing as zero delay.
    """
    t = np.asarray(timestamps, dtype=np.float64)
    est = np.asarray(values, dtype=np.float64)
    ref = np.asarray(reference_values, dtype=np.float64)
    if t.ndim != 1 or est.shape != t.shape or ref.shape != t.shape:
        raise ValueError("timestamps, values, and reference_values must have matching 1D shape.")

    def _first_crossing(sig: np.ndarray) -> float | None:
        idx = np.flatnonzero(sig >= threshold)
        if idx.size == 0:
            return None
        i = int(idx[0])
        if i == 0:
            return float(t[0])
        y0, y1 = float(sig[i - 1]), float(sig[i])
        if y1 == y0:
            return float(t[i])
        alpha = (threshold - y0) / (y1 - y0)
        return float(t[i - 1] + alpha * (t[i] - t[i - 1]))

    t_ref = _first_crossing(ref)
    t_est = _first_crossing(est)
    if t_ref is None:
        return {"status": "reference_unreached", "delay_s": None, "t_ref_s": None, "t_est_s": t_est}
    if t_est is None:
        return {"status": "estimate_unreached", "delay_s": None, "t_ref_s": t_ref, "t_est_s": None}
    return {
        "status": "ok",
        "delay_s": float(t_est - t_ref),
        "t_ref_s": t_ref,
        "t_est_s": t_est,
    }


def estimate_mean_lag_samples(
    estimated_xy: np.ndarray,
    reference_xy: np.ndarray,
    *,
    max_lag: int = 20,
) -> int:
    """Estimate integer sample lag minimizing mean squared error on uniform tracks.

    Positive lag means the estimate trails behind the reference.
    """
    est = np.asarray(estimated_xy, dtype=np.float64)
    ref = np.asarray(reference_xy, dtype=np.float64)
    if est.shape != ref.shape or est.ndim != 2 or est.shape[1] != 2:
        raise ValueError("Expected matching (N, 2) arrays.")
    n = len(est)
    limit = min(int(max_lag), n - 2)
    best_lag = 0
    best_mse = float("inf")
    for lag in range(0, limit + 1):
        # Shift estimate backward by `lag` to test whether est[k + lag] matches ref[k].
        diff = est[lag:] - ref[: n - lag]
        mse = float(np.mean(diff[:, 0] ** 2 + diff[:, 1] ** 2))
        if mse < best_mse:
            best_mse = mse
            best_lag = lag
    return best_lag
