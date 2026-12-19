"""Standardized four-method evaluation harness.

Calls every team filter strictly through the shared integration/README.md
contract without passing any reference timestamps, positions, or flags.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from common.preprocessing import check_aligned_pair
from person_1_baseline.src import moving_average, raw_gps
from person_2_alpha_beta.src import alpha_beta
from person_3_kalman.src import kalman_filter
from person_4_evaluation.src.metrics import (
    compute_error_metrics,
    estimate_mean_lag_samples,
    warmup_mask,
)


@dataclass(frozen=True)
class FilterConfig:
    """Default tunable parameters for the four-method comparison."""

    ma_window: int = 5
    ab_alpha: float = 0.5
    ab_beta: float = 0.15
    kf_process_noise_std: float = 0.6
    kf_gps_noise_std: float = 3.0
    kf_initial_pos_var: float = 9.0
    kf_initial_vel_var: float = 4.0
    kf_accel_bias: tuple[float, float] = (0.0, 0.0)


def run_all_filters(
    gps: np.ndarray,
    *,
    acceleration: np.ndarray | None = None,
    config: FilterConfig = FilterConfig(),
) -> dict[str, dict[str, Any]]:
    """Run all four standardized filters on identical read-only GPS observations."""
    gps_ro = np.array(gps, dtype=np.float64, copy=True)
    gps_ro.setflags(write=False)

    acc_ro = None
    if acceleration is not None:
        acc_ro = np.array(acceleration, dtype=np.float64, copy=True)
        acc_ro.setflags(write=False)

    outputs: dict[str, dict[str, Any]] = {
        "raw_gps": raw_gps.run_filter_standard(gps_ro),
        "moving_average": moving_average.run_filter_standard(
            gps_ro, window=config.ma_window
        ),
        "alpha_beta": alpha_beta.run_filter(
            gps_ro, alpha=config.ab_alpha, beta=config.ab_beta
        ),
        "kalman_filter": kalman_filter.run_filter_standard(
            gps_ro,
            acceleration=acc_ro,
            process_noise_std=config.kf_process_noise_std,
            gps_noise_std=config.kf_gps_noise_std,
            initial_pos_var=config.kf_initial_pos_var,
            initial_vel_var=config.kf_initial_vel_var,
            accel_bias=config.kf_accel_bias,
        ),
    }

    expected_t = gps[:, 0]
    for name, out in outputs.items():
        if not np.array_equal(out["timestamps"], expected_t):
            raise RuntimeError(f"{name} returned mismatched timestamps.")
        if out["positions"].shape != (len(expected_t), 2):
            raise RuntimeError(f"{name} returned invalid positions shape {out['positions'].shape}.")
        if not np.isfinite(out["positions"]).all():
            raise RuntimeError(f"{name} returned nonfinite positions.")
    return outputs


def evaluate_outputs(
    outputs: dict[str, dict[str, Any]],
    gps: np.ndarray,
    reference: np.ndarray,
    *,
    warmup_s: float = 0.0,
    max_gap_s: float | None = None,
    compute_lag: bool = True,
) -> list[dict[str, Any]]:
    """Score every method output on one shared reference and warm-up mask."""
    _, ref = check_aligned_pair(gps, reference, max_gap_s=max_gap_s)
    mask = warmup_mask(ref[:, 0], warmup_s=warmup_s)
    ref_xy = ref[:, 1:]

    rows: list[dict[str, Any]] = []
    for method, out in outputs.items():
        if not np.array_equal(out["timestamps"], ref[:, 0]):
            raise ValueError(f"{method}: output timestamps do not match reference.")
        metrics = compute_error_metrics(out["positions"], ref_xy, mask=mask)
        row: dict[str, Any] = {
            "method": method,
            **metrics,
        }
        if compute_lag:
            row["estimated_lag_samples"] = estimate_mean_lag_samples(
                out["positions"][mask], ref_xy[mask]
            )
        rows.append(row)
    return rows
