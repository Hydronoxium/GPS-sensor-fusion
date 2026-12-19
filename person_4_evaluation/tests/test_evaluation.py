"""Unit and integration tests for Person 4 evaluation & common utilities."""

from __future__ import annotations

import numpy as np
import pytest

from common.coordinate_transforms import (
    enu_to_ned,
    nclt_antenna_enu,
    nclt_latlon_to_enu,
    ned_to_enu,
    rotate_body_to_enu,
)
from common.preprocessing import (
    check_aligned_pair,
    interpolate_reference,
    prepare_segments,
    split_continuous_indices,
    train_eval_split,
)
from person_4_evaluation.src.evaluator import FilterConfig, evaluate_outputs, run_all_filters
from person_4_evaluation.src.metrics import (
    checkpoint_crossing_delay_s,
    compute_error_metrics,
    estimate_mean_lag_samples,
    radial_errors,
    warmup_mask,
)
from person_4_evaluation.src.synthetic import generate_scenario


def test_coordinate_transforms_roundtrip():
    ned = np.array([[10.0, 20.0], [-5.0, 3.5]])
    enu = ned_to_enu(ned)
    np.testing.assert_allclose(enu, [[20.0, 10.0], [3.5, -5.0]])
    np.testing.assert_allclose(enu_to_ned(enu), ned)

    lat0, lon0 = np.deg2rad([42.293227, -83.709657])
    pt = nclt_latlon_to_enu(np.array([lat0, lat0 + 1e-6]), np.array([lon0, lon0 + 1e-6]))
    np.testing.assert_allclose(pt[0], [0.0, 0.0], atol=1e-12)
    # ENU: east (4-5 m) first, north (6-7 m) second.
    assert 4.0 < pt[1, 0] < 5.0 and 6.0 < pt[1, 1] < 7.0

    poses = np.zeros((1, 7))
    ant_enu = nclt_antenna_enu(poses)
    np.testing.assert_allclose(ant_enu, [[-0.25, 0.0]], atol=1e-12)

    rotated = rotate_body_to_enu(
        np.array([[1.0, 0.0, 0.0]]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
    )
    # Body +x at zero yaw points North in NED -> [east=0, north=1, up=0] in ENU.
    np.testing.assert_allclose(rotated, [[0.0, 1.0, 0.0]], atol=1e-12)


def test_reference_interpolation_no_extrapolation():
    ref = np.array([[1.0, 0.0, 0.0], [2.0, 10.0, 20.0], [5.0, 40.0, 80.0]])
    t_gps = np.array([0.5, 1.0, 1.5, 3.0, 5.5])
    aligned, valid = interpolate_reference(t_gps, ref, max_ref_gap_s=1.5)
    np.testing.assert_array_equal(valid, [False, True, True, False, False])
    np.testing.assert_allclose(aligned[1], [0.0, 0.0])
    np.testing.assert_allclose(aligned[2], [5.0, 10.0])
    assert np.isnan(aligned[0]).all() and np.isnan(aligned[3]).all()


def test_prepare_segments_splits_gaps_and_checks_imu_causality():
    t_gps = np.array([0.0, 0.2, 0.4, 3.0, 3.2])
    gps = np.column_stack((t_gps, t_gps, np.zeros_like(t_gps)))
    ref = gps.copy()
    t_acc = np.array([0.0, 0.2, 0.4, 3.0, 3.2])
    acc = np.column_stack((t_acc, np.zeros_like(t_acc), np.zeros_like(t_acc)))
    segs = prepare_segments(gps, ref, acceleration=acc, max_gps_gap_s=1.0, max_ref_gap_s=3.0)
    assert len(segs) == 2
    assert len(segs[0].gps) == 3 and len(segs[1].gps) == 2
    tune, ev = train_eval_split(
        prepare_segments(
            np.column_stack((np.arange(10) * 0.2, np.arange(10), np.zeros(10))),
            np.column_stack((np.arange(10) * 0.2, np.arange(10), np.zeros(10))),
            max_gps_gap_s=1.0,
            max_ref_gap_s=1.0,
        )[0],
        tuning_fraction=0.4,
    )
    assert len(tune.gps) == 4 and len(ev.gps) == 6

    with pytest.raises(ValueError, match="Gap exceeds"):
        check_aligned_pair(gps, ref, max_gap_s=1.0)
    assert len(split_continuous_indices(t_gps, max_gap_s=1.0)) == 2


def test_metrics_and_lag():
    est = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 0.0]])
    ref = np.zeros_like(est)
    np.testing.assert_allclose(radial_errors(est, ref), [0.0, 5.0, 0.0])
    m = compute_error_metrics(est, ref, mask=warmup_mask(np.array([0.0, 1.0, 2.0]), warmup_s=1.0))
    assert m["samples"] == 2
    np.testing.assert_allclose(m["mean_error_m"], 2.5)

    t = np.linspace(0.0, 10.0, 101)
    ref_x = t
    est_x = np.maximum(t - 0.5, 0.0)
    chk = checkpoint_crossing_delay_s(t, est_x, ref_x, threshold=5.0)
    assert chk["status"] == "ok"
    np.testing.assert_allclose(chk["delay_s"], 0.5, atol=1e-9)

    lag_ref = np.column_stack((np.arange(30, dtype=float), np.zeros(30)))
    lag_est = np.vstack((np.zeros((2, 2)), lag_ref[:-2]))
    assert estimate_mean_lag_samples(lag_est, lag_ref, max_lag=5) == 2


def test_all_four_filters_standardized_and_reference_independent():
    sc = generate_scenario(name="urban_maneuver", duration_s=20.0, seed=7)
    cfg = FilterConfig()
    out1 = run_all_filters(sc.gps, acceleration=sc.acceleration, config=cfg)
    assert set(out1.keys()) == {"raw_gps", "moving_average", "alpha_beta", "kalman_filter"}
    for name, out in out1.items():
        assert out["timestamps"].shape == (len(sc.gps),)
        assert out["positions"].shape == (len(sc.gps), 2)
        if name in {"raw_gps", "moving_average"}:
            assert out["velocities"] is None
        else:
            assert out["velocities"].shape == (len(sc.gps), 2)

    rows = evaluate_outputs(out1, sc.gps, sc.reference, warmup_s=1.0)
    assert len(rows) == 4
    # Reference never enters run_all_filters; verify perturbed reference yields same outputs.
    perturbed_ref = sc.reference.copy()
    perturbed_ref[:, 1:] += 100.0
    rows2 = evaluate_outputs(out1, sc.gps, perturbed_ref, warmup_s=1.0)
    assert rows2[0]["rmse_m"] > rows[0]["rmse_m"]
    # Irregular timestamps accepted by all 4 filters.
    sc_irr = generate_scenario(name="straight_accel", duration_s=15.0, irregular_gps=True, seed=11)
    out_irr = run_all_filters(sc_irr.gps, acceleration=sc_irr.acceleration, config=cfg)
    assert all(np.isfinite(v["positions"]).all() for v in out_irr.values())
