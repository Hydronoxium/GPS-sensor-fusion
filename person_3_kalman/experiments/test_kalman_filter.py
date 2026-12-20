"""Unit tests for the first-principles Constant-Velocity Kalman Filter."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kalman_filter import ConstantVelocityKalmanFilter, run_filter  # noqa: E402


def test_constant_velocity_deterministic():
    """With exact initial velocity and noise-free constant-velocity GPS, error is ~0."""
    t = np.arange(0.0, 10.0, 0.5)
    vx, vy = 2.0, -1.5
    x = 5.0 + vx * t
    y = -3.0 + vy * t
    gps = {"timestamp": t, "x": x, "y": y}

    res = run_filter(
        gps,
        initial_velocity=(vx, vy),
        gps_noise_std=0.1,
        process_noise_std=0.01,
        return_diagnostics=True,
    )

    np.testing.assert_allclose(res.positions[:, 0], x, atol=1e-9)
    np.testing.assert_allclose(res.positions[:, 1], y, atol=1e-9)
    np.testing.assert_allclose(res.velocities[:, 0], vx, atol=1e-9)
    np.testing.assert_allclose(res.velocities[:, 1], vy, atol=1e-9)


def test_constant_acceleration_with_accel_input():
    """With constant acceleration input, x(t) = x0 + v0*t + 0.5*a*t^2 is tracked exactly."""
    t = np.arange(0.0, 5.0, 0.1)
    ax, ay = 1.2, -0.4
    vx0, vy0 = 0.5, 1.0
    x = vx0 * t + 0.5 * ax * t**2
    y = vy0 * t + 0.5 * ay * t**2

    gps = np.column_stack([t, x, y])
    accel = np.column_stack([t, np.full_like(t, ax), np.full_like(t, ay)])

    res = run_filter(
        gps,
        accel_data=accel,
        initial_velocity=(vx0, vy0),
        gps_noise_std=0.1,
        process_noise_std=0.01,
        return_diagnostics=True,
    )

    np.testing.assert_allclose(res.positions, np.column_stack([x, y]), atol=1e-9)


def test_missing_gps_fixes_predict_only():
    """NaN GPS rows should trigger predict-only steps without NaN outputs."""
    t_gps = np.arange(0.0, 4.0, 1.0)
    x_true = 2.0 * t_gps
    y_true = 1.0 * t_gps

    x_meas = x_true.copy()
    y_meas = y_true.copy()
    x_meas[1:3] = np.nan
    y_meas[1:3] = np.nan

    gps = {"timestamp": t_gps, "x": x_meas, "y": y_meas}
    res = run_filter(gps, initial_velocity=(2.0, 1.0), return_diagnostics=True)

    assert not np.isnan(res.positions).any()
    np.testing.assert_allclose(res.positions, np.column_stack([x_true, y_true]), atol=1e-9)
    assert np.isnan(res.innovations[1:3]).all()


def test_multirate_accel_and_gps():
    """Higher-rate accelerometer (10 Hz) fused with 1 Hz GPS tracks quadratic motion."""
    t_acc = np.arange(0.0, 4.01, 0.1)
    ax, ay = 0.8, 0.2
    acc = {"timestamp": t_acc, "ax": np.full_like(t_acc, ax), "ay": np.full_like(t_acc, ay)}

    t_gps = np.arange(0.0, 4.01, 1.0)
    x_true = 0.5 * ax * t_gps**2
    y_true = 0.5 * ay * t_gps**2
    gps = {"timestamp": t_gps, "x": x_true, "y": y_true}

    est = run_filter(gps, accel_data=acc, initial_velocity=(0.0, 0.0))
    assert est.shape == (len(t_gps), 2)
    np.testing.assert_allclose(est, np.column_stack([x_true, y_true]), atol=1e-8)


def test_covariance_symmetry_and_psd():
    """Posterior covariances must remain symmetric and positive semi-definite."""
    rng = np.random.default_rng(42)
    t = np.arange(0.0, 20.0, 0.5)
    gps = {
        "timestamp": t,
        "x": 3.0 * t + rng.normal(0.0, 2.0, size=len(t)),
        "y": -1.0 * t + rng.normal(0.0, 2.0, size=len(t)),
    }
    res = run_filter(gps, return_diagnostics=True)
    for P in res.covariances:
        np.testing.assert_allclose(P, P.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(P)
        assert np.all(eigvals >= -1e-12)


def test_invalid_inputs_raise():
    """Negative dt, non-monotonic timestamps, and all-NaN GPS should raise ValueError."""
    kf = ConstantVelocityKalmanFilter(np.zeros(4), np.eye(4))
    with pytest.raises(ValueError):
        kf.predict(-0.1)

    with pytest.raises(ValueError):
        run_filter({"timestamp": [0.0, 2.0, 1.0], "x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 2.0]})

    with pytest.raises(ValueError):
        run_filter({"timestamp": [0.0, 1.0], "x": [np.nan, np.nan], "y": [np.nan, np.nan]})
