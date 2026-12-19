"""Small-case numerical validation of first-principles implementations.

Validates Person 3's NumPy Kalman filter against:
1. An independent step-by-step SciPy-linalg reference (using `scipy.linalg.inv`
   and standard covariance update P = (I - K H) P) on a small 2D trajectory.
2. `filterpy.kalman.KalmanFilter` if `filterpy` is installed in the environment.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy import linalg as sp_linalg

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "person_3_kalman" / "src"))

from kalman_filter import (  # noqa: E402
    build_control_matrix,
    build_process_noise,
    build_transition_matrix,
    run_filter,
)


def scipy_reference_kalman(
    t: np.ndarray,
    z: np.ndarray,
    a: np.ndarray,
    x0: np.ndarray,
    P0: np.ndarray,
    process_noise_std: float,
    gps_noise_std: float,
) -> np.ndarray:
    """Independent reference Kalman filter using scipy.linalg.inv."""
    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    R = np.eye(2, dtype=np.float64) * (gps_noise_std**2)
    I4 = np.eye(4, dtype=np.float64)

    x = x0.copy()
    P = P0.copy()
    out = np.zeros((len(t), 4), dtype=np.float64)

    # Initial update at t[0]
    S = H @ P @ H.T + R
    K = P @ H.T @ sp_linalg.inv(S)
    x = x + K @ (z[0] - H @ x)
    P = (I4 - K @ H) @ P
    out[0] = x

    for k in range(1, len(t)):
        dt = float(t[k] - t[k - 1])
        F = build_transition_matrix(dt)
        B = build_control_matrix(dt)
        Q = build_process_noise(dt, process_noise_std)

        x = F @ x + B @ a[k - 1]
        P = F @ P @ F.T + Q

        S = H @ P @ H.T + R
        K = P @ H.T @ sp_linalg.inv(S)
        x = x + K @ (z[k] - H @ x)
        P = (I4 - K @ H) @ P
        out[k] = x

    return out[:, :2]


def validate_person3_kalman() -> None:
    """Run small-case numerical tolerance checks for Person 3's Kalman filter."""
    rng = np.random.default_rng(123)
    dt = 0.5
    t = np.arange(0.0, 10.0, dt)
    n = len(t)

    ax = np.full(n, 0.4)
    ay = np.full(n, -0.2)
    x_true = 0.5 * ax * t**2
    y_true = 0.5 * ay * t**2

    z = np.column_stack([x_true, y_true]) + rng.normal(0.0, 1.5, size=(n, 2))
    gps_data = {"timestamp": t, "x": z[:, 0], "y": z[:, 1]}
    accel_data = {"timestamp": t, "ax": ax, "ay": ay}

    q_std = 0.5
    r_std = 1.5
    x0 = np.array([z[0, 0], z[0, 1], 0.0, 0.0], dtype=np.float64)
    P0 = np.diag([10.0, 10.0, 10.0, 10.0])

    ours = run_filter(
        gps_data,
        accel_data=accel_data,
        process_noise_std=q_std,
        gps_noise_std=r_std,
        initial_velocity=(0.0, 0.0),
        initial_pos_var=10.0,
        initial_vel_var=10.0,
    )
    ref = scipy_reference_kalman(
        t, z, np.column_stack([ax, ay]), x0, P0, q_std, r_std
    )

    max_diff = float(np.max(np.abs(ours - ref)))
    assert np.allclose(ours, ref, atol=1e-10), f"Mismatch vs SciPy reference: {max_diff}"
    print(f"[PASS] Person 3 Kalman vs SciPy-linalg reference: max_abs_diff = {max_diff:.3e}")

    try:
        from filterpy.kalman import KalmanFilter  # type: ignore

        fp = KalmanFilter(dim_x=4, dim_z=2, dim_u=2)
        fp.x = x0.copy()
        fp.P = P0.copy()
        fp.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        fp.R = np.eye(2) * (r_std**2)

        fp_pos = np.zeros((n, 2))
        fp.update(z[0])
        fp_pos[0] = fp.x[:2]
        for k in range(1, n):
            fp.F = build_transition_matrix(dt)
            fp.B = build_control_matrix(dt)
            fp.Q = build_process_noise(dt, q_std)
            fp.predict(u=np.array([ax[k - 1], ay[k - 1]]))
            fp.update(z[k])
            fp_pos[k] = fp.x[:2]

        fp_diff = float(np.max(np.abs(ours - fp_pos)))
        assert np.allclose(ours, fp_pos, atol=1e-10)
        print(f"[PASS] Person 3 Kalman vs filterpy: max_abs_diff = {fp_diff:.3e}")
    except ImportError:
        print("[SKIP] filterpy not installed; SciPy-linalg reference check passed.")


if __name__ == "__main__":
    validate_person3_kalman()
