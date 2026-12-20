"""First-principles Constant-Velocity Kalman Filter fusing GPS and accelerometer.

Implemented directly with NumPy matrix operations (no external filtering
packages) for Person 3 of the GPS Sensor Fusion comparative study.

State vector:
    x_k = [x, y, vx, vy]^T
where (x, y) is position in local metric coordinates (meters) and (vx, vy) is
velocity (m/s).

Assumptions:
    1. Horizontal acceleration inputs a_k = [ax, ay]^T are already gravity-free
       and expressed in the same local horizontal frame as the GPS positions.
    2. Between accelerometer samples, acceleration is held constant (zero-order
       hold) over each time step dt.
    3. GPS measurements z_k = [zx, zy]^T observe position directly with additive
       zero-mean Gaussian noise v_k ~ N(0, R).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class KalmanResult:
    """Container for Kalman filter outputs and per-step diagnostics."""

    timestamps: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    states: np.ndarray
    covariances: np.ndarray
    innovations: np.ndarray
    kalman_gains: np.ndarray


def build_transition_matrix(dt: float) -> np.ndarray:
    """Build constant-velocity state transition matrix F(dt) of shape (4, 4)."""
    return np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def build_control_matrix(dt: float) -> np.ndarray:
    """Build acceleration control-input matrix B(dt) of shape (4, 2)."""
    half_dt2 = 0.5 * dt * dt
    return np.array(
        [
            [half_dt2, 0.0],
            [0.0, half_dt2],
            [dt, 0.0],
            [0.0, dt],
        ],
        dtype=np.float64,
    )


def build_process_noise(dt: float, process_noise_std: float = 1.0) -> np.ndarray:
    """Build discrete white-noise acceleration process covariance Q(dt).

    Models unmodeled acceleration disturbances with spectral standard
    deviation `process_noise_std` (m/s^2) integrated over interval `dt`.
    """
    q = float(process_noise_std) ** 2
    dt2 = dt * dt
    dt3 = dt2 * dt / 2.0
    dt4 = dt2 * dt2 / 4.0
    return q * np.array(
        [
            [dt4, 0.0, dt3, 0.0],
            [0.0, dt4, 0.0, dt3],
            [dt3, 0.0, dt2, 0.0],
            [0.0, dt3, 0.0, dt2],
        ],
        dtype=np.float64,
    )


class ConstantVelocityKalmanFilter:
    """2D Constant-Velocity Kalman Filter with optional accelerometer input."""

    H = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    def __init__(
        self,
        initial_state: np.ndarray,
        initial_covariance: np.ndarray,
        process_noise_std: float = 1.0,
        Q: np.ndarray | None = None,
        R: np.ndarray | None = None,
        gps_noise_std: float = 3.0,
    ) -> None:
        self.x = np.asarray(initial_state, dtype=np.float64).reshape(4)
        self.P = np.asarray(initial_covariance, dtype=np.float64).reshape(4, 4).copy()
        self.process_noise_std = float(process_noise_std)
        self.Q_fixed = None if Q is None else np.asarray(Q, dtype=np.float64).reshape(4, 4).copy()

        if R is not None:
            self.R = np.asarray(R, dtype=np.float64).reshape(2, 2).copy()
        else:
            r_var = float(gps_noise_std) ** 2
            self.R = np.diag([r_var, r_var])

        self._I4 = np.eye(4, dtype=np.float64)

    def predict(self, dt: float, accel: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Propagate state and covariance forward by `dt` seconds."""
        if dt < 0.0:
            raise ValueError(f"dt must be non-negative, got {dt}")
        if dt == 0.0:
            return self.x.copy(), self.P.copy()

        F = build_transition_matrix(dt)
        Q = self.Q_fixed if self.Q_fixed is not None else build_process_noise(dt, self.process_noise_std)

        # x_{k|k-1} = F x_{k-1|k-1} + B a_{k-1}
        x_pred = F @ self.x
        if accel is not None:
            a = np.asarray(accel, dtype=np.float64).reshape(2)
            B = build_control_matrix(dt)
            x_pred = x_pred + B @ a

        # P_{k|k-1} = F P_{k-1|k-1} F^T + Q
        P_pred = F @ self.P @ F.T + Q

        self.x = x_pred
        self.P = P_pred
        return self.x.copy(), self.P.copy()

    def update(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Incorporate a 2D GPS position measurement z = [zx, zy]^T."""
        z_vec = np.asarray(z, dtype=np.float64).reshape(2)

        # Innovation (measurement residual): y = z - H x_{k|k-1}
        y = z_vec - self.H @ self.x

        # Innovation covariance: S = H P_{k|k-1} H^T + R
        PHt = self.P @ self.H.T
        S = self.H @ PHt + self.R

        # Kalman gain: K = P H^T S^{-1}, solved via linear system for stability
        K = np.linalg.solve(S.T, PHt.T).T

        # State update: x_{k|k} = x_{k|k-1} + K y
        self.x = self.x + K @ y

        # Joseph-form covariance update preserves symmetry and PSD under roundoff:
        # P_{k|k} = (I - K H) P_{k|k-1} (I - K H)^T + K R K^T
        I_KH = self._I4 - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

        return self.x.copy(), self.P.copy(), y, K


def _parse_gps_data(gps_data: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract (timestamps, positions) from dict or (N, 3) array."""
    if isinstance(gps_data, dict):
        t = np.asarray(gps_data["timestamp"], dtype=np.float64)
        x = np.asarray(gps_data["x"], dtype=np.float64)
        y = np.asarray(gps_data["y"], dtype=np.float64)
        pos = np.column_stack([x, y])
    else:
        arr = np.asarray(gps_data, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise ValueError("gps_data array must have shape (N, 3): [timestamp, x, y]")
        t = arr[:, 0]
        pos = arr[:, 1:3]

    if t.ndim != 1 or len(t) == 0:
        raise ValueError("gps_data must contain at least one timestamp")
    if np.any(np.diff(t) < 0):
        raise ValueError("gps_data timestamps must be non-decreasing")
    return t, pos


def _parse_accel_data(accel_data: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract (timestamps, accelerations) from dict or (M, 3) array."""
    if isinstance(accel_data, dict):
        t = np.asarray(accel_data["timestamp"], dtype=np.float64)
        ax = np.asarray(accel_data["ax"], dtype=np.float64)
        ay = np.asarray(accel_data["ay"], dtype=np.float64)
        acc = np.column_stack([ax, ay])
    else:
        arr = np.asarray(accel_data, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise ValueError("accel_data array must have shape (M, 3): [timestamp, ax, ay]")
        t = arr[:, 0]
        acc = arr[:, 1:3]

    if t.ndim != 1 or len(t) == 0:
        raise ValueError("accel_data must contain at least one timestamp")
    if np.any(np.diff(t) < 0):
        raise ValueError("accel_data timestamps must be non-decreasing")
    return t, acc


def run_filter(
    gps_data: Any,
    accel_data: Any = None,
    *,
    process_noise_std: float = 1.0,
    gps_noise_std: float = 3.0,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    initial_velocity: tuple[float, float] = (0.0, 0.0),
    initial_pos_var: float = 10.0,
    initial_vel_var: float = 10.0,
    accel_bias: tuple[float, float] = (0.0, 0.0),
    return_diagnostics: bool = False,
) -> np.ndarray | KalmanResult:
    """Run the Constant-Velocity Kalman Filter over GPS and optional accelerometer data.

    Parameters
    ----------
    gps_data : dict or ndarray of shape (N, 3)
        GPS measurements with keys ('timestamp', 'x', 'y') or columns [t, x, y].
        Rows with NaN positions are treated as missing GPS fixes (predict-only).
    accel_data : dict or ndarray of shape (M, 3), optional
        Horizontal acceleration with keys ('timestamp', 'ax', 'ay') or [t, ax, ay].
    process_noise_std : float
        Standard deviation of unmodeled acceleration (m/s^2) when `Q` is None.
    gps_noise_std : float
        Standard deviation of GPS position noise (m) when `R` is None.
    Q : ndarray of shape (4, 4), optional
        Explicit process noise covariance matrix (overrides `process_noise_std`).
    R : ndarray of shape (2, 2), optional
        Explicit measurement noise covariance matrix (overrides `gps_noise_std`).
    initial_velocity : tuple of (float, float)
        Initial (vx, vy) state estimate (m/s).
    initial_pos_var, initial_vel_var : float
        Diagonal entries for initial covariance P_0.
    accel_bias : tuple of (float, float)
        Known constant accelerometer bias (bx, by) subtracted from each reading.
    return_diagnostics : bool
        If False (default), returns estimated positions array of shape (N, 2)
        aligned with `gps_data` timestamps. If True, returns `KalmanResult`.
    """
    gps_t, gps_pos = _parse_gps_data(gps_data)
    n_gps = len(gps_t)

    # Find first valid GPS measurement for initialization
    valid_mask = ~np.isnan(gps_pos).any(axis=1)
    if not np.any(valid_mask):
        raise ValueError("gps_data contains no valid (non-NaN) position measurements")
    first_valid_idx = int(np.argmax(valid_mask))

    x0 = np.array(
        [
            gps_pos[first_valid_idx, 0],
            gps_pos[first_valid_idx, 1],
            float(initial_velocity[0]),
            float(initial_velocity[1]),
        ],
        dtype=np.float64,
    )
    P0 = np.diag([initial_pos_var, initial_pos_var, initial_vel_var, initial_vel_var]).astype(
        np.float64
    )

    kf = ConstantVelocityKalmanFilter(
        initial_state=x0,
        initial_covariance=P0,
        process_noise_std=process_noise_std,
        Q=Q,
        R=R,
        gps_noise_std=gps_noise_std,
    )

    bias = np.asarray(accel_bias, dtype=np.float64).reshape(2)

    if accel_data is not None:
        acc_t, acc_vals = _parse_accel_data(accel_data)
        acc_vals = acc_vals - bias
    else:
        acc_t = np.empty(0, dtype=np.float64)
        acc_vals = np.empty((0, 2), dtype=np.float64)

    states = np.zeros((n_gps, 4), dtype=np.float64)
    covariances = np.zeros((n_gps, 4, 4), dtype=np.float64)
    innovations = np.full((n_gps, 2), np.nan, dtype=np.float64)
    kalman_gains = np.full((n_gps, 4, 2), np.nan, dtype=np.float64)

    # Advance accelerometer pointer up to the initial GPS timestamp
    acc_idx = 0
    n_acc = len(acc_t)
    current_accel = np.zeros(2, dtype=np.float64) if accel_data is not None else None
    t_prev = gps_t[0]

    while acc_idx < n_acc and acc_t[acc_idx] <= t_prev:
        if not np.isnan(acc_vals[acc_idx]).any():
            current_accel = acc_vals[acc_idx]
        acc_idx += 1

    # Handle initial GPS timestamp (idx = 0)
    if valid_mask[0]:
        _, _, innov, gain = kf.update(gps_pos[0])
        innovations[0] = innov
        kalman_gains[0] = gain
    states[0] = kf.x
    covariances[0] = kf.P

    # Step through remaining GPS timestamps, interleaving any intermediate accel ticks
    for g_idx in range(1, n_gps):
        t_target = gps_t[g_idx]

        while acc_idx < n_acc and acc_t[acc_idx] <= t_target:
            dt_step = acc_t[acc_idx] - t_prev
            if dt_step > 0.0:
                kf.predict(dt_step, current_accel)
                t_prev = acc_t[acc_idx]
            if not np.isnan(acc_vals[acc_idx]).any():
                current_accel = acc_vals[acc_idx]
            acc_idx += 1

        dt_rem = t_target - t_prev
        if dt_rem > 0.0:
            kf.predict(dt_rem, current_accel)
            t_prev = t_target

        if valid_mask[g_idx]:
            _, _, innov, gain = kf.update(gps_pos[g_idx])
            innovations[g_idx] = innov
            kalman_gains[g_idx] = gain

        states[g_idx] = kf.x
        covariances[g_idx] = kf.P

    if not return_diagnostics:
        return states[:, :2]

    return KalmanResult(
        timestamps=gps_t.copy(),
        positions=states[:, :2].copy(),
        velocities=states[:, 2:4].copy(),
        states=states,
        covariances=covariances,
        innovations=innovations,
        kalman_gains=kalman_gains,
    )


def run_filter_standard(
    gps: np.ndarray,
    *,
    acceleration: np.ndarray | None = None,
    process_noise_std: float = 1.0,
    gps_noise_std: float = 3.0,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    initial_velocity: tuple[float, float] = (0.0, 0.0),
    initial_pos_var: float = 10.0,
    initial_vel_var: float = 10.0,
    accel_bias: tuple[float, float] = (0.0, 0.0),
) -> dict[str, Any]:
    """Shared integration/README.md contract returning dict outputs.

    Enforces strict continuous-segment validation:
    - `gps` must be nonempty shape (N, 3) finite float64 [t, x_east, y_north]
      with strictly increasing timestamps.
    - `acceleration` (when provided) must be nonempty shape (M, 3) finite
      float64 [t, ax_east, ay_north] with strictly increasing timestamps and
      a sample at or before `gps[0, 0]` (no future sample backfilling).
    """
    fixes = np.asarray(gps)
    if fixes.ndim != 2 or fixes.shape[1] != 3 or len(fixes) == 0:
        raise ValueError("Expected a nonempty GPS array with shape (N, 3).")
    if fixes.dtype.kind not in "iuf":
        raise ValueError("GPS timestamps and positions must be real numbers.")
    fixes = np.array(fixes, dtype=np.float64, copy=True)
    if not np.isfinite(fixes).all():
        raise ValueError("GPS timestamps and positions must be finite.")
    if np.any(fixes[1:, 0] <= fixes[:-1, 0]):
        raise ValueError("GPS timestamps must be strictly increasing.")

    accel_clean = None
    if acceleration is not None:
        acc = np.asarray(acceleration)
        if acc.ndim != 2 or acc.shape[1] != 3 or len(acc) == 0:
            raise ValueError("Expected a nonempty acceleration array with shape (M, 3).")
        if acc.dtype.kind not in "iuf":
            raise ValueError("Acceleration timestamps and values must be real numbers.")
        acc = np.array(acc, dtype=np.float64, copy=True)
        if not np.isfinite(acc).all():
            raise ValueError("Acceleration timestamps and values must be finite.")
        if np.any(acc[1:, 0] <= acc[:-1, 0]):
            raise ValueError("Acceleration timestamps must be strictly increasing.")
        if len(fixes) > 1 and acc[0, 0] > fixes[0, 0]:
            raise ValueError(
                "Acceleration must include a sample at or before the first GPS fix "
                "(no future sample backfilling)."
            )
        accel_clean = acc

    result = run_filter(
        fixes,
        accel_data=accel_clean,
        process_noise_std=process_noise_std,
        gps_noise_std=gps_noise_std,
        Q=Q,
        R=R,
        initial_velocity=initial_velocity,
        initial_pos_var=initial_pos_var,
        initial_vel_var=initial_vel_var,
        accel_bias=accel_bias,
        return_diagnostics=True,
    )
    return {
        "timestamps": result.timestamps,
        "positions": result.positions,
        "velocities": result.velocities,
        "diagnostics": result,
    }
