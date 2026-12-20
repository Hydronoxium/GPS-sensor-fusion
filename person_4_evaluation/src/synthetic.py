"""Deterministic synthetic trajectory generator in ENU (x=east, y=north) metres.

Produces realistic multi-rate GPS + accelerometer + exact ground-truth datasets
so the entire 4-method evaluation and benchmarking pipeline runs reproducibly
without requiring local NCLT downloads.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticScenario:
    """One synthetic ground-truth + noisy sensor suite in ENU metres."""

    name: str
    gps: np.ndarray           # (N, 3) [t, x_east, y_north]
    acceleration: np.ndarray  # (M, 3) [t, ax_east, ay_north]
    reference: np.ndarray     # (N, 3) [t, x_east, y_north]
    true_velocity: np.ndarray # (N, 2) [vx_east, vy_north]
    seed: int
    gps_noise_std_m: float
    accel_noise_std: float


def _integrate_profile(
    t: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    v0: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate piecewise-constant acceleration accurately via trapezoidal/ZOH steps."""
    n = len(t)
    x = np.zeros(n, dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    vx = np.zeros(n, dtype=np.float64)
    vy = np.zeros(n, dtype=np.float64)
    vx[0], vy[0] = v0
    for i in range(1, n):
        dt = t[i] - t[i - 1]
        x[i] = x[i - 1] + vx[i - 1] * dt + 0.5 * ax[i - 1] * dt * dt
        y[i] = y[i - 1] + vy[i - 1] * dt + 0.5 * ay[i - 1] * dt * dt
        vx[i] = vx[i - 1] + ax[i - 1] * dt
        vy[i] = vy[i - 1] + ay[i - 1] * dt
    return x, y, vx, vy


def generate_scenario(
    name: str = "urban_maneuver",
    *,
    duration_s: float = 60.0,
    gps_hz: float = 5.0,
    imu_hz: float = 50.0,
    gps_noise_std_m: float = 3.0,
    accel_noise_std: float = 0.25,
    accel_bias: tuple[float, float] = (0.0, 0.0),
    irregular_gps: bool = False,
    seed: int = 42,
) -> SyntheticScenario:
    """Generate a synthetic ENU trajectory with multi-rate IMU and noisy GPS.

    Supported scenarios:
    - `urban_maneuver`: acceleration, cruise, smooth right turn, braking, turn.
    - `sharp_turn`: straight north at 5 m/s with abrupt turn east at t = 20 s.
    - `straight_accel`: straight motion with acceleration then constant speed.
    - `circle`: constant-speed circular path (radius 25 m, 5 m/s).
    """
    rng = np.random.default_rng(seed)
    n_imu = int(round(duration_s * imu_hz)) + 1
    t_imu = np.linspace(0.0, duration_s, n_imu)

    ax_true = np.zeros(n_imu, dtype=np.float64)
    ay_true = np.zeros(n_imu, dtype=np.float64)
    v0 = (0.0, 0.0)

    if name == "urban_maneuver":
        # Smooth, physically plausible accelerations (east, north).
        m1 = (t_imu >= 0.0) & (t_imu < 6.0)
        ay_true[m1] = 1.0  # accelerate north to ~6 m/s
        m2 = (t_imu >= 15.0) & (t_imu < 21.0)
        ax_true[m2] = 1.0   # turn/accelerate east
        ay_true[m2] = -0.5
        m3 = (t_imu >= 32.0) & (t_imu < 38.0)
        ax_true[m3] = -0.8
        ay_true[m3] = 0.8
        m4 = (t_imu >= 46.0) & (t_imu < 52.0)
        ay_true[m4] = -1.2
    elif name == "sharp_turn":
        v0 = (0.0, 5.0)
        turn = (t_imu >= 20.0) & (t_imu < 21.0)
        ax_true[turn] = 5.0
        ay_true[turn] = -5.0
    elif name == "straight_accel":
        v0 = (5.0, 0.0)
        accel = (t_imu >= 10.0) & (t_imu < 15.0)
        ax_true[accel] = 1.0
    elif name == "circle":
        speed = 5.0
        radius = 25.0
        omega = speed / radius
        v0 = (0.0, speed)
        ax_true = -radius * omega**2 * np.cos(omega * t_imu)
        ay_true = -radius * omega**2 * np.sin(omega * t_imu)
    else:
        raise ValueError(f"Unknown scenario '{name}'")

    x_imu, y_imu, vx_imu, vy_imu = _integrate_profile(t_imu, ax_true, ay_true, v0=v0)

    # Sample GPS timestamps at gps_hz (optionally jittered for irregular dt tests).
    n_gps = int(round(duration_s * gps_hz)) + 1
    if irregular_gps:
        dt_base = 1.0 / gps_hz
        t_gps = np.linspace(0.0, duration_s, n_gps)
        jitter = rng.uniform(-0.3 * dt_base, 0.3 * dt_base, size=n_gps)
        jitter[0] = 0.0
        jitter[-1] = 0.0
        t_gps = np.sort(t_gps + jitter)
        # Ensure strictly increasing
        for i in range(1, len(t_gps)):
            if t_gps[i] <= t_gps[i - 1]:
                t_gps[i] = t_gps[i - 1] + 1e-3
    else:
        t_gps = np.linspace(0.0, duration_s, n_gps)

    ref_x = np.interp(t_gps, t_imu, x_imu)
    ref_y = np.interp(t_gps, t_imu, y_imu)
    ref_vx = np.interp(t_gps, t_imu, vx_imu)
    ref_vy = np.interp(t_gps, t_imu, vy_imu)

    gps_noise = rng.normal(0.0, gps_noise_std_m, size=(n_gps, 2))
    acc_noise = rng.normal(0.0, accel_noise_std, size=(n_imu, 2))
    bias = np.asarray(accel_bias, dtype=np.float64).reshape(1, 2)

    gps = np.column_stack((t_gps, ref_x + gps_noise[:, 0], ref_y + gps_noise[:, 1]))
    reference = np.column_stack((t_gps, ref_x, ref_y))
    acceleration = np.column_stack((t_imu, ax_true + acc_noise[:, 0] + bias[0, 0], ay_true + acc_noise[:, 1] + bias[0, 1]))
    true_vel = np.column_stack((ref_vx, ref_vy))
    return SyntheticScenario(
        name=name,
        gps=gps,
        acceleration=acceleration,
        reference=reference,
        true_velocity=true_vel,
        seed=seed,
        gps_noise_std_m=gps_noise_std_m,
        accel_noise_std=accel_noise_std,
    )
