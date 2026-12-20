"""Q/R sensitivity, sharp-turn model mismatch, and accelerometer bias experiments.

Generates controlled synthetic trajectories with fixed random seeds, runs the
first-principles Constant-Velocity Kalman Filter across parameter grids and
stress conditions, and saves metrics + plots under `person_3_kalman/results/`.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kalman_filter import run_filter  # noqa: E402


def compute_rmse(est: np.ndarray, gt: np.ndarray) -> float:
    """Position RMSE = sqrt((1/N) * sum(||est - gt||^2))."""
    sq_err = np.sum((est - gt) ** 2, axis=1)
    return float(np.sqrt(np.mean(sq_err)))


def compute_mean_error(est: np.ndarray, gt: np.ndarray) -> float:
    """Mean Euclidean position error = (1/N) * sum(||est - gt||)."""
    return float(np.mean(np.linalg.norm(est - gt, axis=1)))


def generate_sharp_turn_trajectory(
    dt_acc: float = 0.05,
    dt_gps: float = 0.5,
    gps_noise_std: float = 3.0,
    accel_noise_std: float = 0.2,
    accel_bias: tuple[float, float] = (0.0, 0.0),
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a 2D trajectory with acceleration, cruise, and a sharp 90-deg turn.

    Phase 1 (0-10s): Accelerate east (+x) at 1.0 m/s^2 from rest.
    Phase 2 (10-15s): Constant velocity east (10 m/s).
    Phase 3 (15-20s): Sharp 90-deg turn: decelerate east (-2.0 m/s^2) while
                      accelerating north (+y at 2.0 m/s^2).
    Phase 4 (20-30s): Constant velocity north (10 m/s).
    """
    rng = np.random.default_rng(seed)
    t_acc = np.arange(0.0, 30.0 + 1e-9, dt_acc)
    n_acc = len(t_acc)

    ax_true = np.zeros(n_acc)
    ay_true = np.zeros(n_acc)

    p1 = t_acc < 10.0
    p3 = (t_acc >= 15.0) & (t_acc < 20.0)
    ax_true[p1] = 1.0
    ax_true[p3] = -2.0
    ay_true[p3] = 2.0

    vx_true = np.zeros(n_acc)
    vy_true = np.zeros(n_acc)
    x_true = np.zeros(n_acc)
    y_true = np.zeros(n_acc)

    for i in range(1, n_acc):
        dt = t_acc[i] - t_acc[i - 1]
        x_true[i] = x_true[i - 1] + vx_true[i - 1] * dt + 0.5 * ax_true[i - 1] * dt**2
        y_true[i] = y_true[i - 1] + vy_true[i - 1] * dt + 0.5 * ay_true[i - 1] * dt**2
        vx_true[i] = vx_true[i - 1] + ax_true[i - 1] * dt
        vy_true[i] = vy_true[i - 1] + ay_true[i - 1] * dt

    # Subsample at GPS rate
    stride = int(round(dt_gps / dt_acc))
    gps_idx = np.arange(0, n_acc, stride)
    t_gps = t_acc[gps_idx]
    gt_gps = np.column_stack([x_true[gps_idx], y_true[gps_idx]])

    gps_noisy = gt_gps + rng.normal(0.0, gps_noise_std, size=gt_gps.shape)
    acc_noisy = np.column_stack([ax_true, ay_true]) + rng.normal(
        0.0, accel_noise_std, size=(n_acc, 2)
    )
    acc_noisy[:, 0] += accel_bias[0]
    acc_noisy[:, 1] += accel_bias[1]

    return {
        "gps": {"timestamp": t_gps, "x": gps_noisy[:, 0], "y": gps_noisy[:, 1]},
        "accel": {"timestamp": t_acc, "ax": acc_noisy[:, 0], "ay": acc_noisy[:, 1]},
        "gt_gps": gt_gps,
        "t_gps": t_gps,
    }


def run_qr_grid_experiment() -> tuple[np.ndarray, list[float], list[float]]:
    """Sweep process_noise_std (Q) and gps_noise_std (R) and save heatmap + CSV."""
    data = generate_sharp_turn_trajectory(gps_noise_std=3.0, accel_noise_std=0.2, seed=42)
    raw_rmse = compute_rmse(
        np.column_stack([data["gps"]["x"], data["gps"]["y"]]), data["gt_gps"]
    )

    q_stds = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
    r_stds = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
    rmse_grid = np.zeros((len(q_stds), len(r_stds)))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = RESULTS_DIR / "qr_sensitivity_metrics.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["process_noise_std", "gps_noise_std_param", "rmse_m", "mean_error_m"])

        for i, q_s in enumerate(q_stds):
            for j, r_s in enumerate(r_stds):
                est = run_filter(
                    data["gps"],
                    accel_data=data["accel"],
                    process_noise_std=q_s,
                    gps_noise_std=r_s,
                )
                rmse = compute_rmse(est, data["gt_gps"])
                mean_err = compute_mean_error(est, data["gt_gps"])
                rmse_grid[i, j] = rmse
                writer.writerow([q_s, r_s, f"{rmse:.6f}", f"{mean_err:.6f}"])

    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.imshow(rmse_grid, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(r_stds)))
    ax.set_xticklabels([str(r) for r in r_stds])
    ax.set_yticks(range(len(q_stds)))
    ax.set_yticklabels([str(q) for q in q_stds])
    ax.set_xlabel("Filter R parameter: gps_noise_std (m)")
    ax.set_ylabel("Filter Q parameter: process_noise_std (m/s²)")
    ax.set_title(f"Kalman Q/R Sensitivity (RMSE in m; Raw GPS RMSE = {raw_rmse:.2f} m)")

    for i in range(len(q_stds)):
        for j in range(len(r_stds)):
            ax.text(j, i, f"{rmse_grid[i, j]:.2f}", ha="center", va="center", color="white", fontsize=8)

    fig.colorbar(im, ax=ax, label="Position RMSE (m)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "qr_sensitivity_heatmap.png", dpi=150)
    plt.close(fig)

    print(f"Raw GPS RMSE: {raw_rmse:.3f} m")
    best_i, best_j = np.unravel_index(np.argmin(rmse_grid), rmse_grid.shape)
    print(
        f"Best Q/R grid point: process_noise_std={q_stds[best_i]}, "
        f"gps_noise_std={r_stds[best_j]} -> RMSE={rmse_grid[best_i, best_j]:.3f} m"
    )
    return rmse_grid, q_stds, r_stds


def run_sharp_turn_q_comparison() -> None:
    """Compare under-tuned, well-tuned, and over-tuned Q on a sharp 90-deg turn."""
    data = generate_sharp_turn_trajectory(gps_noise_std=3.0, accel_noise_std=0.2, seed=42)
    gt = data["gt_gps"]
    gps_raw = np.column_stack([data["gps"]["x"], data["gps"]["y"]])

    configs = [
        ("Low Q (σ_a=0.02)", 0.02),
        ("Tuned Q (σ_a=0.5)", 0.5),
        ("High Q (σ_a=5.0)", 5.0),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(gt[:, 0], gt[:, 1], "k-", linewidth=2, label="Ground Truth")
    axes[0].scatter(gps_raw[:, 0], gps_raw[:, 1], s=14, alpha=0.45, color="gray", label="Raw GPS")

    for label, q_s in configs:
        est = run_filter(
            data["gps"],
            accel_data=data["accel"],
            process_noise_std=q_s,
            gps_noise_std=3.0,
        )
        err = np.linalg.norm(est - gt, axis=1)
        rmse = compute_rmse(est, gt)
        axes[0].plot(est[:, 0], est[:, 1], linewidth=1.6, label=f"{label} (RMSE={rmse:.2f}m)")
        axes[1].plot(data["t_gps"], err, linewidth=1.5, label=label)
        print(f"Sharp turn [{label}]: RMSE = {rmse:.3f} m")

    axes[0].set_title("Trajectory During Sharp 90° Turn")
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].axvspan(15.0, 20.0, color="orange", alpha=0.15, label="Turn interval (15-20s)")
    axes[1].set_title("Position Error Over Time")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Euclidean Error (m)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "sharp_turn_q_comparison.png", dpi=150)
    plt.close(fig)


def run_accel_bias_stress_test() -> None:
    """Measure RMSE degradation under uncompensated constant accelerometer bias."""
    biases = [0.0, 0.2, 0.5, 1.0, 2.0]
    rmses_fused = []
    rmses_gps_only = []

    for b in biases:
        data = generate_sharp_turn_trajectory(
            gps_noise_std=3.0, accel_noise_std=0.2, accel_bias=(b, b), seed=42
        )
        est_fused = run_filter(
            data["gps"],
            accel_data=data["accel"],
            process_noise_std=0.5,
            gps_noise_std=3.0,
        )
        est_gps_only = run_filter(
            data["gps"],
            accel_data=None,
            process_noise_std=0.5,
            gps_noise_std=3.0,
        )
        rmse_f = compute_rmse(est_fused, data["gt_gps"])
        rmse_g = compute_rmse(est_gps_only, data["gt_gps"])
        rmses_fused.append(rmse_f)
        rmses_gps_only.append(rmse_g)
        print(f"Accel bias={b:.1f} m/s^2 -> Fused RMSE={rmse_f:.3f} m, GPS-only KF RMSE={rmse_g:.3f} m")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(biases, rmses_fused, "o-", linewidth=2, label="Kalman (GPS + Biased Accel)")
    ax.plot(biases, rmses_gps_only, "s--", linewidth=1.8, label="Kalman (GPS-only baseline)")
    ax.set_xlabel("Uncompensated Accelerometer Bias per Axis (m/s²)")
    ax.set_ylabel("Position RMSE (m)")
    ax.set_title("Stress Test: Effect of Uncompensated Accelerometer Bias")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "accel_bias_stress_test.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_qr_grid_experiment()
    run_sharp_turn_q_comparison()
    run_accel_bias_stress_test()
