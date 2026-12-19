"""Publication-ready Matplotlib figures comparing all four filters in ENU metres."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from person_4_evaluation.src.evaluator import FilterConfig, evaluate_outputs, run_all_filters
from person_4_evaluation.src.metrics import radial_errors
from person_4_evaluation.src.synthetic import generate_scenario

METHOD_STYLE = {
    "raw_gps": ("Raw GPS", "#9aa0a6", ":", 1.0, 0.7),
    "moving_average": ("Moving Average", "#e37400", "--", 1.8, 0.9),
    "alpha_beta": ("α–β Filter", "#1a73e8", "-.", 1.9, 0.95),
    "kalman_filter": ("Kalman (GPS+IMU)", "#188038", "-", 2.2, 1.0),
}


def generate_comparison_plots(
    output_dir: Path,
    *,
    scenario_name: str = "urban_maneuver",
    seed: int = 42,
    config: FilterConfig = FilterConfig(),
) -> list[Path]:
    """Generate 4-method trajectory, error-over-time, CDF, and RMSE bar plots."""
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    sc = generate_scenario(name=scenario_name, seed=seed)
    outputs = run_all_filters(sc.gps, acceleration=sc.acceleration, config=config)
    metrics = evaluate_outputs(outputs, sc.gps, sc.reference, warmup_s=1.0)
    t = sc.reference[:, 0]
    ref_xy = sc.reference[:, 1:]

    # 1. Trajectory comparison (ENU)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.plot(ref_xy[:, 0], ref_xy[:, 1], color="black", linewidth=2.4, label="Ground Truth", zorder=5)
    for key, (label, color, ls, lw, alpha) in METHOD_STYLE.items():
        pos = outputs[key]["positions"]
        ax.plot(pos[:, 0], pos[:, 1], color=color, linestyle=ls, linewidth=lw, alpha=alpha, label=label)
    ax.set_title(f"4-Method Trajectory Comparison ({scenario_name}, ENU)")
    ax.set_xlabel("East Position x (m)")
    ax.set_ylabel("North Position y (m)")
    ax.axis("equal")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    p1 = plots_dir / "trajectory_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Radial error vs time
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    for key, (label, color, ls, lw, alpha) in METHOD_STYLE.items():
        err = radial_errors(outputs[key]["positions"], ref_xy)
        ax.plot(t, err, color=color, linestyle=ls, linewidth=lw, alpha=alpha, label=label)
    ax.set_title(f"Position Error Over Time ({scenario_name})")
    ax.set_xlabel("Elapsed Time (s)")
    ax.set_ylabel("Radial Error (m)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right")
    fig.tight_layout()
    p2 = plots_dir / "error_over_time.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Empirical CDF of radial error
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for key, (label, color, ls, lw, alpha) in METHOD_STYLE.items():
        err = np.sort(radial_errors(outputs[key]["positions"], ref_xy))
        cdf = np.arange(1, len(err) + 1) / len(err)
        ax.plot(err, cdf, color=color, linestyle=ls, linewidth=lw, alpha=alpha, label=label)
    ax.set_title(f"Radial Error CDF ({scenario_name})")
    ax.set_xlabel("Radial Error (m)")
    ax.set_ylabel("Cumulative Fraction")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    p3 = plots_dir / "error_cdf.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. RMSE / MAE / P95 summary bar chart
    labels = [METHOD_STYLE[r["method"]][0] for r in metrics]
    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(x - width, [r["rmse_m"] for r in metrics], width, label="RMSE", color="#1a73e8")
    ax.bar(x, [r["mean_error_m"] for r in metrics], width, label="Mean Error", color="#188038")
    ax.bar(x + width, [r["p95_error_m"] for r in metrics], width, label="P95 Error", color="#e37400")
    ax.set_title(f"Accuracy Summary ({scenario_name}, warm-up 1.0 s)")
    ax.set_ylabel("Error (m)")
    ax.set_xticks(x, labels)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right")
    fig.tight_layout()
    p4 = plots_dir / "accuracy_summary.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("person_4_evaluation/results"))
    parser.add_argument("--scenario", type=str, default="urban_maneuver")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paths = generate_comparison_plots(args.output, scenario_name=args.scenario, seed=args.seed)
    for p in paths:
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
