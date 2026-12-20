"""Empirical log-log complexity analysis and plot for all four filters."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def analyze_complexity(
    benchmark_csv: Path = Path("person_4_evaluation/results/metrics/unified_benchmark.csv"),
    plots_dir: Path = Path("person_4_evaluation/results/plots"),
) -> dict[str, float]:
    """Fit log10(median_ms) vs log10(n_samples) slope per method and save plot."""
    grouped: dict[str, list[tuple[float, float]]] = {}
    with benchmark_csv.open("r", encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            grouped.setdefault(row["method"], []).append(
                (float(row["n_samples"]), float(row["median_ms"]))
            )

    plots_dir.mkdir(parents=True, exist_ok=True)
    slopes: dict[str, float] = {}

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for method, pts in grouped.items():
        pts.sort()
        n = np.array([p[0] for p in pts], dtype=np.float64)
        ms = np.array([p[1] for p in pts], dtype=np.float64)
        slope, intercept = np.polyfit(np.log10(n), np.log10(ms), 1)
        slopes[method] = float(slope)
        ax.loglog(n, ms, marker="o", linewidth=1.8, label=f"{method} (slope={slope:.2f})")

    ax.set_title("Empirical Runtime Scaling (Expected O(N) slope ≈ 1.0)")
    ax.set_xlabel("Track Length N (GPS samples)")
    ax.set_ylabel("Median Runtime (ms)")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(plots_dir / "complexity_scaling.png", dpi=150)
    plt.close(fig)
    return slopes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("person_4_evaluation/results/metrics/unified_benchmark.csv"),
    )
    parser.add_argument("--plots", type=Path, default=Path("person_4_evaluation/results/plots"))
    args = parser.parse_args()
    slopes = analyze_complexity(args.csv, args.plots)
    for method, slope in slopes.items():
        print(f"  {method:16s}  log-log slope = {slope:.3f}")


if __name__ == "__main__":
    main()
