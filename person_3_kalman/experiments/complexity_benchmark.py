"""Runtime and empirical complexity benchmark for Person 3's Kalman Filter.

Measures median execution time across problem sizes N = [100, 500, 1000, 5000, 10000, 25000],
fits a linear regression in log-log space to estimate the empirical scaling exponent,
and saves a log-log plot under `person_3_kalman/results/plots/`.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kalman_filter import run_filter  # noqa: E402


def make_synthetic_inputs(n: int, seed: int = 42) -> tuple[dict, dict]:
    """Generate synthetic GPS and accelerometer streams of length `n`."""
    rng = np.random.default_rng(seed)
    dt = 0.1
    t = np.arange(n, dtype=np.float64) * dt
    gps = {
        "timestamp": t,
        "x": 2.0 * t + rng.normal(0.0, 2.0, size=n),
        "y": -1.0 * t + rng.normal(0.0, 2.0, size=n),
    }
    accel = {
        "timestamp": t,
        "ax": rng.normal(0.0, 0.2, size=n),
        "ay": rng.normal(0.0, 0.2, size=n),
    }
    return gps, accel


def benchmark_kalman_complexity(
    sizes: list[int] | None = None,
    repeats: int = 7,
) -> None:
    """Benchmark `run_filter` across input sizes and fit log-log slope."""
    if sizes is None:
        sizes = [100, 500, 1000, 5000, 10000, 25000]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Warm-up call to avoid one-time import/allocation skew
    w_gps, w_acc = make_synthetic_inputs(50)
    run_filter(w_gps, accel_data=w_acc)

    medians = []
    iqrs = []

    for n in sizes:
        gps, accel = make_synthetic_inputs(n)
        timings = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            run_filter(gps, accel_data=accel)
            t1 = time.perf_counter()
            timings.append(t1 - t0)

        arr = np.array(timings)
        med = float(np.median(arr))
        q75, q25 = np.percentile(arr, [75, 25])
        medians.append(med)
        iqrs.append(float(q75 - q25))
        print(f"N={n:6d} | median={med * 1000:8.3f} ms | IQR={(q75 - q25) * 1000:6.3f} ms")

    log_n = np.log10(np.array(sizes, dtype=np.float64))
    log_t = np.log10(np.array(medians, dtype=np.float64))
    slope, intercept = np.polyfit(log_n, log_t, 1)
    print(f"Empirical log-log slope: {slope:.4f} (theoretical O(N) -> 1.0000)")

    csv_path = RESULTS_DIR / "complexity_benchmark.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "median_seconds", "iqr_seconds", "log10_N", "log10_median_seconds"])
        for n, med, iqr, ln, lt in zip(sizes, medians, iqrs, log_n, log_t):
            writer.writerow([n, f"{med:.8f}", f"{iqr:.8f}", f"{ln:.6f}", f"{lt:.6f}"])

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(sizes, medians, "o-", linewidth=2, label="Measured median runtime")
    fit_t = 10 ** (slope * log_n + intercept)
    ax.loglog(
        sizes,
        fit_t,
        "--",
        linewidth=1.6,
        label=f"Linear fit (slope = {slope:.3f})",
    )
    ax.set_xlabel("Input size N (observations)")
    ax.set_ylabel("Median execution time (s)")
    ax.set_title("Constant-Velocity Kalman Filter: Empirical Complexity (Log-Log)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "kalman_complexity_loglog.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    benchmark_kalman_complexity()
