"""Unified runtime benchmark across all four GPS sensor fusion methods."""

from __future__ import annotations

import argparse
import csv
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from person_1_baseline.src import moving_average, raw_gps
from person_2_alpha_beta.src import alpha_beta
from person_3_kalman.src import kalman_filter
from person_4_evaluation.src.evaluator import FilterConfig

DEFAULT_SIZES = (100, 500, 1000, 2500, 5000)


def _make_inputs(n: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) * 0.2
    x = 5.0 * t + rng.normal(0.0, 2.0, size=n)
    y = 2.0 * np.sin(0.05 * t) + rng.normal(0.0, 2.0, size=n)
    gps = np.column_stack((t, x, y))
    ax = rng.normal(0.0, 0.2, size=n)
    ay = rng.normal(0.0, 0.2, size=n)
    acc = np.column_stack((t, ax, ay))
    return gps, acc


def run_benchmarks(
    output_dir: Path = Path("person_4_evaluation/results/metrics"),
    *,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    repeats: int = 5,
    seed: int = 42,
    config: FilterConfig = FilterConfig(),
) -> list[dict[str, Any]]:
    """Measure median wall-clock runtime and cost per step for all 4 methods."""
    output_dir.mkdir(parents=True, exist_ok=True)
    callers = {
        "raw_gps": lambda g, a: raw_gps.run_filter_standard(g),
        "moving_average": lambda g, a: moving_average.run_filter_standard(
            g, window=config.ma_window
        ),
        "alpha_beta": lambda g, a: alpha_beta.run_filter(
            g, alpha=config.ab_alpha, beta=config.ab_beta
        ),
        "kalman_filter": lambda g, a: kalman_filter.run_filter_standard(
            g,
            acceleration=a,
            process_noise_std=config.kf_process_noise_std,
            gps_noise_std=config.kf_gps_noise_std,
        ),
    }

    rows: list[dict[str, Any]] = []
    for n in sizes:
        gps, acc = _make_inputs(n, seed=seed)
        for name, fn in callers.items():
            # Warm-up run
            fn(gps, acc)
            timings_ns: list[int] = []
            for _ in range(repeats):
                t0 = time.perf_counter_ns()
                fn(gps, acc)
                timings_ns.append(time.perf_counter_ns() - t0)
            median_ns = float(np.median(timings_ns))
            iqr_ns = float(np.percentile(timings_ns, 75) - np.percentile(timings_ns, 25))
            rows.append(
                {
                    "method": name,
                    "n_samples": int(n),
                    "repeats": int(repeats),
                    "median_ms": median_ns / 1e6,
                    "iqr_ms": iqr_ns / 1e6,
                    "ns_per_sample": median_ns / n,
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                }
            )

    csv_path = output_dir / "unified_benchmark.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("person_4_evaluation/results/metrics"))
    parser.add_argument("--sizes", nargs="+", type=int, default=list(DEFAULT_SIZES))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = run_benchmarks(args.output, sizes=tuple(args.sizes), repeats=args.repeats, seed=args.seed)
    print(f"Saved {len(rows)} benchmark rows to {args.output / 'unified_benchmark.csv'}")


if __name__ == "__main__":
    main()
