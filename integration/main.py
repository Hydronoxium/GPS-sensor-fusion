"""Unified end-to-end integration entry point for all four methods."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmarks.benchmark import run_benchmarks
from benchmarks.complexity_analysis import analyze_complexity
from person_4_evaluation.experiments.evaluate_all import run_dataset_eval, run_synthetic_suite
from person_4_evaluation.experiments.visualize import generate_comparison_plots


def run_pipeline(
    *,
    mode: str = "synthetic",
    segment_dir: Path | None = None,
    output_dir: Path = Path("person_4_evaluation/results"),
    seed: int = 42,
    skip_benchmarks: bool = False,
) -> None:
    """Execute evaluation, plots, and optional benchmarks in one command."""
    if mode == "dataset":
        if segment_dir is None:
            raise ValueError("--segment is required when --mode=dataset")
        summary = run_dataset_eval(segment_dir, output_dir)
    else:
        summary = run_synthetic_suite(output_dir, seed=seed)
        generate_comparison_plots(output_dir, scenario_name="urban_maneuver", seed=seed)

    print(f"Evaluation complete ({summary['mode']}). Frame: {summary['frame']}")
    for row in summary["metrics"]:
        prefix = f"[{row['scenario']}] " if "scenario" in row else ""
        print(
            f"  {prefix}{row['method']:16s}  RMSE={row['rmse_m']:.3f} m  "
            f"MAE={row['mean_error_m']:.3f} m  P95={row['p95_error_m']:.3f} m"
        )

    if not skip_benchmarks:
        run_benchmarks(output_dir / "metrics", seed=seed)
        slopes = analyze_complexity(
            output_dir / "metrics" / "unified_benchmark.csv",
            output_dir / "plots",
        )
        print("Empirical complexity slopes (log-log, expected ~1.0):")
        for method, slope in slopes.items():
            print(f"  {method:16s}  slope = {slope:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "dataset"), default="synthetic")
    parser.add_argument("--segment", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("person_4_evaluation/results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-benchmarks", action="store_true")
    args = parser.parse_args()
    run_pipeline(
        mode=args.mode,
        segment_dir=args.segment,
        output_dir=args.output,
        seed=args.seed,
        skip_benchmarks=args.skip_benchmarks,
    )


if __name__ == "__main__":
    main()
