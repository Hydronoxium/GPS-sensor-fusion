"""Run standardized 4-method evaluation on synthetic scenarios or processed data."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from common.data_loader import load_segment_dir
from common.preprocessing import check_aligned_pair
from person_4_evaluation.src.evaluator import FilterConfig, evaluate_outputs, run_all_filters
from person_4_evaluation.src.metrics import checkpoint_crossing_delay_s
from person_4_evaluation.src.synthetic import generate_scenario


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_synthetic_suite(
    output_dir: Path,
    *,
    scenarios: tuple[str, ...] = ("urban_maneuver", "sharp_turn", "straight_accel", "circle"),
    seed: int = 42,
    warmup_s: float = 1.0,
    config: FilterConfig = FilterConfig(),
) -> dict[str, Any]:
    """Evaluate all four filters across multiple controlled ENU synthetic scenarios."""
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    lag_checks: list[dict[str, Any]] = []

    for name in scenarios:
        sc = generate_scenario(name=name, seed=seed)
        outputs = run_all_filters(sc.gps, acceleration=sc.acceleration, config=config)
        rows = evaluate_outputs(outputs, sc.gps, sc.reference, warmup_s=warmup_s)
        for row in rows:
            all_rows.append({"scenario": name, **row})

        if name == "sharp_turn":
            clean = generate_scenario(
                name="sharp_turn",
                gps_noise_std_m=0.0,
                accel_noise_std=0.0,
                seed=seed,
            )
            clean_out = run_all_filters(
                clean.gps, acceleration=clean.acceleration, config=config
            )
            for method, out in clean_out.items():
                chk = checkpoint_crossing_delay_s(
                    clean.reference[:, 0],
                    out["positions"][:, 0],  # east coordinate
                    clean.reference[:, 1],
                    threshold=10.0,
                )
                lag_checks.append({"scenario": name, "method": method, **chk})

    _write_csv(metrics_dir / "synthetic_metrics.csv", all_rows)
    if lag_checks:
        _write_csv(metrics_dir / "checkpoint_delay.csv", lag_checks)

    summary = {
        "mode": "synthetic",
        "frame": "ENU (x=east, y=north, metres)",
        "seed": seed,
        "warmup_s": warmup_s,
        "config": asdict(config),
        "scenarios": list(scenarios),
        "metrics": all_rows,
        "checkpoint_delay": lag_checks,
    }
    (metrics_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def run_dataset_eval(
    segment_dir: Path,
    output_dir: Path,
    *,
    warmup_s: float = 1.0,
    max_gap_s: float = 1.0,
    config: FilterConfig = FilterConfig(),
) -> dict[str, Any]:
    """Evaluate all four filters on one preprocessed ENU segment directory."""
    data = load_segment_dir(segment_dir, require_acceleration=False)
    gps = data["gps"]
    reference = data["reference"]
    acceleration = data["acceleration"]
    assert gps is not None and reference is not None

    check_aligned_pair(gps, reference, max_gap_s=max_gap_s)
    outputs = run_all_filters(gps, acceleration=acceleration, config=config)
    rows = evaluate_outputs(
        outputs, gps, reference, warmup_s=warmup_s, max_gap_s=max_gap_s
    )

    metrics_dir = output_dir / "metrics"
    _write_csv(metrics_dir / "dataset_metrics.csv", rows)
    summary = {
        "mode": "dataset",
        "segment_dir": str(segment_dir),
        "frame": "ENU (x=east, y=north, metres)",
        "warmup_s": warmup_s,
        "max_gap_s": max_gap_s,
        "has_acceleration": acceleration is not None,
        "config": asdict(config),
        "metrics": rows,
    }
    (metrics_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("person_4_evaluation/results"),
        help="Output directory for metrics CSV/JSON files.",
    )
    parser.add_argument(
        "--segment",
        type=Path,
        default=None,
        help="Optional preprocessed ENU segment directory (gps.csv, reference.csv, optional acceleration.csv).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-s", type=float, default=1.0)
    args = parser.parse_args()

    if args.segment is not None:
        summary = run_dataset_eval(args.segment, args.output, warmup_s=args.warmup_s)
    else:
        summary = run_synthetic_suite(args.output, seed=args.seed, warmup_s=args.warmup_s)

    print(f"Saved evaluation summary to {args.output / 'metrics' / 'summary.json'}")
    for row in summary["metrics"][:8]:
        prefix = f"[{row['scenario']}] " if "scenario" in row else ""
        print(
            f"  {prefix}{row['method']:16s}  RMSE={row['rmse_m']:.3f} m  "
            f"MAE={row['mean_error_m']:.3f} m  P95={row['p95_error_m']:.3f} m"
        )


if __name__ == "__main__":
    main()
