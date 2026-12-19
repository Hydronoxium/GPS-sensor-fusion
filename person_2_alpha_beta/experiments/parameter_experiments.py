"""Student-run alpha-beta experiments. Invoke from the repository root with -m."""

import argparse
import csv
import json
import platform
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from person_2_alpha_beta.src.alpha_beta import run_filter


STABILITY_CASES = (
    (0.5, 0.2), (0.9, 0.8), (1.5, 1.5), (1.0, 2.0),
    (0.0, 0.5), (1.8, 0.3), (0.5, 3.5),
)


def read_positions(path):
    """Read a processed segment without sorting, dropping or interpolating rows."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source)
        if next(rows, None) != ["timestamp", "x", "y"]:
            raise ValueError(f"{path} must start with timestamp,x,y")
        data = np.asarray(list(rows), dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 3 or not np.isfinite(data).all():
        raise ValueError(f"{path} must contain one or more finite three-column rows")
    if np.any(data[1:, 0] <= data[:-1, 0]):
        raise ValueError(f"{path} timestamps must be strictly increasing")
    return data


def position_errors(positions, reference):
    """Compute radial errors in metres over the same selected fixes for every run."""
    delta = positions - reference
    distances = np.hypot(delta[:, 0], delta[:, 1])
    # Scale before squaring so a large finite error need not overflow.
    scale = distances.max()
    if scale == 0:
        return {"rmse_m": 0.0, "mean_error_m": 0.0}
    relative = distances / scale
    return {
        "rmse_m": float(scale * np.sqrt(np.mean(relative**2))),
        "mean_error_m": float(scale * np.mean(relative)),
    }


def sensitivity(gps, reference, alphas, betas):
    """Score a tuning segment against a preselected subset of its exact GPS times."""
    indices = np.searchsorted(gps[:, 0], reference[:, 0])
    if np.any(indices >= len(gps)) or not np.array_equal(gps[indices, 0], reference[:, 0]):
        raise ValueError("Every scoring timestamp must match a GPS timestamp exactly")

    runs = []
    for alpha, beta in product(alphas, betas):
        record = {"alpha": alpha, "beta": beta}
        try:
            with np.errstate(over="raise", invalid="raise"):
                result = run_filter(gps, alpha=alpha, beta=beta)
                errors = position_errors(result["positions"][indices], reference[:, 1:])
            record.update(status="ok", **errors)
        except FloatingPointError:
            record.update(status="numerical_failure")
        runs.append(record)
    return {"gps_count": len(gps), "scored_count": len(indices), "runs": runs}


def stability(steps):
    """Excite the tracker with one initial eastward error, then feed exact zero fixes."""
    if steps < 1:
        raise ValueError("At least one update is required")
    gps = np.zeros((steps + 1, 3))
    gps[:, 0] = np.arange(steps + 1)
    gps[0, 1] = 1.0
    runs = []
    for alpha, beta in STABILITY_CASES:
        # Fixed-interval Jury margins from the team's scalar error model.
        margin = min(beta, 4 - 2 * alpha - beta, 1 - abs(1 - alpha))
        region = "interior" if margin > 0 else "boundary" if margin == 0 else "outside"
        record = {"alpha": alpha, "beta": beta, "fixed_step_region": region}
        try:
            result = run_filter(gps, alpha=alpha, beta=beta)
            record.update(
                status="ok",
                east_error_m=result["positions"][:, 0].tolist(),
                east_velocity_error_mps=result["velocities"][:, 0].tolist(),
            )
        except FloatingPointError:
            record.update(status="numerical_failure")
        runs.append(record)
    return {"interval_s": 1, "runs": runs}


def log_slope(sizes, durations):
    """Least-squares slope of log runtime against log observation count."""
    log_sizes = np.log(sizes)
    log_times = np.log(durations)
    centered = log_sizes - log_sizes.mean()
    return float(centered @ (log_times - log_times.mean()) / (centered @ centered))


def benchmark(gps, sizes, repeats, alpha, beta, seed=255):
    """Time complete filter calls on shared prefixes, excluding preparation and I/O."""
    if len(set(sizes)) < 5 or len(set(sizes)) != len(sizes) or min(sizes) < 2:
        raise ValueError("Specify at least five distinct sizes of two or more fixes")
    if repeats < 3:
        raise ValueError("Use at least three timing repeats")
    if gps is None:
        count = max(sizes)
        rng = np.random.default_rng(seed)
        gps = np.column_stack((np.arange(count), rng.standard_normal((count, 2))))
    if max(sizes) > len(gps):
        raise ValueError("The largest requested size exceeds the GPS segment length")

    runs = []
    for size in sizes:
        segment = gps[:size]
        run_filter(segment, alpha=alpha, beta=beta)
        samples = []
        for _ in range(repeats):
            start = perf_counter_ns()
            run_filter(segment, alpha=alpha, beta=beta)
            samples.append(perf_counter_ns() - start)
        typical = median(samples)
        if typical <= 0:
            raise ValueError("Timer resolution insufficient for the requested size")
        runs.append({
            "size": size,
            "samples_ns": samples,
            "median_ns": typical,
            "median_ns_per_fix": typical / size,
        })
    slope = log_slope(sizes, [run["median_ns"] for run in runs])
    return {"runs": runs, "log_log_slope": slope}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSON file (default stdout)")
    commands = parser.add_subparsers(dest="experiment", required=True)

    sweep = commands.add_parser("sensitivity", help="Score all gain pairs on tuning data")
    sweep.add_argument("--gps", type=Path, required=True)
    sweep.add_argument("--reference", type=Path, required=True)
    sweep.add_argument("--alphas", nargs="+", type=float, required=True)
    sweep.add_argument("--betas", nargs="+", type=float, required=True)

    stress = commands.add_parser("stability", help="Run the seven fixed-step cases")
    stress.add_argument("--steps", type=int, default=100)

    timing = commands.add_parser("benchmark", help="Time GPS prefixes or seeded inputs")
    timing.add_argument("--gps", type=Path, help="Omit for a synthetic timing workload")
    timing.add_argument("--sizes", type=int, nargs="+", default=[100, 500, 1000, 5000, 10000])
    timing.add_argument("--repeats", type=int, default=7)
    timing.add_argument("--alpha", type=float, default=0.5)
    timing.add_argument("--beta", type=float, default=0.2)
    timing.add_argument("--seed", type=int, default=255)
    args = parser.parse_args()

    try:
        if args.output and args.output.exists():
            raise FileExistsError(f"Refusing to overwrite {args.output}")
        if args.experiment == "sensitivity":
            result = sensitivity(
                read_positions(args.gps), read_positions(args.reference),
                args.alphas, args.betas,
            )
        elif args.experiment == "stability":
            result = stability(args.steps)
        else:
            gps = read_positions(args.gps) if args.gps else None
            result = benchmark(gps, args.sizes, args.repeats, args.alpha, args.beta, args.seed)

        payload = {
            "configuration": vars(args),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "result": result,
        }
        encoded = json.dumps(payload, default=str, allow_nan=False, indent=2)
        if args.output:
            with args.output.open("x", encoding="utf-8") as target:
                print(encoded, file=target)
        else:
            print(encoded)
    except (OSError, ValueError, FloatingPointError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
