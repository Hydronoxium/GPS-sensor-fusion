"""Local timing harness for the two Person 1 batch filters."""

import argparse
import csv
import sys
from time import perf_counter_ns

import numpy as np

from person_1_baseline.src import moving_average, raw_gps

SIZES = (100, 500, 1000, 5000, 10000)


def log_slope(sizes, times):
    """Least-squares slope of log(time) against log(size), with an intercept."""
    n = np.asarray(sizes, dtype=float)
    t = np.asarray(times, dtype=float)
    if n.ndim != 1 or n.shape != t.shape or np.unique(n).size < 2:
        raise ValueError("Need aligned vectors and at least two distinct sizes")
    if not (np.isfinite(n).all() and np.isfinite(t).all() and (n > 0).all() and (t > 0).all()):
        raise ValueError("Sizes and durations must be finite and positive")
    x = np.log(n)
    y = np.log(t)
    dx = x - x.mean()
    return (dx @ (y - y.mean())) / (dx @ dx)


def measure(track, window, repeats, clock=perf_counter_ns):
    """Warm up both functions, then alternate which one goes first."""
    methods = [
        ("raw_gps", raw_gps.run_filter, {}),
        ("moving_average", moving_average.run_filter, {"window": window}),
    ]
    samples = {name: [] for name, _, _ in methods}
    for _, run, params in methods:
        run(track, **params)
    for _ in range(repeats):
        for name, run, params in methods:
            start = clock()
            result = run(track, **params)
            elapsed = clock() - start
            del result  # Release the output outside the timed interval.
            samples[name].append(elapsed)
        methods.reverse()
    return samples


def benchmark(sizes=SIZES, window=5, repeats=10, clock=perf_counter_ns):
    if len(set(sizes)) < 5 or len(set(sizes)) != len(sizes) or min(sizes) < 1:
        raise ValueError("Choose at least five distinct positive sizes")
    if repeats < 2 or window < 1:
        raise ValueError("Use at least two repeats and a positive window")
    # Deterministic timing input only. The same prefixes go to both filters.
    t = np.arange(max(sizes), dtype=float)
    track = np.column_stack((t, t, -t))
    rows = []
    for n in sorted(sizes):
        samples = measure(track[:n], window, repeats, clock)
        for name, durations in samples.items():
            rows.append(dict(method=name, n=n, window=window if name == "moving_average" else None,
                             repeats=repeats, median_ns=np.median(durations),
                             mean_ns=np.mean(durations)))
    for method in ("raw_gps", "moving_average"):
        group = [row for row in rows if row["method"] == method]
        slope = log_slope([r["n"] for r in group], [r["median_ns"] for r in group])
        for row in group:
            row["median_log_slope"] = slope
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    try:
        rows = benchmark(args.sizes, args.window, args.repeats)
    except ValueError as error:
        parser.error(str(error))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
