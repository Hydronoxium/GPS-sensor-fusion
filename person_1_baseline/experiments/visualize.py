"""Run the Person 1 comparison and save four figures with their source data."""
import argparse
import csv
import json
from pathlib import Path
import platform

import numpy as np

from .parameter_experiments import DEFAULT_WINDOWS, check_tracks, read_track, sweep
from .runtime_benchmark import SIZES, benchmark
from ..src import moving_average

PILOT = Path("data/processed/nclt/2012-01-08/mode2")
RAW, AVG, REF = "#ad5216", "#006f83", "#252b38"


def validate(args):
    if args.output.exists():
        raise ValueError("Choose a new output directory to preserve previous runs")
    if args.window < 2 or args.window not in args.windows:
        raise ValueError("Choose a display window >= 2 included in --windows")
    if min(args.windows) < 1 or len(set(args.windows)) != len(args.windows) or len(args.windows) < 2:
        raise ValueError("Supply at least two distinct positive windows without duplicates")
    if args.repeats < 2:
        raise ValueError("At least two timing repetitions are required")
    if len(set(args.sizes)) != len(args.sizes) or len(args.sizes) < 5 or min(args.sizes) < 1:
        raise ValueError("Supply at least five distinct positive sizes without duplicates")
    if args.gps.resolve() == args.truth.resolve():
        raise ValueError("Supply separate GPS and reference files")
    raw, truth = check_tracks(read_track(args.gps), read_track(args.truth), args.max_gap_s)
    if len(raw) < max(args.windows):
        raise ValueError("Track must fill the largest window for this comparison")
    return raw, truth


def series(raw, truth, window):
    avg = moving_average.run_filter(raw, window=window)
    # NCLT stores north first. Use east horizontally and north vertically.
    def distance(track):
        delta = track[:, 1:] - truth[:, 1:]
        return np.hypot(delta[:, 0], delta[:, 1])
    return np.column_stack((raw, truth[:, 1:], avg[:, 1:], distance(raw), distance(avg)))


def save_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw(plt, out, tracks, scores, times, window):
    label = f"Moving average (W={window})"

    def finish(fig, ax, name, title, x, y):
        ax.set(title=title, xlabel=x, ylabel=y)
        ax.grid(True, alpha=0.2)
        ax.legend(frameon=True)
        fig.savefig(out / f"{name}.png", dpi=200)
        plt.close(fig)

    t, n, e, tn, te, an, ae, raw_err, avg_err = tracks.T
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    ax.scatter(e, n, s=5, color=RAW, alpha=0.5, label="Raw GPS")
    ax.plot(ae, an, color=AVG, linewidth=1.6, label=label)
    ax.plot(te, tn, color=REF, linestyle="--", linewidth=1.1, label="Reference")
    ax.set_aspect("equal", adjustable="box")
    finish(fig, ax, "trajectory", "GPS trajectory", "East (m)", "North (m)")

    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    ax.plot(t, raw_err, color=RAW, linewidth=1, alpha=0.75, label="Raw GPS")
    ax.plot(t, avg_err, color=AVG, linewidth=1.2, label=label)
    ax.set_ylim(bottom=0)
    finish(fig, ax, "error", "Position error over time", "Elapsed time (s)", "Distance (m)")

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    windows = [r["window"] for r in scores[1:]]
    for key, title, color, marker in (("rmse_m", "RMSE", AVG, "o"),
                                      ("mean_error_m", "Mean distance", RAW, "s")):
        ax.plot(windows, [r[key] for r in scores[1:]], marker=marker, color=color,
                label=f"Moving average / {title}")
        ax.axhline(scores[0][key], color=color, linestyle="--", label=f"Raw GPS / {title}")
    ax.set_xticks(windows)
    ax.set_ylim(bottom=0)
    finish(fig, ax, "sensitivity", "Window sensitivity", "Window (samples)", "Error (m)")

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for method, title, color in (("raw_gps", "Raw GPS", RAW), ("moving_average", label, AVG)):
        rows = [r for r in times if r["method"] == method]
        sizes = np.array([r["n"] for r in rows])
        ms = np.array([r["median_ns"] for r in rows]) / 1e6
        slope = rows[0]["median_log_slope"]
        intercept = np.mean(np.log(ms) - slope * np.log(sizes))
        ax.loglog(sizes, ms, "o", color=color, label=title)
        ax.loglog(sizes, np.exp(intercept) * sizes**slope, "--", color=color,
                  label=f"{title} fit (slope {slope:.3f})")
    finish(fig, ax, "runtime", "Batch runtime on deterministic inputs",
           "Input size (samples)", "Median runtime (ms)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gps", type=Path, default=PILOT / "gps.csv")
    parser.add_argument("--truth", type=Path, default=PILOT / "truth.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--windows", type=int, nargs="+", default=DEFAULT_WINDOWS)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--max-gap-s", type=float, default=1.0)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        raw, truth = validate(args)
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))
    if args.check_only:
        print("Inputs and configuration passed. No experiments run.")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    config = dict(vars(args), python=platform.python_version(), platform=platform.platform(),
                  numpy=np.__version__, matplotlib=matplotlib.__version__)
    (out / "config.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
    tracks = series(raw, truth, args.window)
    scores = sweep(raw, truth, sorted(args.windows), max_gap_s=args.max_gap_s)
    times = benchmark(args.sizes, args.window, args.repeats)
    np.savetxt(out / "tracks.csv", tracks, delimiter=",", comments="",
               header="timestamp,raw_n,raw_e,ref_n,ref_e,avg_n,avg_e,raw_error_m,avg_error_m")
    save_rows(out / "sensitivity.csv", scores)
    save_rows(out / "runtime.csv", times)
    draw(plt, out, tracks, scores, times, args.window)
    print(f"Saved baseline comparison to {out}")


if __name__ == "__main__":
    main()
