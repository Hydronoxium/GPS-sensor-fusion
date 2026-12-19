"""Read-only consistency checks for a Person 1 run. Never run filters or timers."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .experiments.parameter_experiments import check_tracks, read_track
from .experiments.runtime_benchmark import log_slope


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return np.allclose(a, b, rtol=1e-9, atol=1e-9)


def indexed(records, key, expected, label):
    """Require each configured case exactly once, regardless of row order."""
    result = {}
    for row in records:
        case = key(row)
        checked(case not in result, f"{label}: duplicate case {case}")
        checked(case in expected, f"{label}: unexpected case {case}")
        result[case] = row
    missing = expected.difference(result)
    if missing:
        raise ValueError(f"{label}: missing case {next(iter(missing))}")
    return result


def method(row):
    if row["method"] == "raw_gps" and row["window"] == "":
        return None
    checked(row["method"] == "moving_average", "Invalid method or raw GPS window")
    return int(row["window"])


def errors(row, count):
    rmse, mean = float(row["rmse_m"]), float(row["mean_error_m"])
    checked(int(row["samples"]) == count, "Unexpected sample count")
    # For nonnegative distances the RMS must be at least the arithmetic mean.
    checked(np.isfinite([rmse, mean]).all() and min(rmse, mean) >= 0
            and (rmse >= mean or close(rmse, mean)), "Invalid error summary")
    return rmse, mean


def check_pilot(gps, truth, tracks, scores, config):
    checked(tracks.shape == (len(gps), 9) and np.isfinite(tracks).all(),
            "tracks.csv: invalid shape or nonfinite values")
    checked(np.array_equal(tracks[:, :3], gps), "tracks.csv: GPS or timestamp mismatch")
    checked(np.array_equal(tracks[:, 3:5], truth[:, 1:]), "tracks.csv: reference mismatch")
    summaries = indexed(scores, method, {None, *config["windows"]}, "sensitivity.csv")
    metrics = {w: errors(row, len(gps)) for w, row in summaries.items()}
    if 1 in metrics:
        checked(close(metrics[1], metrics[None]), "Window 1 must match raw GPS")
    # Check saved distances against coordinates independently of the scoring helper.
    for w, start, column in ((None, 1, 7), (config["window"], 5, 8)):
        delta = tracks[:, start:start + 2] - truth[:, 1:]
        distance = np.sqrt(np.sum(delta**2, axis=1))
        checked(close(distance, tracks[:, column]), f"tracks.csv: distance mismatch for {w}")
        summary = np.sqrt(np.mean(distance**2)), np.mean(distance)
        checked(close(summary, metrics[w]), f"sensitivity.csv: score mismatch for {w}")


def check_runtime(records, config):
    sizes = config["sizes"]
    windows = (None, config["window"])
    expected = {(n, w) for n in sizes for w in windows}
    data = indexed(records, lambda r: (int(r["n"]), method(r)), expected, "runtime.csv")
    for w in windows:
        group = [data[n, w] for n in sizes]
        checked(all(int(r["repeats"]) == config["repeats"] for r in group),
                "runtime.csv: repetition count mismatch")
        means = np.array([float(r["mean_ns"]) for r in group])
        checked(np.isfinite(means).all() and (means > 0).all(), "runtime.csv: invalid mean")
        slope = log_slope(sizes, [float(r["median_ns"]) for r in group])
        checked(close(slope, [float(r["median_log_slope"]) for r in group]),
                "runtime.csv: inconsistent log slope")


def check_noise(row, count, sigma):
    checked(int(row["noise_samples"]) == count, "stress.csv: noise sample count mismatch")
    for field in ("noise_var_n_m2", "noise_var_e_m2"):
        if count == 0:
            checked(row[field] == "", "stress.csv: expected blank variance")
            continue
        value = float(row[field])
        checked(np.isfinite(value) and value >= 0, "stress.csv: invalid noise variance")
        if sigma == 0:
            checked(value == 0, "stress.csv: clean control has noise")


def check_stress(records, config):
    seeds = config["seeds"]
    expected = {(route, seed, sigma, w)
                for route in config["routes"] for sigma in config["noise"]
                for seed in (seeds if sigma else seeds[:1])
                for w in (None, *config["windows"])}
    def key(row):
        return row["route"], int(row["seed"]), float(row["sigma_m"]), method(row)

    data = indexed(records, key, expected, "stress.csv")
    count = config["duration_s"] * config["hz"] + 1
    # Earlier runs omit this setting and have no noise columns.
    start = config.get("noise_start_index")
    if start is not None:
        checked(start == max(config["windows"]) - 1, "stress.csv: invalid noise start")
    for (route, seed, sigma, w), row in data.items():
        if start is not None:
            check_noise(row, max(0, count - start), sigma)
        errors(row, count)
        local = float(row["interval_rmse_m"])
        checked(np.isfinite(local) and local >= 0, "stress.csv: invalid interval error")
        status, delay = row["checkpoint_status"], row["checkpoint_delay_s"]
        if route == "turn" and sigma == 0:
            checked((status == "measured" and np.isfinite(float(delay))) or
                    (status == "unreached" and delay == ""), "stress.csv: invalid checkpoint")
        else:
            checked(status == "not_applicable" and delay == "", "stress.csv: unexpected delay")
        if w == 1:
            raw = data[route, seed, sigma, None]
            fields = ("rmse_m", "mean_error_m", "interval_rmse_m", "checkpoint_status",
                      "checkpoint_delay_s")
            if start is not None:
                fields += ("noise_var_n_m2", "noise_var_e_m2")
            checked(all(row[k] == raw[k] for k in fields), "stress.csv: window 1 mismatch")


def verify(folder):
    pilot, stress = folder / "pilot", folder / "stress"
    config = json.loads((pilot / "config.json").read_text(encoding="utf-8"))
    settings = json.loads((stress / "config.json").read_text(encoding="utf-8"))
    gps, truth = check_tracks(read_track(folder / "inputs/gps.csv"),
                              read_track(folder / "inputs/truth.csv"), config["max_gap_s"])
    with (pilot / "tracks.csv").open(encoding="utf-8") as stream:
        checked(stream.readline().strip() ==
                "timestamp,raw_n,raw_e,ref_n,ref_e,avg_n,avg_e,raw_error_m,avg_error_m",
                "tracks.csv: unexpected columns")
        tracks = np.loadtxt(stream, delimiter=",", ndmin=2)
    check_pilot(gps, truth, tracks, rows(pilot / "sensitivity.csv"), config)
    check_runtime(rows(pilot / "runtime.csv"), config)
    check_stress(rows(stress / "stress.csv"), settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        verify(args.folder)
    except (ValueError, OSError, TypeError, KeyError, csv.Error) as error:
        parser.error(str(error))
    print("Saved baseline CSV checks passed.")


if __name__ == "__main__":
    main()
