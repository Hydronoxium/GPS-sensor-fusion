"""Controlled GPS stress cases for the Person 1 baselines."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .parameter_experiments import position_errors
from ..src import moving_average, raw_gps

ROUTES = ("straight", "circle", "turn", "accelerate", "brake")
HZ, DURATION, EVENT = 5, 60, 20
SPEED, RADIUS, CHECKPOINT = 5.0, 25.0, 10.0
RAMP, ACCEL = 5, 1.0


def route(name):
    """Return elapsed seconds, north and east in metres, including both ends."""
    t = np.arange(DURATION * HZ + 1) / HZ
    after = np.maximum(t - EVENT, 0)
    north = SPEED * t
    east = np.zeros_like(t)
    if name == "turn":
        north = SPEED * np.minimum(t, EVENT)
        east = SPEED * after
    elif name == "circle":
        angle = SPEED * t / RADIUS
        north = RADIUS * np.sin(angle)
        east = RADIUS * (1 - np.cos(angle))
    elif name in ("accelerate", "brake"):
        # Integrate a constant acceleration pulse and coast at the new speed.
        active = np.minimum(after, RAMP)
        sign = 1 if name == "accelerate" else -1
        north += sign * ACCEL * (0.5 * active**2 + active * (after - active))
    elif name != "straight":
        raise ValueError(f"Unknown route {name}")
    return np.column_stack((t, north, east))


def noisy_track(truth, standard_noise, sigma):
    gps = truth.copy()
    gps[:, 1:] += sigma * standard_noise
    return gps


def crossing(track):
    """Interpolate the first eastward checkpoint crossing after the turn."""
    hits = np.flatnonzero((track[:, 0] >= EVENT) & (track[:, 2] >= CHECKPOINT))
    if not len(hits):
        return None
    i = hits[0]
    if i == 0 or track[i - 1, 2] >= CHECKPOINT:
        return None
    t0, _, y0 = track[i - 1]
    t1, _, y1 = track[i]
    return t0 + (CHECKPOINT - y0) * (t1 - t0) / (y1 - y0)


def noise_variance(track, clean_track, start):
    """Estimate variance about the known zero mean on a common full-window interval."""
    # Subtraction cancels the motion response, including the filter's own delay.
    delta = track[start:, 1:] - clean_track[start:, 1:]
    if not len(delta):
        return dict(noise_samples=0, noise_var_n_m2=None, noise_var_e_m2=None)
    north, east = np.mean(delta**2, axis=0)
    return dict(noise_samples=len(delta), noise_var_n_m2=north, noise_var_e_m2=east)


def evaluate(name, truth, gps, sigma, seed, windows):
    # The same timestamps and event interval apply to all estimates.
    mask = (truth[:, 0] >= EVENT) & (truth[:, 0] < EVENT + RAMP)
    windows = tuple(windows)
    start = max(windows, default=1) - 1
    control = name == "turn" and sigma == 0
    target = crossing(truth) if control else None
    for window in (None, *windows):
        if window is None:
            method, track = "raw_gps", raw_gps.run_filter(gps)
            clean = truth
        else:
            method = "moving_average"
            track = moving_average.run_filter(gps, window=window)
            # Clean samples are used only for this synthetic diagnostic.
            clean = moving_average.run_filter(truth, window=window)
        rmse, mean = position_errors(track[:, 1:], truth[:, 1:])
        local, _ = position_errors(track[mask, 1:], truth[mask, 1:])
        reached = crossing(track) if control else None
        lag = None if reached is None or target is None else reached - target
        yield dict(route=name, seed=seed, sigma_m=sigma, method=method, window=window,
                   samples=len(track), rmse_m=rmse, mean_error_m=mean,
                   interval_rmse_m=local, checkpoint_delay_s=lag,
                   checkpoint_status=("measured" if lag is not None else
                                      "unreached" if control else "not_applicable"),
                   **noise_variance(track, clean, start))


def cases(args):
    for name in ROUTES:
        truth = route(name)
        for seed in args.seeds:
            # Pair noise realizations across severities and routes.
            noise = np.random.default_rng(seed).standard_normal((len(truth), 2))
            for sigma in args.noise:
                if sigma == 0 and seed != args.seeds[0]:
                    continue  # The clean control is identical for all seeds.
                gps = noisy_track(truth, noise, sigma)
                yield from evaluate(name, truth, gps, sigma, seed, args.windows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--noise", type=float, nargs="+", default=[0, 1, 3, 6, 12],
                        help="Per-axis GPS standard deviations in metres including zero")
    parser.add_argument("--windows", type=int, nargs="+", default=[1, 3, 5, 9, 21, 51, 101])
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    for values in (args.seeds, args.noise, args.windows):
        if len(set(values)) != len(values):
            parser.error("Duplicate parameter values")
    if min(args.seeds) < 0 or min(args.windows) < 1:
        parser.error("Use nonnegative seeds and positive windows")
    if not np.isfinite(args.noise).all() or min(args.noise) != 0 or max(args.noise) <= 0:
        parser.error("Include zero and at least one positive finite noise level")
    if args.output.exists():
        parser.error("Choose a new output folder")
    if args.check_only:
        print("Stress configuration valid. No experiments run.")
        return

    args.output.mkdir(parents=True, exist_ok=False)
    settings = dict(vars(args), numpy=np.__version__, routes=ROUTES, hz=HZ,
                    noise_start_index=max(args.windows) - 1,
                    duration_s=DURATION, event_s=EVENT, ramp_s=RAMP, speed_mps=SPEED,
                    radius_m=RADIUS, acceleration_mps2=ACCEL, checkpoint_m=CHECKPOINT)
    (args.output / "config.json").write_text(json.dumps(settings, default=str, indent=2),
                                              encoding="utf-8")
    with (args.output / "stress.csv").open("x", newline="", encoding="utf-8") as file:
        rows = cases(args)
        first = next(rows)
        writer = csv.DictWriter(file, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
