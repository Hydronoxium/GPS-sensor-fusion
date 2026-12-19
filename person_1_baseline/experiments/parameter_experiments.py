"""Compare the two baselines on one pre-aligned track."""

import argparse
import csv
import sys

import numpy as np

from person_1_baseline.src import moving_average, raw_gps
from person_1_baseline.src._gps import copy_gps

DEFAULT_WINDOWS = (1, 3, 5, 9, 15, 21)


def position_errors(estimated_xy, truth_xy):
    """Return position RMSE and mean Euclidean distance in metres."""
    estimated = np.asarray(estimated_xy, dtype=float)
    truth = np.asarray(truth_xy, dtype=float)
    if estimated.shape != truth.shape or estimated.ndim != 2 or estimated.shape[1] != 2:
        raise ValueError("Expected matching (N, 2) position arrays")
    if not len(truth) or not np.isfinite(estimated).all() or not np.isfinite(truth).all():
        raise ValueError("Expected nonempty finite positions")
    dx, dy = (estimated - truth).T
    # Sum across coordinates first so each timestamp contributes one distance.
    squared_distance = dx**2 + dy**2
    return np.sqrt(squared_distance.mean()), np.sqrt(squared_distance).mean()


def check_tracks(gps, truth, max_gap_s=None):
    """Validate one aligned segment without estimating or scoring positions."""
    raw = raw_gps.run_filter(gps)
    reference = copy_gps(truth)
    if not len(raw):
        raise ValueError("An evaluation track cannot be empty")
    if not np.array_equal(raw[:, 0], reference[:, 0]):
        raise ValueError("GPS and truth timestamps must match exactly")
    if max_gap_s is not None:
        if not np.isfinite(max_gap_s) or max_gap_s <= 0:
            raise ValueError("Maximum gap must be finite and positive")
        # Allow roundoff from subtracting floating-point elapsed seconds.
        tolerance = 4 * np.spacing(np.max(np.abs(raw[:, 0])))
        gaps = np.flatnonzero(np.diff(raw[:, 0]) > max_gap_s + tolerance)
        if gaps.size:
            raise ValueError(f"Gap exceeds limit after sample {gaps[0] + 1}. "
                             "Split both tracks at the same boundary before filtering.")
    return raw, reference


def sweep(gps, truth, windows=DEFAULT_WINDOWS, *, max_gap_s=None):
    """Score every method on the full track, including startup samples."""
    raw, reference = check_tracks(gps, truth, max_gap_s)
    windows = tuple(windows)
    if not windows or len(set(windows)) != len(windows):
        raise ValueError("Supply at least one window and avoid duplicates")

    def score(method, window, track):
        rmse, mean_error = position_errors(track[:, 1:], reference[:, 1:])
        return dict(method=method, window=window, samples=len(track),
                    rmse_m=rmse, mean_error_m=mean_error)

    rows = [score("raw_gps", None, raw)]
    for window in windows:
        # Always filter the original observations, never the preceding estimate.
        track = moving_average.run_filter(raw, window=window)
        rows.append(score("moving_average", window, track))
    return rows


def read_track(path):
    """Read a headered CSV in the agreed column order without resampling."""
    with open(path, encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        if next(reader, None) != ["timestamp", "x", "y"]:
            raise ValueError(f"{path} needs the header timestamp,x,y")
        return copy_gps(list(reader))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gps", help="GPS CSV with timestamp,x,y")
    parser.add_argument("truth", help="Aligned ground truth CSV with timestamp,x,y")
    parser.add_argument("--windows", nargs="+", type=int, default=DEFAULT_WINDOWS)
    parser.add_argument("--check-only", action="store_true",
                        help="Validate files without computing scores")
    parser.add_argument("--max-gap-s", type=float,
                        help="Reject consecutive timestamps farther apart than this many seconds")
    args = parser.parse_args()
    try:
        gps, truth = read_track(args.gps), read_track(args.truth)
        if args.check_only:
            check_tracks(gps, truth, args.max_gap_s)
            print("Track format and timestamp checks passed.")
            return
        rows = sweep(gps, truth, args.windows, max_gap_s=args.max_gap_s)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
