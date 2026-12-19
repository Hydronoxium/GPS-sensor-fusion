# Person 1 baseline development

## Reproduce the Person 1 experiments

Use Python 3.12 with the dependencies in the root requirements.txt. Keep the
two [NCLT raw downloads](docs/real_data.md) in data/raw/nclt/2012-01-08/.
From the repository root with the virtual environment activated, run

```powershell
python -m person_1_baseline.run_all
```

To check inputs without measuring, scoring or plotting, append `--check-only`.
This verifies both SHA-256 fingerprints, rebuilds the provisional segment in a
temporary directory, reads the CSVs back and validates both configurations.
It leaves no run folder. It does not verify rendering or reference accuracy.

Each full run uses a new timestamped directory under person_1_baseline/results/.
Override with `--output person_1_baseline/results/my_run` for a fresh named run.
The command uses the defaults documented below. Keep these folders together.

- `inputs/` holds the aligned pilot pair and time origin for this run.
- `pilot/` holds the real-track comparison, separate deterministic runtime
  measurements, four figures and settings.
- `stress/` holds the seeded synthetic cases and settings.
- `manifest.json` records the raw file fingerprints and expected files after
  both stages finish, all required files are nonempty and CSV checks pass.

An interrupted run may leave a partial folder. Check for a complete manifest
and use a fresh directory when retrying. Runtime varies between runs. Record
hardware separately and review the pilot assumptions with Person 4. This
command only covers the two Person 1 methods.

## Verify a saved run

The runner checks the CSVs before it writes the completion manifest. To repeat
those checks after copying a run to another machine, pass its directory from
the repository root. Replace my_run with the actual folder name.

```powershell
python -m person_1_baseline.verify_run person_1_baseline/results/my_run
```

The verifier reads the saved inputs, settings and CSVs without running filters,
timers or plots. It checks timestamps, source coordinates, per-point distances
and the matching summaries for raw GPS and the displayed window. It also checks
the window 1 identity when present, timing slopes, case coverage, repetition
counts and stress checkpoint fields. A failure exits with a nonzero status.
Preserve the original run for investigation.

This is a consistency check. It does not independently recompute every window,
validate physical reference accuracy, assess plot appearance or certify the
timing environment. The command works without the original raw archive.

## Filter interface

Proposed interface for review with Person 4. From the repository root use

```python
from person_1_baseline.src import moving_average, raw_gps

raw = raw_gps.run_filter(gps)
smoothed = moving_average.run_filter(gps, window=3)
```

Supply an N by 3 numeric array of elapsed seconds and local x and y in metres.
Both methods return a new float64 array with the same columns and timestamps.
Neither estimates velocity. Use an array of shape (0, 3) for an empty track.

Times must increase strictly. Gaps are accepted. Each sample has equal weight,
so a window spans a variable duration on irregular tracks. Split independent
trips before filtering. Resolve missing or nonfinite values consistently in
shared preprocessing. Neither baseline silently drops rows.

The moving average includes the current point and up to window - 1 earlier
points. The first output equals the first position. A window longer than the
track gives a running mean. Keep startup rows aligned when scoring all methods.

Run the deterministic checks from the repository root with
`python -m pytest -q person_1_baseline/tests` in the activated environment.

For code review, trace which original point leaves the circular buffer.
The rolling update takes constant work per sample and stores up to window
positions. Both batch functions take linear time and allocate linear output
space. Vectorized input validation also creates temporary linear-size masks.
These are theoretical costs. The runner saves measured times in pilot/runtime.csv.

### Person 4 integration example

After [preparing the pilot](docs/real_data.md#reproduce-the-pilot-inputs), the
following code loads the shared inputs. Keep the reference separate from all
filter calls. The NCLT pilot uses north first and east second.

```python
from pathlib import Path
import numpy as np
from person_1_baseline.experiments.parameter_experiments import check_tracks, read_track
from person_1_baseline.src import moving_average, raw_gps

folder = Path("data/processed/nclt/2012-01-08/mode2")
gps, truth = check_tracks(
    read_track(folder / "gps.csv"), read_track(folder / "truth.csv"), max_gap_s=1.0
)
origin_us = int((folder / "origin_us.txt").read_text(encoding="ascii"))
timestamps_us = origin_us + np.rint(gps[:, 0] * 1_000_000).astype(np.int64)

raw = raw_gps.run_filter(gps)
smoothed = moving_average.run_filter(gps, window=5)
for estimate in (raw, smoothed):
    np.testing.assert_array_equal(estimate[:, 0], truth[:, 0])
```

Use `timestamps_us` to align the higher-rate inertial stream on its original
UTIME clock. Do not reset the IMU clock at its first sample. Use the same
row selection for all methods if the team restricts the scoring interval.
Pass only columns `[:, 1:]` to position metrics. If comparing against a saved
run, use that run's `inputs/` directory in place of the prepared folder.

## Window sensitivity

After reviewing the code, run this command from the project root in the
activated environment with your own two aligned files. Paths are examples.

```powershell
python -m person_1_baseline.experiments.parameter_experiments data/processed/gps.csv data/processed/truth.csv --windows 1 3 5 9 15 21
```

Both CSVs need the exact header `timestamp,x,y`, identical elapsed times in
seconds, and the same local metric frame. Use independent reference positions.
The script rejects timestamp mismatches. It does no interpolation or alignment.
It prints CSV to the terminal and writes no files. The raw row has a blank
window. Window 1 serves as an identity check.

The default windows are sample counts chosen for initial exploration. Every
row gets equal weight, including startup. A window longer than the track never
fills. For a fair comparison, keep the input track and evaluation interval
fixed. If tuning a window, reserve a separate track for final evaluation.
Record sampling rate, track identifiers, windows and any preprocessing.
The local metrics are provisional pending integration with Person 4.

## Timing both baselines

After reviewing the code, run from the repository root in the activated environment.

```powershell
python -m person_1_baseline.experiments.runtime_benchmark --sizes 100 500 1000 5000 10000 --window 5 --repeats 10
```

This prints CSV to standard output. Each size uses a prefix of the same
deterministic track (t, t, -t). No random seed or ground truth is needed for
timing. Use a fixed window above 1 to exercise the rolling loop. Each filter
gets one warm-up per size. The order alternates between repetitions. Timing
includes input validation, output allocation and filtering, and excludes track
creation, output release, statistics and printing.

Record the command, hardware, OS, Python and NumPy versions with your run.
For each method plot n against median_ns with both axes logarithmic, using
n on the horizontal axis. median_log_slope is one fitted slope per method
repeated on its rows. Compare it with the predicted exponent of 1.
Consider fixed overhead on short tracks, memory traffic and other processes.
Repeat under similar conditions before drawing conclusions. Coordinate the
final four-method protocol with Person 4.

See [real-data handoff](docs/real_data.md) for dataset sources and input checks.

## Generate Person 1 figures locally

With the [pilot inputs](docs/real_data.md) prepared, review the script and
run from the repository root using the activated environment.

```powershell
python -m person_1_baseline.experiments.visualize --output person_1_baseline/results/plots/pilot01
```

Append `--check-only` to validate without running experiments. Use a new output
directory for every run. The output includes trajectory, error, sensitivity and
runtime PNGs, tracks.csv, sensitivity.csv, runtime.csv and config.json.
Keep these together so figures can be checked against the values used.

The defaults use the provisional NCLT mode 2 pair, x north and y east in metres,
elapsed seconds, a 1 s gap limit and W=5 for the route, error and timing plots.
Use `--window` to select a rolling window from `--windows 1 3 5 9 15 21`.
Every window uses the entire track including startup. The two log-log fits use
median timings on the separate deterministic benchmark inputs, with default
sizes 100, 500, 1000, 5000 and 10000 and ten repetitions. Timing varies by run.
Record hardware separately. Custom `--gps` and `--truth` files must follow the
same axis and timestamp conventions. The comparison covers Person 1 only.

## Controlled stress tests

After reviewing the code, use the activated environment from the repository root.
Choose a fresh folder per run. Append `--check-only` to validate settings only.

```powershell
python -m person_1_baseline.experiments.stress --output person_1_baseline/results/stress01
```

The command saves config.json and stress.csv. Keep these synthetic controls
separate from the real NCLT pilot. All routes last 60 s at 5 Hz including both
endpoints. Coordinates are north and east in metres. Straight and circular
motion use 5 m/s with a 25 m circle radius. At 20 s the turn changes instantly
from north to east. This idealized corner tests tracking response without
modeling vehicle dynamics. Separate tracks accelerate or brake at 1 m/s^2
for 5 s from the same initial speed, then maintain the resulting velocity.

Defaults are `--noise 0 1 3 6 12` metres per axis, `--seeds 42 43 44` and
`--windows 1 3 5 9 21 51 101` samples. Each seed reuses one independent
standard normal draw per axis and timestamp across routes and noise levels.
Each filter receives identical observations within a case. The noise-free
control runs once. Its seed identifies the first loop iteration only.

Full-track RMSE and mean distance include startup. interval_rmse_m uses the
same interval [20, 25) seconds for every method, including the two control
routes. For the noise-free turn only, checkpoint_delay_s compares the first
time the estimate reaches 10 m east with the reference crossing time.
Subtract reference time from estimate time, interpolating linearly between
adjacent samples. This measures response at that location, not general filter
delay. Check checkpoint_status before using blank delays. Never count an
unreached crossing as zero. The script does not rank methods or select a window.

### Synthetic noise diagnostics

For each baseline the stress script subtracts its clean-route output from
its noisy-route output at the same timestamps. The clean output is used for
diagnostics only. Position RMSE still compares against the original truth.
The noise columns do not apply to real GPS with unknown bias.

- `noise_var_n_m2` and `noise_var_e_m2` record the mean squared differences
  on each axis in square metres. The injected noise has known mean zero and
  both baselines are linear, so the reference mean for this variance estimate
  is zero. These are finite-run estimates, not theoretical predictions.
- `noise_samples` counts rows from `max(windows) - 1` (zero based) to the
  end for every method. If the largest window never fills, both variances
  are blank. Accuracy metrics retain their original intervals.
- Adjacent rolling outputs share measurements. Do not treat them as independent
  trials. Compare like seeds and noise levels, and remember that different
  routes reuse the same noise draws.

Earlier stress files without these fields remain readable. For a separate
stress-only run use the command above with a fresh output folder.
