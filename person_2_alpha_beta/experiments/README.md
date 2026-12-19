# Running the α–β experiments

Run these commands yourself from the repository root after the [environment setup](../../README.md). Review the code and choose the configuration before collecting measurements. The examples are starting settings, not selected gains. All three commands print JSON unless you put `--output` before the experiment name. Each output path must be new.

```powershell
$python = ".\.venv\Scripts\python.exe"
$module = "person_2_alpha_beta.experiments.parameter_experiments"
& $python -m $module --help
```

## Independent correctness check

Run from the repository root. Only this check requires FilterPy.

```powershell
.\.venv\Scripts\python.exe -m pip install -r person_2_alpha_beta/requirements-validation.txt
.\.venv\Scripts\python.exe -m person_2_alpha_beta.experiments.validate_filter
```

The script checks known states and invalid timestamps. It also compares each axis against [FilterPy's GHFilter](https://filterpy.readthedocs.io/en/latest/_modules/filterpy/gh/gh_filter.html#GHFilter), using `g=alpha`, `h=beta`, the first fix, zero initial velocity and each actual time step. Position and velocity comparisons use absolute and relative tolerances of `1e-12`. A mismatch raises an assertion. These small fixtures check implementation agreement only. They do not measure accuracy on a route.

## Gain sensitivity

Ask Person 4 for a continuous **tuning** segment and its scoring reference, following the [shared interface](../../integration/README.md). Both files need a `timestamp,x,y` header, seconds relative to the same origin and east/north coordinates in metres. The example filenames below are placeholders.

```powershell
& $python -m $module --output person_2_alpha_beta/results/tuning.json sensitivity --gps data/processed/tuning_gps.csv --reference data/processed/tuning_scored_reference.csv --alphas 0.2 0.5 0.8 --betas 0.05 0.2 0.5
```

Use a reference already aligned to the GPS fixes selected for scoring. Omit unscored timestamps from the reference only. The runner processes every GPS row for each gain pair and scores only the exact reference timestamps. It rejects mismatches instead of silently dropping times. Never pass raw NCLT poses directly. Keep the final evaluation segment separate.

The command records radial RMSE and mean Euclidean error in metres. A numerical failure leaves that gain pair without scores. A finite result alone cannot establish stability.

## Fixed-step stability

```powershell
& $python -m $module --output person_2_alpha_beta/results/stability.json stability --steps 100
```

The seven practice pairs are listed in `STABILITY_CASES` in A–G order. A stationary target at the origin has a one-metre eastward error in its first fix. All later fixes are exact, one second apart. Each trace includes initialization at index zero. Signed errors use estimate minus truth. The theoretical region comes from the fixed-step inequalities, independently of whether the finite run completed. Do not extend that classification to irregular timestamps.

## Timing

```powershell
& $python -m $module --output person_2_alpha_beta/results/timing.json benchmark --sizes 100 500 1000 5000 10000 --repeats 7 --seed 255
```

The default timing workload uses seeded synthetic coordinates. Add `--gps data/processed/tuning_gps.csv` to use prefixes of a real segment instead. All sizes must fit that segment. For cross-method comparisons agree on identical files, sizes, hardware and repeat counts. The default timing gains are `--alpha 0.5 --beta 0.2`.

One warm-up per size precedes the measured calls. The clock includes input validation, matrix updates and output allocation. It excludes file I/O, input generation, scoring and JSON encoding. The runner retains raw nanoseconds per call, medians, median cost per fix and the fitted slope of log median runtime against log size. Keep the theoretical analysis separate from measured timings.

Keep the command, input versions, Git revision and machine details with each run. The local results directory ignores generated JSON files. The runner does not choose a winning configuration or prepare submission figures.
