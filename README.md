# GPS-sensor-fusion
Constant-velocity Kalman filter fusing GPS and accelerometer vs α–β filter vs moving average vs raw GPS. Compare path error against a known route,lag,sensitivity to the Q and R settings, and cost per step.

## Development setup

[Person 1](person_1_baseline/README.md) provides the raw GPS and rolling mean
baselines, test suite and pilot runner. The root run_all.py is reserved for the
four-method comparison and is currently empty.

Use Python 3.12 (local setup checked with 3.12.10). From the repository root
in PowerShell, skip the first command if a 3.12 virtual environment already exists.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import numpy, matplotlib, pytest"
```

For macOS or Linux, create the environment with `python3.12 -m venv .venv`
and use `.venv/bin/python` for the remaining commands. In your editor select
the Python interpreter inside .venv. Only direct dependencies are pinned.

## Check a fresh checkout

The baseline tests run without the NCLT downloads or any saved results.
From the repository root with the virtual environment activated, run

```powershell
python -m pytest -q person_1_baseline/tests
```

For the real-data pilot, follow the [NCLT setup and handoff](person_1_baseline/docs/real_data.md)
and run `python -m person_1_baseline.run_all --check-only` first. See the
[Person 1 runner](person_1_baseline/README.md#reproduce-the-person-1-experiments)
for the full experiment command. Input files and generated results stay local.

## Working together

| Directory | Responsibility | Suggested branch |
| --- | --- | --- |
| person_1_baseline | Raw GPS and rolling mean | feature/baseline |
| person_2_alpha_beta | Position and velocity tracking | feature/alpha-beta |
| person_3_kalman | GPS and acceleration fusion | feature/kalman |
| person_4_evaluation | Data preparation, reference trajectory and metrics | feature/evaluation |

Coordinate shared changes through pull requests. Implement core methods with
Python and NumPy. Use pytest for checks and Matplotlib for team-run figures.

Keep original downloads in `data/raw/` and derived files in `data/processed/`.
Record source, license, timestamps, coordinate frame and preprocessing before
comparing methods. Use the same GPS samples, reference and scoring interval.
Document seeds and parameters for each run. Generated results are ignored locally.

Record each AI interaction in `ai_use_log.csv`. Team members must review and
test suggestions, write their own derivations, reports and slides, and generate
and interpret their own experimental outputs.
