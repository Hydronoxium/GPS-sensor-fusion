# GPS sensor fusion and filtering

Compare raw GPS, a moving average, an α–β filter and a constant-velocity Kalman filter with accelerometer input. The study will measure path error against a known route, lag, sensitivity to filter parameters (including Q and R) and cost per step.

**Phase 2.** Review the [dataset candidates and pilot session](data/raw/README.md) and the [proposed shared interface](integration/README.md). The Python entry points are empty. There is no experiment to run yet.

## Local setup

Use CPython 3.14 and run these commands from the repository root in PowerShell. Calling the virtual environment's Python directly works without shell activation.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import numpy, matplotlib; print(numpy.__version__, matplotlib.__version__)"
```

On macOS or Linux use `python3.14` to create the environment and `.venv/bin/python` for the remaining commands. The final command should print the two direct dependency versions pinned in `requirements.txt`. Use NumPy for first-principles implementations and Matplotlib for plotting. Keep external filter implementations confined to small validation cases.

## Team workflow

| Owner | Directory | Responsibility | Suggested branch |
| --- | --- | --- | --- |
| Person 1 | `person_1_baseline/` | Raw GPS and rolling mean | `feature/baseline` |
| Person 2 | `person_2_alpha_beta/` | 2D α–β tracking and gain sensitivity | `feature/alpha-beta` |
| Person 3 | `person_3_kalman/` | GPS and accelerometer fusion, Q/R sensitivity | `feature/kalman` |
| Person 4 | `person_4_evaluation/` | Data preparation, ground truth, metrics and integration | `feature/evaluation` |

Keep each member's code, experiments, results and notes in their own directory. Coordinate edits to `common/`, `benchmarks/`, `validation/` and `integration/` through reviewed pull requests. Record each AI interaction in `ai_use_log.csv`. Follow the AI255 brief for student-authored derivations, reports, slides and interpretation of results.

## Before implementing filters

1. Agree on timestamp units, a local metric coordinate frame, initialization, missing samples and evaluation intervals. Use the same GPS samples and ground truth for every method.
2. Verify the real dataset's license, citation, timestamps, reference trajectory and inertial sensor availability. Keep original files in `data/raw/` and derived files in `data/processed/`. Both directories ignore local data and allow a tracked `README.md` for provenance and preprocessing instructions.
3. Record seeds and configurations for synthetic cases. Validate each method on small known inputs before comparing results. Reserve `run_all.py` for the eventual single-command reproduction workflow.
