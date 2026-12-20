# GPS sensor fusion and filtering

Compare raw GPS, a causal moving average, an α–β filter, and a constant-velocity Kalman filter fusing GPS and horizontal acceleration. The study measures path error against a known route, lag, sensitivity to filter parameters (window size, α/β, Q/R), and computational cost per step.

## Standardized Interface & Coordinate Frame

All four methods and shared preprocessing follow the contract in [integration/README.md](integration/README.md):

- **Coordinate frame**: Local horizontal ENU metres with **`x = east, y = north`**.
- **Timestamps**: Strictly increasing elapsed seconds (`float64`) from a shared integer origin.
- **Filter API**: `run_filter(gps, *, acceleration=None, **params)` returning a dict with `timestamps (N,)`, `positions (N, 2)`, and `velocities (N, 2) | None`.
- **No reference leakage**: Filters never receive ground-truth timestamps, poses, or validity flags.

## Local Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

On Windows PowerShell use `.venv\Scripts\python.exe`. Core methods use only Python and NumPy; Matplotlib is used for figures and pytest for tests.

## Quick Start

```bash
# Run the full test suite (no NCLT download required)
.venv/bin/python -m pytest -q

# Run the unified 4-method comparison + benchmarks + plots (synthetic demo by default)
.venv/bin/python run_all.py

# Run on processed NCLT data once downloaded to data/raw/nclt/2012-01-08/
.venv/bin/python run_all.py --mode nclt
```

## Team Ownership

| Owner | Directory | Responsibility | Branch |
| --- | --- | --- | --- |
| Person 1 | `person_1_baseline/` | Raw GPS and rolling mean | `feature/baseline` |
| Person 2 | `person_2_alpha_beta/` | 2D α–β tracking and gain sensitivity | `feature/alpha-beta` |
| Person 3 | `person_3_kalman/` | GPS and accelerometer fusion, Q/R sensitivity | `feature/kalman` |
| Person 4 | `person_4_evaluation/` | Data preparation, shared preprocessing, metrics, benchmarks & integration | `feature/evaluation` |

See [data/raw/README.md](data/raw/README.md) and [person_4_evaluation/docs/evaluation_protocol.md](person_4_evaluation/docs/evaluation_protocol.md) for dataset provenance and evaluation rules. Record all AI interactions in `ai_use_log.csv`.
