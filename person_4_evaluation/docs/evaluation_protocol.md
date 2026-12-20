# Evaluation Protocol (Person 4)

## Standardized Conventions

1. **Coordinate frame**: Local horizontal **ENU** (`x = east`, `y = north`, metres).
   - NCLT's published local projection uses **NED** (`north`, `east`). Use `common.coordinate_transforms.ned_to_enu` / `nclt_latlon_to_enu` / `nclt_antenna_enu` before scoring or filtering.
2. **Timestamps**: Strictly increasing elapsed seconds (`float64`) relative to one shared integer time origin.
3. **Filter boundary**: All four filters expose a standardized contract (`run_filter_standard` for Persons 1 and 3, `run_filter` for Person 2) taking read-only `(N, 3)` GPS arrays and returning `{"timestamps": (N,), "positions": (N, 2), "velocities": (N, 2) | None}`.
4. **No reference leakage**: Ground-truth timestamps, poses, and validity flags are never passed to any filter.
5. **Fair scoring**: All four methods are evaluated on identical GPS observations, identical reference positions, and the same warm-up mask (`t >= t[0] + warmup_s`).

## Metrics Reported

- **RMSE** (`rmse_m`), **Mean Euclidean Error** (`mean_error_m`), **Median**, **P95**, and **Max** radial error in metres.
- Per-axis RMSE (`rmse_east_m`, `rmse_north_m`).
- **Lag / Delay**:
  - `estimated_lag_samples`: integer shift minimizing MSE against reference.
  - `checkpoint_delay_s`: linearly interpolated crossing delay on the noise-free `sharp_turn` control (`east >= 10 m`).
- **Runtime / Complexity**: Median wall-clock time across repeated trials, cost per step (`ns/sample`), and empirical log-log slope (`N` vs median runtime).
