# Shared trajectory interface

Proposed for team review before implementation. Person 4 prepares the data once per run. Persons 1–3 use the same GPS rows in the same order. Only the Kalman filter receives acceleration. Only the evaluator sees the reference.

## One continuous segment per call

Use separate CSVs with headers and the following column order. Load each as a two-dimensional NumPy `float64` array. Keep original files and integer sensor timestamps separately for auditing.

- `gps.csv` has `timestamp,x,y` and shape `(N, 3)`. Each row is one valid, unsmoothed horizontal fix.
- `acceleration.csv` has `timestamp,ax,ay` and shape `(M, 3)`. Each row is one calibrated, gravity-compensated horizontal sample in m/s². Keep the original sampling cadence.
- `reference.csv` has `timestamp,x,y` and shape `(K, 3)`. It holds reference positions for scoring. Preserve unavailable intervals explicitly in the preprocessing metadata.

Use seconds relative to the first valid GPS fix of the session. Subtract this one origin from all sensor clocks after synchronization, before converting integer ticks to seconds. Earlier IMU samples can have negative times. Use metres with x east and y north in one fixed local frame. Record its origin, tracked physical point, axis conventions and source units. See the [NCLT mapping](../data/raw/README.md).

## Filter boundary

Each module exposes `run_filter(gps, *, acceleration=None, **params)`. This is a proposed API, not a runnable entry point yet.

- Raw GPS has no tuning parameters. Moving average takes a positive integer `window` in samples. The α–β filter takes dimensionless `alpha` and `beta`. The Kalman filter requires acceleration and a documented noise and initialization configuration.
- Treat inputs as read-only. Reject empty GPS arrays, invalid shapes, nonfinite values and duplicate or decreasing times. Do not silently sort, fill, resample or discard rows inside a filter.
- Return a dictionary with `timestamps` of shape `(N,)` identical to the GPS times, `positions` of shape `(N, 2)`, and `velocities` of shape `(N, 2)` in m/s for the two trackers or `None` for the baselines. Optional `diagnostics` must be separate from these fields.
- Emit the first fix as the first position. Initialize tracker velocity to zero. Average only the available prefix until the window fills. A single GPS fix produces one estimate without a prediction step.
- At each later fix use the actual positive elapsed time. For α–β, return the corrected state at the current fix. For Kalman prediction, integrate over the GPS interval using only measurements available by the update. Hold each acceleration sample from its timestamp to the next sample or interval end, splitting at sample times. Require a fresh sample at or before the interval start. Never use a future sample to fill an earlier gap.

## Fair evaluation

1. Before tuning, record the session, split boundaries, time origin, maximum permitted GPS gap, IMU sample age, reference interpolation gap, and any warm-up duration. Choose limits after inspecting the source cadence. Keep tuning and evaluation segments disjoint.
2. Remove unusable GPS fixes once in preprocessing. Retain irregular intervals within the agreed gap limit. Split all methods at longer gaps or inadequate IMU coverage for a four-way run. Reset state at each segment. Record excluded spans and reasons. Never replace missing acceleration with zero.
3. Run filters without access to reference timestamps, poses or validity flags. At scoring time match an exact reference sample or linearly interpolate between two valid bracketing positions within the agreed gap. Exclude missing spans and times outside coverage. Never extrapolate.
4. Apply one reference and warm-up mask to every output. Reject mismatched times, missing predictions or nonfinite outputs instead of shrinking a single method's scoring interval. Report when no timestamps remain.

For Person 2, check a single fix, repeated stationary positions, motion along one axis, unequal time steps and duplicate times before any gain sweep. Verify that changing the reference cannot change filter output.
