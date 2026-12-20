"""Two-dimensional constant-velocity alpha-beta tracker using GPS fixes."""

import numpy as np


def _finite_gain(name: str, value) -> float:
    scalar = np.asarray(value)
    if scalar.ndim != 0 or scalar.dtype.kind not in "iuf" or not np.isfinite(float(scalar)):
        raise ValueError(f"{name} must be a finite real scalar.")
    return float(scalar)


def run_filter(
    gps, *, alpha: float, beta: float, acceleration=None
) -> dict[str, np.ndarray]:
    """Track one continuous segment of [seconds, east metres, north metres].

    Initialize at the first fix with zero velocity. Return timestamps (N,),
    corrected positions (N, 2) in metres and velocities (N, 2) in m/s.
    Split long gaps before calling this function. Only GPS is supported.

    Both gains are dimensionless. Finite gains outside the fixed-step
    stability region are allowed for stress tests. Numerical overflow
    raises FloatingPointError instead of returning a partial trajectory.
    """
    if acceleration is not None:
        raise ValueError("The alpha-beta filter accepts GPS measurements only.")
    alpha = _finite_gain("alpha", alpha)
    beta = _finite_gain("beta", beta)

    fixes = np.asarray(gps)
    if fixes.ndim != 2 or fixes.shape[1] != 3 or len(fixes) == 0:
        raise ValueError("Expected a nonempty GPS array with shape (N, 3).")
    if fixes.dtype.kind not in "iuf":
        raise ValueError("GPS timestamps and positions must be real numbers.")
    fixes = fixes.astype(np.float64, copy=False)
    if not np.isfinite(fixes).all():
        raise ValueError("GPS timestamps and positions must be finite.")
    timestamps = fixes[:, 0].copy()
    if np.any(timestamps[1:] <= timestamps[:-1]):
        raise ValueError("GPS timestamps must be strictly increasing.")

    # Each row holds [east, north, east velocity, north velocity].
    states = np.zeros((len(fixes), 4))
    states[0, :2] = fixes[0, 1:]

    transition = np.eye(4)
    observation = np.eye(2, 4)
    gain_matrix = np.zeros((4, 2))
    gain_matrix[0, 0] = gain_matrix[1, 1] = alpha

    with np.errstate(over="raise", divide="raise", invalid="raise"):
        for index in range(1, len(fixes)):
            elapsed = timestamps[index] - timestamps[index - 1]
            # F advances position by velocity times the actual interval.
            transition[0, 2] = transition[1, 3] = elapsed
            predicted = transition @ states[index - 1]
            residual = fixes[index, 1:] - observation @ predicted

            # K uses the same residual in metres for both corrections.
            # Dividing by elapsed seconds gives the velocity update in m/s.
            gain_matrix[2, 0] = gain_matrix[3, 1] = beta / elapsed
            states[index] = predicted + gain_matrix @ residual

    return {
        "timestamps": timestamps,
        "positions": states[:, :2],
        "velocities": states[:, 2:],
    }
