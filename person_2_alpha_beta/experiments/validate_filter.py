"""Small deterministic checks for the GPS tracker, independent of experiment data."""

import numpy as np
from filterpy.gh import GHFilter

from person_2_alpha_beta.src.alpha_beta import run_filter


def filterpy_states(gps, alpha, beta):
    """Run one scalar g-h tracker per axis with the same observation times."""
    expected = np.zeros((len(gps), 4))
    expected[0, :2] = gps[0, 1:]
    if len(gps) == 1:
        return expected

    for axis in range(2):
        tracker = GHFilter(
            x=expected[0, axis], dx=0.0, dt=gps[1, 0] - gps[0, 0], g=alpha, h=beta
        )
        for index in range(1, len(gps)):
            tracker.dt = gps[index, 0] - gps[index - 1, 0]
            position, velocity = tracker.update(gps[index, axis + 1])
            expected[index, axis] = position
            expected[index, axis + 2] = velocity
    return expected


def check_case(name, rows, alpha, beta, known_states=None):
    gps = np.array(rows, dtype=np.float64)
    gps.setflags(write=False)
    result = run_filter(gps, alpha=alpha, beta=beta)
    np.testing.assert_array_equal(result["timestamps"], gps[:, 0], err_msg=name)
    states = np.column_stack((result["positions"], result["velocities"]))
    if known_states is not None:
        np.testing.assert_allclose(
            states, known_states, rtol=1e-12, atol=1e-12, equal_nan=False, err_msg=name
        )
    np.testing.assert_allclose(
        states, filterpy_states(gps, alpha, beta),
        rtol=1e-12, atol=1e-12, equal_nan=False, err_msg=name,
    )


def main():
    check_case("initial fix", [[7, 2, -4]], 0.5, 0.2, [[2, -4, 0, 0]])
    check_case(
        "stationary", [[0, 3, -1], [1, 3, -1], [2, 3, -1]],
        0.5, 0.2, [[3, -1, 0, 0]] * 3,
    )
    check_case(
        "two-second updates", [[0, 0, 0], [2, 20, 10], [4, 16, 9]],
        0.5, 0.2, [[0, 0, 0, 0], [10, 5, 2, 1], [15, 8, 2.2, 1.2]],
    )
    check_case(
        "unequal intervals", [[0, 0, 0], [2, 4, -2], [2.5, 5, 1]],
        0.5, 0.2, [[0, 0, 0, 0], [2, -1, 0.4, -0.2], [3.6, -0.05, 1.52, 0.64]],
    )
    check_case(
        "single-axis motion", [[1, -2, 5], [1.25, 1, 5], [2, 6, 5], [4, 3, 5]],
        1.2, 0.3,
    )
    for invalid_time in (1.0, 0.5, np.nan):
        with np.testing.assert_raises(ValueError):
            run_filter([[1, 0, 0], [invalid_time, 1, 2]], alpha=0.5, beta=0.2)
    print("Known states, FilterPy comparison and invalid timestamp checks passed.")


if __name__ == "__main__":
    main()
