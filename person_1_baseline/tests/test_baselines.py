"""Small deterministic checks, independent of experiment datasets."""

import numpy as np
import pytest

from person_1_baseline.src import moving_average, raw_gps


def test_raw_copy_and_fractional_rolling_mean():
    gps = np.array([[0, 2, 4], [1, 5, 0], [4, 9, -2], [5, 1, 8]])
    original = gps.copy()
    raw = raw_gps.run_filter(gps)
    assert not np.shares_memory(raw, gps)
    np.testing.assert_array_equal(raw, original)
    result = moving_average.run_filter(gps, window=2)
    np.testing.assert_array_equal(result, [[0, 2, 4], [1, 3.5, 2], [4, 7, -1], [5, 5, 3]])
    np.testing.assert_array_equal(gps, original)


@pytest.mark.parametrize("window", [1, 2, np.int64(3), 5, 9])
def test_against_direct_numpy_means(window):
    gps = np.array([[0, 1, -2], [0.3, 0, 1], [1, 2, 1], [2, 4, -1], [3, 8, 0]])
    actual = moving_average.run_filter(gps, window=window)
    expected = [gps[max(0, end - window):end, 1:].mean(axis=0) for end in range(1, 6)]
    np.testing.assert_array_equal(actual[:, 0], gps[:, 0])
    np.testing.assert_allclose(actual[:, 1:], expected, rtol=1e-12, atol=1e-12)


def test_full_windows_against_numpy_convolution():
    gps = np.arange(24, dtype=float).reshape(8, 3)
    gps[3, 1:] = [-5, 6]
    actual = moving_average.run_filter(gps, window=3)
    for axis in (1, 2):
        reference = np.convolve(gps[:, axis], np.ones(3) / 3, mode="valid")
        np.testing.assert_allclose(actual[2:, axis], reference, atol=1e-12)


@pytest.mark.parametrize("window", [0, -1, 1.5, True, np.bool_(True), "2"])
def test_invalid_window(window):
    with pytest.raises(ValueError, match="positive integer"):
        moving_average.run_filter([[0, 1, 2]], window=window)


@pytest.mark.parametrize("method, params", [
    (raw_gps.run_filter, {}), (moving_average.run_filter, {"window": 3})
])
def test_boundaries_and_invalid_input(method, params):
    for gps in (np.empty((0, 3)), np.array([[0., 1., 2.]])):
        np.testing.assert_array_equal(method(gps, **params), gps)
    for bad in ([], [[1, 2]], [[0, np.nan, 1]], [[np.inf, 1, 2]],
                [[1, 0, 0], [1, 2, 3]], [[2, 0, 0], [1, 2, 3]]):
        with pytest.raises(ValueError):
            method(bad, **params)
