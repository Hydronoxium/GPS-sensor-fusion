"""Check timing logic without collecting performance measurements."""

import numpy as np
import pytest

from person_1_baseline.experiments.runtime_benchmark import benchmark, log_slope


@pytest.mark.parametrize("power", [0, 1, 2])
def test_known_power_law(power):
    n = np.array([1, 3, 7, 11, 20])
    assert log_slope(n, 7 * n**power) == pytest.approx(power, abs=1e-12)


@pytest.mark.parametrize("sizes,times", [
    ([1, 1], [1, 2]), ([1, 2], [1, 0]), ([1, 2], [1, np.inf]), ([1, 2], [1])
])
def test_invalid_fit(sizes, times):
    with pytest.raises(ValueError):
        log_slope(sizes, times)


def test_clock_pairing_and_method_order():
    sizes = [1, 2, 3, 4, 5]

    def ticks():
        now = 0
        for n in sizes:
            # Order is raw, moving, moving, raw, raw, moving.
            for duration in [n, n*n, n*n, n, 4*n, n*n]:
                yield now
                now += duration
                yield now

    rows = benchmark(sizes, window=2, repeats=3, clock=ticks().__next__)
    assert len(rows) == 10
    for raw, moving in zip(rows[::2], rows[1::2]):
        n = raw["n"]
        assert raw["median_ns"] == n
        assert raw["mean_ns"] == 2*n
        assert moving["median_ns"] == n*n
        assert raw["median_log_slope"] == pytest.approx(1)
        assert moving["median_log_slope"] == pytest.approx(2)


@pytest.mark.parametrize("options", [
    {"sizes": [1, 2, 3, 4]}, {"sizes": [1, 1, 2, 3, 4, 5]},
    {"window": 0}, {"repeats": 1},
])
def test_invalid_config(options):
    with pytest.raises(ValueError):
        benchmark(**options, clock=lambda: pytest.fail("Unexpected clock call"))
