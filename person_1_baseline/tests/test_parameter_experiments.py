"""Hand-checkable fixtures only. No experimental tracks are needed."""

from io import StringIO
from unittest.mock import patch

import numpy as np
import pytest

from person_1_baseline.experiments.parameter_experiments import (
    position_errors, read_track, sweep,
)


def test_position_errors_use_distance_per_timestamp():
    # The two distances are 5 and 0. Opposite signs cannot cancel.
    rmse, mean = position_errors([[3, -4], [0, 0]], np.zeros((2, 2)))
    assert rmse == pytest.approx(np.sqrt(25 / 2))
    assert mean == pytest.approx(2.5)


def test_identical_tracks_and_common_startup():
    track = [[0, 0, 0], [1, 2, 0], [4, 4, 0]]
    raw, two, one, long = sweep(track, track, [2, 1, 8])
    assert raw["rmse_m"] == one["rmse_m"] == 0
    assert two["rmse_m"] == pytest.approx(np.sqrt(2 / 3))
    assert long["mean_error_m"] == pytest.approx(1)
    assert all(row["samples"] == 3 for row in (raw, two, one, long))


@pytest.mark.parametrize("truth", [[[1, 0, 0]], [[0, 0, 0], [1, 1, 1]]])
def test_misaligned_times(truth):
    with pytest.raises(ValueError, match="timestamps"):
        sweep([[0, 0, 0]], truth)


@pytest.mark.parametrize("windows", [[], [1, 1], [0], [-2]])
def test_invalid_windows(windows):
    with pytest.raises(ValueError):
        sweep([[0, 0, 0]], [[0, 0, 0]], windows)


@pytest.mark.parametrize("bad", [np.empty((0, 2)), [[0, 1, 2]], [[np.nan, 0]]])
def test_invalid_positions(bad):
    with pytest.raises(ValueError):
        position_errors(bad, bad)


def test_csv_columns():
    with patch("builtins.open", return_value=StringIO("timestamp,x,y\n0,1,-2\n")):
        np.testing.assert_array_equal(read_track("fixture.csv"), [[0, 1, -2]])
    with patch("builtins.open", return_value=StringIO("timestamp,y,x\n0,1,-2\n")):
        with pytest.raises(ValueError, match="header"):
            read_track("fixture.csv")


def test_gap_policy_and_roundoff():
    from person_1_baseline.experiments.parameter_experiments import check_tracks

    track = [[0.4, 0, 0], [0.6, 0, 0], [0.8, 0, 0]]
    check_tracks(track, track, max_gap_s=0.2)
    with pytest.raises(ValueError, match="Gap exceeds"):
        sweep(track, track, max_gap_s=0.1)
    for limit in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="finite and positive"):
            check_tracks(track, track, limit)
    with pytest.raises(ValueError, match="empty"):
        check_tracks(np.empty((0, 3)), np.empty((0, 3)))


def test_check_only_never_scores(monkeypatch, capsys):
    from person_1_baseline.experiments import parameter_experiments as module

    monkeypatch.setattr("sys.argv", ["check", "gps", "truth", "--check-only", "--max-gap-s", "1"])
    monkeypatch.setattr(module, "read_track", lambda path: [[0, 1, 2], [1, 3, 4]])
    monkeypatch.setattr(module, "sweep", lambda *a, **kw: pytest.fail("Unexpected sweep"))
    module.main()
    assert capsys.readouterr().out == "Track format and timestamp checks passed.\n"
