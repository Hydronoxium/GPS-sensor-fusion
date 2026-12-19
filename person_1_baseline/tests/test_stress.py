"""Deterministic geometry and scoring checks. No experimental sweep."""
import numpy as np
import pytest

from person_1_baseline.experiments import stress


def test_turn_and_circle_geometry():
    straight = stress.route("straight")
    turn = stress.route("turn")
    j = stress.EVENT * stress.HZ
    np.testing.assert_array_equal(straight[:j+1], turn[:j+1])
    np.testing.assert_allclose(turn[j+1, 1:], [100, 1])
    t, x, y = stress.route("circle").T
    np.testing.assert_array_equal(t, straight[:, 0])
    np.testing.assert_allclose(np.hypot(x, y - stress.RADIUS), stress.RADIUS)


def test_acceleration_and_stop():
    fast, stop = stress.route("accelerate"), stress.route("brake")
    end = (stress.EVENT + stress.RAMP) * stress.HZ
    np.testing.assert_allclose(stop[end:, 1], 112.5)
    np.testing.assert_allclose(np.diff(fast[end:, 1]), 2)
    np.testing.assert_allclose((fast + stop) / 2, stress.route("straight"))


def test_paired_noise_preserves_truth_and_time():
    truth = np.array([[0., 2, 3], [1, 4, 5]])
    original = truth.copy()
    noise = np.array([[1., -1], [2, 0]])
    a = stress.noisy_track(truth, noise, 1)
    b = stress.noisy_track(truth, noise, 3)
    np.testing.assert_array_equal(a[:, 0], truth[:, 0])
    np.testing.assert_array_equal(b - truth, 3 * (a - truth))
    np.testing.assert_array_equal(truth, original)


def test_checkpoint_interpolation_and_missing_crossing():
    track = np.array([[20., 0, 0], [21, 0, 8], [22, 0, 16]])
    assert stress.crossing(track) == pytest.approx(21.25)
    assert stress.crossing(track[:2]) is None
    raw, identity, avg = stress.evaluate("turn", track, track, 0, 42, [1, 2])
    assert raw["checkpoint_delay_s"] == identity["checkpoint_delay_s"] == 0
    assert avg["checkpoint_delay_s"] == pytest.approx(0.5)
    assert avg["interval_rmse_m"] == pytest.approx(np.sqrt(32 / 3))
    noisy = next(stress.evaluate("turn", track, track, 1, 42, [2]))
    assert noisy["checkpoint_status"] == "not_applicable"


@pytest.mark.parametrize("params", [
    ["--windows", "0"], ["--noise", "0", "nan"], ["--noise", "1"],
    ["--seeds", "-1"], ["--windows", "1", "1"], ["--output", "."],
])
def test_reject_invalid_config(monkeypatch, params):
    monkeypatch.setattr("sys.argv", ["stress", "--output", "unused", "--check-only", *params])
    with pytest.raises(SystemExit) as exc:
        stress.main()
    assert exc.value.code == 2


def test_noise_is_separate_from_turn_lag_and_uses_shared_interval():
    track = np.array([[20., 0, 0], [21, 0, 3], [22, 0, 9]])
    clean = list(stress.evaluate("turn", track, track, 0, 42, [2, 1]))
    assert clean[1]["rmse_m"] > 0
    assert clean[1]["noise_var_e_m2"] == 0
    noisy = track.copy()
    noisy[:, 1:] += [[2, 0], [-2, 2], [2, -2]]
    raw, avg, identity = stress.evaluate("turn", track, noisy, 1, 42, [2, 1])
    assert all(row["noise_samples"] == 2 for row in (raw, avg, identity))
    assert raw["noise_var_n_m2"] == identity["noise_var_n_m2"] == 4
    assert raw["noise_var_e_m2"] == 4
    assert avg["noise_var_n_m2"] == 0
    assert avg["noise_var_e_m2"] == 0.5


def test_oversized_window_keeps_scores_but_omits_noise_for_every_method():
    track = np.array([[20., 0, 0], [21, 1, 0]])
    for row in stress.evaluate("straight", track, track, 0, 42, [1, 3]):
        assert row["samples"] == 2
        assert row["noise_samples"] == 0
        assert row["noise_var_n_m2"] is None and row["noise_var_e_m2"] is None
