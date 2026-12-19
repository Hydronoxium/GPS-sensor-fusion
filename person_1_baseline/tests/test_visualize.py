"""Validate plotting inputs and calls without rendering or measuring performance."""
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from person_1_baseline.experiments import visualize as vis


def test_series_and_plot_wiring():
    raw = np.array([[0, 0, 0], [1, 6, 8]], dtype=float)
    truth = np.array([[0, 0, 0], [1, 3, 4]], dtype=float)
    tracks = vis.series(raw, truth, 2)
    np.testing.assert_array_equal(tracks[-1], [1, 6, 8, 3, 4, 3, 4, 5, 0])
    scores = vis.sweep(raw, truth, [1, 2])
    times = vis.benchmark([1, 2, 3, 4, 5], 2, 2, clock=iter(range(40)).__next__)
    plt = MagicMock()
    panels = [(MagicMock(), MagicMock()) for _ in range(4)]
    plt.subplots.side_effect = panels
    vis.draw(plt, Path("mock"), tracks, scores, times, 2)
    for (fig, _), name in zip(panels, ["trajectory", "error", "sensitivity", "runtime"]):
        fig.savefig.assert_called_once_with(Path("mock") / f"{name}.png", dpi=200)
    np.testing.assert_array_equal(panels[0][1].scatter.call_args.args[0], raw[:, 2])
    assert panels[3][1].loglog.call_count == 4
    assert plt.close.call_count == 4


@pytest.mark.parametrize("extra, message", [
    (["--window", "1"], "display window"),
    (["--window", "7"], "display window"),
    (["--windows", "5", "5"], "distinct positive windows"),
    (["--sizes", "1", "2"], "five distinct positive sizes"),
    (["--repeats", "1"], "two timing repetitions"),
    (["--max-gap-s", "0"], "Maximum gap"),
    (["--gps", "same", "--truth", "same"], "separate GPS and reference"),
    (["--output", "."], "new output directory"),
    (["--windows", "5", "22"], "largest window"),
])
def test_invalid_settings(monkeypatch, tmp_path, capsys, extra, message):
    # Start from a valid track so only the requested constraint fails.
    track = np.column_stack((np.arange(21), np.zeros((21, 2))))
    monkeypatch.setattr(vis, "read_track", lambda _: track)
    with pytest.raises(SystemExit) as error:
        vis.main(["--output", str(tmp_path / "unused"), "--check-only", *extra])
    assert error.value.code == 2
    assert message in capsys.readouterr().err
