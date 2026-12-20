"""Small, deterministic fixtures only. No experimental tracks or real clock."""
import json

import numpy as np
import pytest

from person_1_baseline.experiments import stress, visualize
from person_1_baseline.verify_run import verify


@pytest.fixture
def example(tmp_path):
    for part in ("inputs", "pilot", "stress"):
        (tmp_path / part).mkdir()
    pilot = tmp_path / "pilot"
    config = dict(window=2, windows=[1, 2], max_gap_s=1, sizes=[1, 2, 3, 4, 5], repeats=2)
    (pilot / "config.json").write_text(json.dumps(config))
    gps = np.array([[0., 0, 0], [1, 6, 8]])
    truth = np.array([[0., 0, 0], [1, 3, 4]])
    for name, track in (("gps", gps), ("truth", truth)):
        np.savetxt(tmp_path / f"inputs/{name}.csv", track, header="timestamp,x,y",
                   delimiter=",", comments="")
    np.savetxt(pilot / "tracks.csv", visualize.series(gps, truth, 2), delimiter=",",
               header="timestamp,raw_n,raw_e,ref_n,ref_e,avg_n,avg_e,raw_error_m,avg_error_m",
               comments="")
    visualize.save_rows(pilot / "sensitivity.csv", visualize.sweep(gps, truth, [1, 2]))
    times = visualize.benchmark(config["sizes"], 2, 2, clock=iter(range(40)).__next__)
    visualize.save_rows(pilot / "runtime.csv", times)
    settings = dict(seeds=[4, 5], routes=["turn"], noise=[0, 1], windows=[1, 2],
                    duration_s=1, hz=1, noise_start_index=1)
    (tmp_path / "stress/config.json").write_text(json.dumps(settings))
    turn = np.array([[20., 0, 0], [21, 0, 12]])
    records = []
    for sigma, seed in [(0, 4), (1, 4), (1, 5)]:
        positions = turn.copy()
        positions[:, 1] += sigma
        records.extend(stress.evaluate("turn", turn, positions, sigma, seed, [1, 2]))
    visualize.save_rows(tmp_path / "stress/stress.csv", records)
    return tmp_path


def test_read_only_roundtrip(example):
    before = {p: p.read_bytes() for p in example.rglob("*") if p.is_file()}
    verify(example)
    assert {p: p.read_bytes() for p in example.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("file, field, value, message", [
    ("pilot/tracks.csv", "timestamp", "0.1", "timestamp mismatch"),
    ("pilot/tracks.csv", "ref_n", "1", "reference mismatch"),
    ("pilot/tracks.csv", "avg_error_m", "1", "distance mismatch"),
    ("pilot/sensitivity.csv", "samples", "3", "sample count"),
    ("pilot/sensitivity.csv", "rmse_m", "nan", "error summary"),
    ("pilot/runtime.csv", "median_log_slope", "9", "log slope"),
    ("pilot/runtime.csv", "repeats", "7", "repetition count"),
    ("stress/stress.csv", "noise_samples", "2", "noise sample count mismatch"),
    ("stress/stress.csv", "noise_var_n_m2", "-1", "invalid noise variance"),
    ("stress/stress.csv", "noise_var_e_m2", "1", "clean control has noise"),
    ("stress/stress.csv", "checkpoint_status", "not_applicable", "invalid checkpoint"),
    ("stress/stress.csv", "interval_rmse_m", "2", "window 1 mismatch"),
])
def test_inconsistent_field(example, file, field, value, message):
    path = example / file
    lines = path.read_text().splitlines()
    cells = lines[1].split(",")
    cells[lines[0].split(",").index(field)] = value
    lines[1] = ",".join(cells)
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match=message):
        verify(example)


@pytest.mark.parametrize("file", ["pilot/sensitivity.csv", "pilot/runtime.csv", "stress/stress.csv"])
@pytest.mark.parametrize("change", ["missing", "duplicate"])
def test_case_coverage(example, file, change):
    path = example / file
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1] if change == "missing" else lines + lines[1:2]))
    with pytest.raises(ValueError, match=change):
        verify(example)
