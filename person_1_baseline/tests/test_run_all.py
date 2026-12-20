"""Check orchestration without rendering plots, scoring data or timing filters."""
import json
from pathlib import Path

import pytest

from person_1_baseline import run_all


@pytest.fixture
def pilot(monkeypatch, tmp_path):
    monkeypatch.setattr(run_all.prepare_nclt, "HASHES", {Path(__file__): "mock"})
    folders = []

    def write_fixture(folder):
        folders.append(folder)
        folder.mkdir()
        rows = "".join(f"{i},0,0\n" for i in range(21))
        for name in ("gps.csv", "truth.csv"):
            (folder / name).write_text("timestamp,x,y\n" + rows, encoding="ascii")
        (folder / "origin_us.txt").write_text("0", encoding="ascii")

    monkeypatch.setattr(run_all.prepare_nclt, "main", write_fixture)
    return tmp_path / "new_run", folders


def test_check_only_uses_real_parsers_and_disposes_inputs(pilot, monkeypatch):
    folder, created = pilot
    def fail(*args, **kwargs):
        pytest.fail("Experiment started in check-only mode")
    monkeypatch.setattr(run_all.visualize, "series", fail)
    monkeypatch.setattr(run_all.stress, "cases", fail)
    run_all.main(["--check-only", "--output", str(folder)])
    assert len(created) == 1 and not created[0].exists()
    assert not folder.exists()


def test_existing_directory_rejected_before_preparation(pilot):
    folder, created = pilot
    folder.mkdir()
    with pytest.raises(SystemExit):
        run_all.main(["--output", str(folder)])
    assert not created


def test_missing_data_fails_before_output(pilot, monkeypatch):
    folder, created = pilot
    monkeypatch.setattr(run_all.prepare_nclt, "HASHES", {folder / "absent": "mock"})
    with pytest.raises(SystemExit):
        run_all.main(["--output", str(folder)])
    assert not created and not folder.exists()


@pytest.mark.parametrize("complete", [True, False])
def test_completion_marker_requires_all_outputs(pilot, monkeypatch, complete):
    folder, _ = pilot
    order = []

    def stage(args):
        out = Path(args[args.index("--output") + 1])
        order.append((out.name, "--check-only" in args))
        if "--check-only" in args:
            return
        out.mkdir()
        for name in run_all.EXPECTED:
            if Path(name).parent.name == out.name:
                # A single byte stands in for each artifact. No plots or data.
                (folder / name).write_bytes(b"x" if complete or name != "stress/stress.csv" else b"")

    monkeypatch.setattr(run_all.visualize, "main", stage)
    monkeypatch.setattr(run_all.stress, "main", stage)
    verified = []
    monkeypatch.setattr(run_all, 'verify', verified.append)
    marker = folder / "manifest.json"
    if complete:
        run_all.main(["--output", str(folder)])
        assert json.loads(marker.read_text())["files"] == list(run_all.EXPECTED)
    else:
        with pytest.raises(SystemExit):
            run_all.main(["--output", str(folder)])
        assert not marker.exists()
    assert verified == ([folder] if complete else [])
    assert order == [("pilot", True), ("stress", True), ("pilot", False), ("stress", False)]
