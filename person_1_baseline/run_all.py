"""Reproduce the Person 1 pilot, timings and controlled stress tests locally."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .experiments import prepare_nclt, stress, visualize
from .verify_run import verify

RESULTS = Path("person_1_baseline/results")
EXPECTED = (
    "inputs/gps.csv", "inputs/truth.csv", "inputs/origin_us.txt",
    "pilot/config.json", "pilot/tracks.csv", "pilot/sensitivity.csv", "pilot/runtime.csv",
    "pilot/trajectory.png", "pilot/error.png", "pilot/sensitivity.png", "pilot/runtime.png",
    "stress/config.json", "stress/stress.csv",
)


def run(folder, *, check_only):
    """Use one private set of prepared inputs for both validation and scoring."""
    inputs = folder / "inputs"
    prepare_nclt.main(inputs)
    pilot_args = ["--gps", str(inputs / "gps.csv"), "--truth", str(inputs / "truth.csv"),
                  "--output", str(folder / "pilot")]
    stress_args = ["--output", str(folder / "stress")]
    visualize.main([*pilot_args, "--check-only"])
    stress.main([*stress_args, "--check-only"])
    if check_only:
        return

    visualize.main(pilot_args)
    stress.main(stress_args)
    # A missing manifest distinguishes an interrupted run from a finished one.
    for name in EXPECTED:
        file = folder / name
        if not file.is_file() or file.stat().st_size == 0:
            raise ValueError(f"Missing or empty output: {name}")
    verify(folder)
    manifest = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "session": prepare_nclt.SESSION,
        "raw_sha256": {p.name: digest for p, digest in prepare_nclt.HASHES.items()},
        "files": EXPECTED,
    }
    with (folder / "manifest.json").open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New run folder (default: timestamp under results)")
    parser.add_argument("--check-only", action="store_true",
                        help="Verify raw data and both configurations using temporary inputs")
    args = parser.parse_args(argv)
    folder = args.output or RESULTS / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    if folder.exists():
        parser.error("Choose a new output directory to preserve earlier runs")
    for path in prepare_nclt.HASHES:
        if not path.is_file():
            parser.error(f"Missing {path}. See person_1_baseline/docs/real_data.md")
    try:
        if args.check_only:
            with TemporaryDirectory(prefix="gps_baseline_") as tmp:
                run(Path(tmp), check_only=True)
            print("Pilot input preparation and configuration checks passed.")
            return
        folder.mkdir(parents=True, exist_ok=False)
        print(f"Starting Person 1 run in {folder}")
        run(folder, check_only=False)
        print(f"Run complete. See {folder / 'manifest.json'}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
