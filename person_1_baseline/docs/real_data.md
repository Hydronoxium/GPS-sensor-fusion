# Real-data handoff for the GPS baselines

Provisional Person 1 input pair for Person 4 to review. Files inspected on 2026-12-20.
The [Michigan NCLT download page](https://robots.engin.umich.edu/nclt/)
lists session 2012-01-08 with a sensor archive and separate ground truth pose CSV.
Only these two downloads are needed for an initial screening. Keep originals in
data/raw/nclt/2012-01-08/ and record source links, retrieval date and checksums.
The page lists the Open Database License and Database Contents License.
Credit the authors and review share-alike conditions before publishing derived data.

Cite Carlevaris-Bianco, Ushani and Eustice,
[The University of Michigan North Campus Long-Term Vision and Lidar Dataset](https://robots.engin.umich.edu/nclt/nclt.pdf).
Consult Tables 3, 4, 7 and 8 and sections 6 and 7.

- Use the 5 Hz Garmin gps.csv for all GPS inputs. UTIME is in microseconds.
  Columns 4 and 5 are latitude and longitude in radians. Consider horizontal fixes
  (mode 2 or 3) and check for outages. Never substitute RTK for ordinary GPS.
- Use the published local projection and origin, x north and y east in metres.
  Check the GPS antenna and body reference points before comparing positions.
- The reference is a SLAM estimate using lidar, RTK and odometry. The dense
  poses use interpolation. Do not treat these as exact independent measurements.
  Inspect reference coverage and uncertainty. Align to GPS times only inside
  valid reference intervals, with no extrapolation. Subtract a shared integer
  time origin before converting to seconds.
- The 100 Hz Microstrain ms25.csv has three acceleration channels. Person 3
  and Person 4 should check calibration, bias, attitude, gravity and clock
  alignment before projecting to horizontal axes. Keep reference poses out
  of the filter inputs.
- Agree on an outage threshold and split all streams consistently. Keep each
  uninterrupted segment separate so the rolling window resets after outages.

## Reproduce the pilot inputs

Download [sensors](https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu/sensor_data/2012-01-08_sen.tar.gz)
and [poses](https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu/ground_truth/groundtruth_2012-01-08.csv)
into the raw session folder above with their original filenames. From the root
use Python 3.12 in the project environment. The script checks SHA-256 against
our local download fingerprints in prepare_nclt.py and reads gps.csv directly
from the archive. Rerunning replaces only the generated pilot files.

```powershell
python -m person_1_baseline.experiments.prepare_nclt
$d = "data/processed/nclt/2012-01-08/mode2"
python -m person_1_baseline.experiments.parameter_experiments "$d/gps.csv" "$d/truth.csv" --check-only --max-gap-s 1
```

The archive includes ms25.csv and ms25_euler.csv. Use actual UTIME values
for synchronization because nominal rates do not guarantee uniform sampling.
The GPS stream contains consecutive mode 2 and 3 records at identical
coordinates. This pilot uses only mode 2 to avoid counting paired messages
twice. It may omit useful mode 3 fixes. Check this policy before team use.

The pilot rejects invalid reference brackets, including the missing first pose.
It splits at GPS gaps over 1 s, invalid selected records or reference gaps
over 0.1 s. These thresholds are provisional. It keeps the longest eligible
run by sample count (earliest tie), without consulting filter errors.
This subset excludes outages and cannot establish performance over a whole run.

Reference positions use the Table 4 antenna offset rotated from the body into
north-east-down coordinates with the reference roll, pitch and heading. Linear
interpolation of antenna positions gives reference points at GPS times. Review
frame conventions and timing with Person 4 before final scoring. Reference
attitude never enters GPS filtering. The generated origin_us.txt stores the
first selected GPS UTIME for later synchronization with inertial readings.

## Check processed inputs

Use two CSVs with the header timestamp,x,y. From the repository root run

```powershell
python -m person_1_baseline.experiments.parameter_experiments data/processed/gps.csv data/processed/truth.csv --check-only --max-gap-s 1
```

One second is an example threshold. Use the agreed threshold for both checks
and scoring. Without the flag irregular gaps are allowed. This check verifies
numeric format, increasing timestamps, alignment and any supplied gap limit.
It cannot verify units, frame, provenance or reference accuracy.

[GeoLife](https://www.microsoft.com/en-us/research/publication/geolife-gps-trajectory-dataset-user-guide/)
documents timestamped geographic tracks but no paired inertial and reference
streams in its guide summary. The [Oxford RobotCar paper](https://robotcar-dataset.robots.ox.ac.uk/images/robotcar_ijrr.pdf)
cautions against using the original fused INS directly as ground truth.
A separate reference and suitable acceleration stream would need verification.
