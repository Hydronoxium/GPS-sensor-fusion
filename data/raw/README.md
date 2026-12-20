# Real data candidates

Development notes for Person 4 and the filter authors, checked 2026-12-19. The proposed first session needs a coverage and calibration check before the team selects an evaluation interval.

## First choice for a pilot

The [University of Michigan NCLT dataset](https://robots.engin.umich.edu/nclt/index.html) records a wheeled robot on campus. It has a consumer GPS, a three-axis IMU with attitude readings and a separate reference trajectory. The authors describe the clocks, sensor placement, coordinates and file formats in [sections 2–7 of the dataset paper](https://robots.engin.umich.edu/nclt/nclt.pdf).

For **2012-01-08**, download only the [sensor archive](https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu/sensor_data/2012-01-08_sen.tar.gz) and [reference poses](https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu/ground_truth/groundtruth_2012-01-08.csv) into `data/raw/nclt/`. The catalog lists 114 MB and 111 MB respectively. No login, images or lidar downloads are needed. Retain the original filenames and record checksums when saving the full files. Keep processed outputs under `data/processed/nclt/2012-01-08/`.

Both links responded without credentials. A streamed inspection confirmed sample records in the three sensor files below. The first reference row had missing pose values. This check establishes file availability and layout only. Usable synchronized coverage, actual sampling intervals and calibration still need verification.

## Mapping to the [shared interface](../../integration/README.md)

The sensor paths below are relative to the archive's `2012-01-08/` directory. These are headerless files. Column numbers start at one.

- **GPS** — `gps.csv` contains time, fix mode, satellite count, latitude, longitude, altitude, track and speed. Use modes 2 and 3 with finite horizontal coordinates. A missing altitude alone does not invalidate a 2D fix. Use the Garmin stream (nominally 5 Hz) for all four methods. Keep `gps_rtk.csv` out of the inputs.
- **Acceleration** — `ms25.csv` contains time, magnetic field, acceleration in columns 5–7 (m/s²) and angular rates. These are sensor-frame readings with internal processing. Pair them by timestamp with `ms25_euler.csv` (time, roll, pitch, heading in radians). The IMU supports 100 Hz output. Measure the cadence of each file independently.
- **Reference** — `groundtruth_2012-01-08.csv` contains time and robot pose. The published trajectory uses lidar alignment, RTK and odometry, with odometry interpolation to roughly 100 Hz. Treat it as an estimated reference. Odometry uses some IMU information, so the reference is not fully independent of the inertial sensors. Preserve gaps and reject nonfinite poses for scoring.

### Checks before a four-way run

1. Read each UTIME as integer Unix microseconds. Check time order, duplicates, gaps and overlap before converting to common relative seconds. Different files need timestamp alignment even though they share the recording computer.
2. Use the paper's GPS linearization and fixed origin (42.293227° N, 83.709657° W). The GPS file stores angles in radians. NCLT uses north, east, down. Export east then north for every horizontal vector, including reference and velocity. Never zero GPS and reference independently.
3. Choose the Garmin antenna as the tracked point. For scoring only, transform the robot reference pose to the antenna location using the body offset in Table 4 and reference attitude. Keep reference attitude out of preprocessing for the filters.
4. Verify IMU axis signs, heading convention, time offset, bias and gravity compensation on a separate calibration interval. Use sensor-derived attitude to rotate into the local frame. Confirm that a stationary sensor gives near-zero horizontal acceleration and that motion directions agree. Account for the IMU-to-antenna offset during turns or document the approximation. Do not substitute reference-derived acceleration.
5. Check that the chosen segment has usable GPS fixes, inertial coverage and finite reference positions. Record the interval, exclusions and calibration choices. If inertial calibration cannot be justified, label the run GPS-only and postpone the four-way claim.

### Attribution

Cite Nicholas Carlevaris-Bianco, Arash K. Ushani and Ryan M. Eustice, [University of Michigan North Campus Long-Term Vision and Lidar Dataset](https://robots.engin.umich.edu/nclt/nclt.pdf), IJRR, 2016. The [publisher's license section](https://robots.engin.umich.edu/nclt/index.html) specifies the Open Database License for the database and the Database Contents License for individual contents. Credit the authors and check the open redistribution and share-alike terms before publishing adapted data. Keep downloaded files out of Git.

## Alternatives considered

- [Google Smartphone Decimeter Challenge 2023–24](https://www.kaggle.com/competitions/smartphone-decimeter-2023/data) is a phone-based fallback. Training drives include IMU data and NovAtel reference positions. The release omits chipset fixes. Its weighted least-squares GNSS positions would require one solution per epoch, coordinate conversion and explicit labeling of the baseline. Kaggle lists CC BY-NC-SA 3.0 IGO and requires sign-in and acceptance of the [competition rules](https://www.kaggle.com/competitions/smartphone-decimeter-2023/rules). Verify those citation terms before use.
- [Microsoft GeoLife](https://www.microsoft.com/en-us/download/details.aspx?id=52367) offers timestamped GPS tracks at varying rates. Its published format lacks matched accelerometer and independent reference streams for this comparison. The [v1.2 guide](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/User20Guide-1.2.pdf) specifies noncommercial use. Check the terms bundled with the downloaded version.
- [Oxford RobotCar](https://mrg.robots.ox.ac.uk/) lists CC BY-NC-SA 4.0 and a withdrawal notice dated 2026-10-22. The [RTK paper](https://arxiv.org/abs/2002.10152) describes using GPS and IMU recordings to construct a reference. That does not establish availability of a matching acceleration stream in the public release. Avoid depending on it while access is withdrawn.
