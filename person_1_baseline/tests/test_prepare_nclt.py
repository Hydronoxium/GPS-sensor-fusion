import numpy as np
import pytest

from person_1_baseline.experiments.prepare_nclt import antenna_xy, prepare, north_east


def test_origin_and_orientation():
    lat, lon = np.deg2rad([42.293227, -83.709657])
    points = north_east(np.array([lat, lat + 1e-6]), np.array([lon, lon + 1e-6]))
    np.testing.assert_allclose(points[0], 0)
    assert 6 < points[1, 0] < 7 and 4 < points[1, 1] < 5
    poses = np.zeros((2, 7))
    poses[1, 6] = np.pi / 2
    np.testing.assert_allclose(antenna_xy(poses), [[0, -0.25], [0.25, 0]], atol=1e-12)


def test_alignment_and_outages():
    poses = np.zeros((51, 7))
    poses[:, 0] = np.arange(51) * 50_000
    poses[:, 1] = np.arange(51)
    poses[0, 1] = np.nan
    fixes = np.zeros((8, 8))
    fixes[:, 0] = [1, 75000, 80000, 175000, 275000, 2000000, 2100000, 2600000]
    fixes[:, 1] = 2
    fixes[2, 1] = 3
    fixes[:, 5] = np.nan
    gps, truth, origin = prepare(fixes, poses)
    assert origin == 75000
    np.testing.assert_allclose(gps[:, 0], [0, 0.1, 0.2])
    np.testing.assert_allclose(truth[:, 1], [1.5, 3.5, 5.5])
    poses[3, 1] = np.nan
    assert prepare(fixes, poses)[2] == 2000000
    fixes[:, 1] = 3
    with pytest.raises(ValueError, match="overlap"):
        prepare(fixes, poses)
