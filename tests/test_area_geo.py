"""Grid-cell areas (src/gft/area.py) and great-circle distance / velocity (src/gft/geo_utils.py).

Known answers from spherical geometry: the area of a latitude band between phi1 and
phi2 is 2 pi R^2 (sin phi2 - sin phi1); one degree of latitude is R pi / 180 long.
"""
import math
from datetime import datetime, timedelta

import numpy as np
import pytest
import xarray as xr

from gft.area import analytic_cell_area_by_row, build_cell_area_weights
from gft.geo_utils import compute_velocity_kph, haversine_km

R_AREA = 6371008.8      # Earth radius used by analytic_cell_area_by_row (m)
R_DIST = 6371.0         # Earth radius used by haversine_km (km)


def test_cell_areas_add_up_to_the_latitude_band():
    # The analysis grid: 0.5 degree cells, centres -66.5 ... 66.5 (267 rows) x 720 columns,
    # so the cells cover the band between -66.75 and 66.75 degrees.
    lats = np.arange(-66.5, 66.5 + 0.25, 0.5)
    assert lats.size == 267
    total = analytic_cell_area_by_row(lats, 0.5).sum() * 720
    band = 2 * math.pi * R_AREA ** 2 * (math.sin(math.radians(66.75)) - math.sin(math.radians(-66.75)))
    assert total == pytest.approx(band, rel=1e-12)


def test_global_grid_is_within_0_001_percent_of_the_sphere():
    # 361 centres from -90 to 90: the cells cover -90.25 ... 90.25, so the sum is
    # 4 pi R^2 cos(0.25 deg) -- within 0.001 % of the sphere's surface.
    lats = np.arange(-90.0, 90.0 + 0.25, 0.5)
    total = analytic_cell_area_by_row(lats, 0.5).sum() * 720
    assert total == pytest.approx(4 * math.pi * R_AREA ** 2 * math.cos(math.radians(0.25)), rel=1e-12)
    assert total == pytest.approx(4 * math.pi * R_AREA ** 2, rel=1e-5)


def test_cell_area_is_symmetric_and_largest_at_the_equator():
    a = analytic_cell_area_by_row(np.array([-60.0, -30.0, 0.0, 30.0, 60.0]), 0.5)
    assert a[0] == pytest.approx(a[4]) and a[1] == pytest.approx(a[3])
    assert a[2] > a[1] > a[0]
    assert a[2] / 1e6 == pytest.approx(3091, rel=1e-3)     # about 55.6 km x 55.6 km at the equator


def test_one_degree_of_latitude():
    assert haversine_km(0.0, 0.0, 1.0, 0.0) == pytest.approx(R_DIST * math.pi / 180)


def test_quarter_of_a_great_circle():
    assert haversine_km(0.0, 0.0, 0.0, 90.0) == pytest.approx(R_DIST * math.pi / 2)


def test_distance_across_the_antimeridian_is_short():
    assert haversine_km(0.0, 179.5, 0.0, -179.5) == pytest.approx(R_DIST * math.pi / 180)


def test_velocity_is_distance_over_time():
    t0 = datetime(2005, 7, 18, 12, 0)
    one_degree = R_DIST * math.pi / 180
    assert compute_velocity_kph(t0, t0 + timedelta(hours=1), 0.0, 0.0, 1.0, 0.0) == pytest.approx(one_degree)
    assert compute_velocity_kph(t0, t0 + timedelta(hours=2), 0.0, 0.0, 1.0, 0.0) == pytest.approx(one_degree / 2)
    assert compute_velocity_kph(t0 + timedelta(hours=1), t0, 0.0, 0.0, 1.0, 0.0) == pytest.approx(one_degree)
    assert compute_velocity_kph(t0, t0, 0.0, 0.0, 1.0, 0.0) == 0.0


def test_cell_area_weights_follow_the_grid_file(tmp_path):
    lat, lon = np.array([-0.5, 0.0, 0.5]), np.arange(4) * 0.5
    xr.Dataset(coords={"lat": lat, "lon": lon}).to_netcdf(tmp_path / "const.nc")
    w, nlat, nlon = build_cell_area_weights(str(tmp_path / "const.nc"), 0.5)
    assert (nlat, nlon) == (3, 4) and w.shape == (12,)
    # flat row-major order (row * nlon + col), as Stage 1 stores cells: each latitude row repeated
    assert np.allclose(w.reshape(3, 4), analytic_cell_area_by_row(lat, 0.5)[:, None])
