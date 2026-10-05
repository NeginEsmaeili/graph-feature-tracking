"""Stage 1 -- storm-object identification (src/stage1.py).

Small made-up grids whose correct answer follows from the identification rules:
a cell is cold when LWTUP < sigma * T^4 with T = 220 K; cold cells sharing an edge
or a corner (8-neighbourhood) form one storm object; cells in the first and last
longitude columns are neighbours across the +/-180 antimeridian.
"""
import hashlib
from datetime import datetime

import numpy as np
import pytest
import xarray as xr
from shapely import wkt

from src.stage1 import build_bbox_wkt, process_frame, seam_safe_lon_mean

THRESHOLD = 5.67037e-8 * 220 ** 4      # sigma * T^4, T = 220 K (about 132.4 W m-2)
COLD, WARM = 100.0, 250.0
WHEN = datetime(2005, 7, 18, 12, 0)
GRID = 0.5

LATS = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
LONS = np.array([10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5])          # no seam
SEAM_LONS = np.array([-180.0, -179.5, -179.0, 178.5, 179.0, 179.5])        # first/last columns meet at +/-180


def frame(cold_cells, lats=LATS, lons=LONS, precip=None, area=None, lwtup=None):
    """Runs process_frame on one made-up time step. cold_cells: (row, col) pairs set to COLD."""
    shape = (lats.size, lons.size)
    if lwtup is None:
        lwtup = np.full(shape, WARM)
        for r, c in cold_cells:
            lwtup[r, c] = COLD
    if precip is None:
        precip = np.zeros(shape)
    if area is None:
        area = np.ones(shape)
    ds = xr.Dataset(
        {"LWTUP": (("time", "lat", "lon"), lwtup[None]), "PRECTOT": (("time", "lat", "lon"), precip[None])},
        coords={"time": [np.datetime64(WHEN)], "lat": lats, "lon": lons},
    )
    return process_frame(ds, WHEN, THRESHOLD, area, GRID)


def test_no_cold_cells_gives_no_storms():
    assert frame([]) == []


def test_time_not_in_file_gives_no_storms():
    ds = xr.Dataset({"LWTUP": (("time", "lat", "lon"), np.full((1, 5, 8), COLD)),
                     "PRECTOT": (("time", "lat", "lon"), np.zeros((1, 5, 8)))},
                    coords={"time": [np.datetime64(WHEN)], "lat": LATS, "lon": LONS})
    assert process_frame(ds, datetime(2005, 7, 18, 13, 0), THRESHOLD, np.ones((5, 8)), GRID) == []


def test_cold_rule_is_strictly_below_the_threshold():
    lwtup = np.full((5, 8), WARM)
    lwtup[1, 1] = THRESHOLD            # exactly at the threshold: not cold
    lwtup[3, 5] = THRESHOLD - 1e-9     # just below: cold
    storms = frame(None, lwtup=lwtup)
    assert len(storms) == 1
    assert storms[0]["cells"] == [3 * 8 + 5]


def test_cells_touching_only_at_a_corner_are_one_storm():
    storms = frame([(1, 1), (2, 2)])          # diagonal neighbours (8-neighbourhood)
    assert len(storms) == 1
    assert storms[0]["number_of_cells"] == 2


def test_cells_with_a_gap_between_them_are_two_storms():
    storms = frame([(1, 1), (1, 3)])          # one warm column in between
    assert len(storms) == 2
    assert sorted(s["number_of_cells"] for s in storms) == [1, 1]


def test_storm_attributes():
    # Three connected cold cells; cell areas depend on the row (row r -> r + 1).
    precip = np.zeros((5, 8)); precip[1, 1], precip[1, 2], precip[2, 2] = 1.0, 2.0, 6.0
    area = np.repeat(np.arange(1, 6, dtype=float)[:, None], 8, axis=1)
    (s,) = frame([(1, 1), (1, 2), (2, 2)], precip=precip, area=area)

    assert s["number_of_cells"] == 3
    assert s["cells"] == [1 * 8 + 1, 1 * 8 + 2, 2 * 8 + 2]                 # flat index = row * ncols + col
    assert s["area"] == pytest.approx(2 + 2 + 3)                           # sum of the cells' areas
    assert s["Average_Precipitation"] == pytest.approx(3.0)
    assert s["Max_Precipitation"] == pytest.approx(6.0)
    assert s["Total_Weighted_Precipitation"] == pytest.approx(3.0 * 7)     # mean precipitation x area
    assert s["centroid_x"] == pytest.approx((10.5 + 11.0 + 11.0) / 3)      # mean of cell longitudes
    assert s["centroid_y"] == pytest.approx((0.5 + 0.5 + 1.0) / 3)         # mean of cell latitudes
    assert s["crosses_antimeridian"] is False
    assert s["time"] == "2005-07-18 12:00"
    assert wkt.loads(s["bbox_geometry"]).bounds == pytest.approx((10.5, 0.5, 11.5, 1.5))   # cells + one grid step


def test_app_id_is_time_plus_hash_of_cells():
    (s,) = frame([(1, 1), (1, 2)])
    expected_hash = hashlib.sha1("9,10".encode()).hexdigest()[:10]
    assert s["app_id"] == f"200507181200_{expected_hash}"


def test_storm_on_both_sides_of_the_antimeridian_is_one_storm():
    (s,) = frame([(1, 0), (1, 5)], lons=SEAM_LONS)       # columns -180.0 and 179.5 are neighbours
    assert s["number_of_cells"] == 2
    assert s["crosses_antimeridian"] is True
    assert s["centroid_x"] == pytest.approx(179.75)      # midpoint across the seam, not ~0
    boxes = wkt.loads(s["bbox_geometry"])
    assert boxes.geom_type == "MultiPolygon"
    assert sorted(g.bounds for g in boxes.geoms) == pytest.approx(
        sorted([(179.5, 0.5, 180.0, 1.0), (-180.0, 0.5, -179.5, 1.0)]))


def test_diagonal_neighbours_across_the_antimeridian_are_one_storm():
    storms = frame([(1, 5), (2, 0)], lons=SEAM_LONS)
    assert len(storms) == 1 and storms[0]["crosses_antimeridian"] is True


def test_storm_touching_only_one_edge_column_does_not_cross():
    (s,) = frame([(1, 0), (1, 1)], lons=SEAM_LONS)
    assert s["crosses_antimeridian"] is False
    assert s["centroid_x"] == pytest.approx((-180.0 - 179.5) / 2)


def test_seam_safe_mean_equals_plain_mean_away_from_the_seam():
    lons = [10.0, 10.5, 11.0, 12.5]
    assert seam_safe_lon_mean(lons) == np.mean(lons)


def test_seam_safe_mean_across_the_seam():
    assert seam_safe_lon_mean([179.0, 179.5, -180.0, -179.5]) == pytest.approx(179.75)


def test_bbox_of_a_storm_away_from_the_seam_is_one_rectangle():
    box = wkt.loads(build_bbox_wkt(np.array([1.0, 2.0]), np.array([10.0, 11.5]), GRID, spans_seam=False))
    assert box.geom_type == "Polygon"
    assert box.bounds == pytest.approx((10.0, 1.0, 12.0, 2.5))
