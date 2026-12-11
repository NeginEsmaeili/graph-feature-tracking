"""Stage 1 -- storm-object identification (src/gft/stage1.py, on tatc.preprocess.find_features).

Small made-up grids whose correct answer follows from the identification rules:
a cell is cold when LWTUP < sigma * T^4 with T = 220 K; cold cells sharing an edge
or a corner (8-neighbourhood) form one storm object; on a grid that goes around the
globe, cells in the first and last longitude columns are neighbours across the
+/-180 antimeridian. Every cell is weighted by its area.
"""
import hashlib
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import xarray as xr
from shapely import wkt
from shapely.geometry import MultiPolygon, box

from gft.stage1 import bbox_wkt, process_frame, process_frame_chunk, run_node_generation

THRESHOLD = 5.67037e-8 * 220 ** 4      # sigma * T^4, T = 220 K (about 132.83 W m-2)
COLD, WARM = 100.0, 250.0
WHEN = datetime(2005, 7, 18, 12, 0)

LATS = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
LONS = np.array([10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5])          # regional: no seam
GLOBAL_LONS = np.arange(-180.0, 180.0, 0.5)                                # around the globe: columns 0 and 719 meet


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
    return process_frame(ds, WHEN, THRESHOLD, area)


def test_no_cold_cells_gives_no_storms():
    assert frame([]) == []


def test_time_not_in_file_gives_no_storms():
    ds = xr.Dataset({"LWTUP": (("time", "lat", "lon"), np.full((1, 5, 8), COLD)),
                     "PRECTOT": (("time", "lat", "lon"), np.zeros((1, 5, 8)))},
                    coords={"time": [np.datetime64(WHEN)], "lat": LATS, "lon": LONS})
    assert process_frame(ds, datetime(2005, 7, 18, 13, 0), THRESHOLD, np.ones((5, 8))) == []


def test_aware_times_are_converted_to_utc():
    ds = xr.Dataset({"LWTUP": (("time", "lat", "lon"), np.full((1, 5, 8), COLD)),
                     "PRECTOT": (("time", "lat", "lon"), np.zeros((1, 5, 8)))},
                    coords={"time": [np.datetime64(WHEN)], "lat": LATS, "lon": LONS})
    seven_hours_behind = timezone(timedelta(hours=-7))
    local = (WHEN - timedelta(hours=7)).replace(tzinfo=seven_hours_behind)     # the same instant as WHEN
    (s,) = process_frame(ds, local, THRESHOLD, np.ones((5, 8)))
    assert s["time"] == "2005-07-18 12:00"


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


def test_storms_are_numbered_in_scan_order_of_their_first_cell():
    storms = frame([(3, 1), (1, 5), (1, 6)])
    assert [(s["cluster_id"], s["cells"]) for s in storms] == [(1, [1 * 8 + 5, 1 * 8 + 6]), (2, [3 * 8 + 1])]


def test_storm_attributes():
    # Three connected cold cells; cell areas depend on the row (row r -> r + 1).
    precip = np.zeros((5, 8)); precip[1, 1], precip[1, 2], precip[2, 2] = 1.0, 2.0, 6.0
    area = np.repeat(np.arange(1, 6, dtype=float)[:, None], 8, axis=1)
    (s,) = frame([(1, 1), (1, 2), (2, 2)], precip=precip, area=area)

    assert s["number_of_cells"] == 3
    assert s["cells"] == [1 * 8 + 1, 1 * 8 + 2, 2 * 8 + 2]                 # flat index = row * ncols + col
    assert s["area"] == pytest.approx(2 + 2 + 3)                           # sum of the cells' areas
    assert s["Average_Precipitation"] == pytest.approx((1 * 2 + 2 * 2 + 6 * 3) / 7)   # area-weighted mean
    assert s["Max_Precipitation"] == pytest.approx(6.0)
    assert s["Total_Weighted_Precipitation"] == pytest.approx(1 * 2 + 2 * 2 + 6 * 3)  # sum of precipitation x area
    # area-weighted centroid (of unit vectors: next to the equator, the weighted mean of the coordinates)
    assert s["centroid_x"] == pytest.approx((10.5 * 2 + 11.0 * 2 + 11.0 * 3) / 7, abs=1e-4)
    assert s["centroid_y"] == pytest.approx((0.5 * 2 + 0.5 * 2 + 1.0 * 3) / 7, abs=1e-4)
    assert s["crosses_antimeridian"] is False
    assert s["time"] == "2005-07-18 12:00"
    # the cells' edges are halfway between the cell centers
    assert wkt.loads(s["bbox_geometry"]).bounds == pytest.approx((10.25, 0.25, 11.25, 1.25))


def test_app_id_is_time_plus_hash_of_cells():
    (s,) = frame([(1, 1), (1, 2)])
    expected_hash = hashlib.sha1("9,10".encode()).hexdigest()[:10]
    assert s["app_id"] == f"200507181200_{expected_hash}"


def test_first_and_last_columns_of_a_regional_grid_are_not_neighbours():
    assert len(frame([(1, 0), (1, 7)])) == 2


# ---- Across the +/-180 antimeridian (a grid around the globe) ----

def all_bounds(multipolygon):
    """The bounds of each part, one after the other."""
    return [v for g in multipolygon.geoms for v in g.bounds]


def test_storm_on_both_sides_of_the_antimeridian_is_one_storm():
    (s,) = frame([(1, 0), (1, 719)], lons=GLOBAL_LONS)     # columns -180.0 and 179.5 are neighbours
    assert s["number_of_cells"] == 2
    assert s["crosses_antimeridian"] is True
    assert s["centroid_x"] == pytest.approx(179.75)        # midpoint across the seam, not ~0
    boxes = wkt.loads(s["bbox_geometry"])
    assert boxes.geom_type == "MultiPolygon"
    assert all_bounds(boxes) == pytest.approx([179.25, 0.25, 180.0, 0.75,       # near +180 first
                                               -180.0, 0.25, -179.75, 0.75])


def test_diagonal_neighbours_across_the_antimeridian_are_one_storm():
    storms = frame([(1, 719), (2, 0)], lons=GLOBAL_LONS)
    assert len(storms) == 1 and storms[0]["crosses_antimeridian"] is True


def test_storms_merged_across_the_seam_are_numbered_without_gaps():
    # (0, 0), (0, 719), (1, 719) and (2, 0) join through the seam (the last diagonally): storm 1;
    # (1, 5) is apart: storm 2.
    storms = frame([(0, 0), (0, 719), (1, 719), (2, 0), (1, 5)], lons=GLOBAL_LONS)
    assert [(s["cluster_id"], s["number_of_cells"]) for s in storms] == [(1, 4), (2, 1)]


def test_storm_next_to_the_seam_does_not_cross():
    (s,) = frame([(1, 718), (1, 719)], lons=GLOBAL_LONS)  # cells 178.75 to 179.75
    assert s["crosses_antimeridian"] is False
    assert s["centroid_x"] == pytest.approx(179.25)
    assert wkt.loads(s["bbox_geometry"]).bounds == pytest.approx((178.75, 0.25, 179.75, 0.75))


def test_cell_centered_on_the_seam_crosses_it():
    (s,) = frame([(1, 0)], lons=GLOBAL_LONS)              # the cell centered at -180 spans -180.25 to -179.75
    assert s["crosses_antimeridian"] is True
    boxes = wkt.loads(s["bbox_geometry"])
    assert all_bounds(boxes) == pytest.approx([179.75, 0.25, 180.0, 0.75, -180.0, 0.25, -179.75, 0.75])


def test_bbox_of_a_storm_touching_itself_at_a_corner_is_one_rectangle():
    geometry = MultiPolygon([box(10, 0, 11, 1), box(11, 1, 12, 2)])
    text, crosses = bbox_wkt(geometry)
    assert not crosses and wkt.loads(text).geom_type == "Polygon"
    assert wkt.loads(text).bounds == (10, 0, 12, 2)


# ---- Several time steps from a data file (process_frame_chunk, run_node_generation) ----

def write_data_file(path, cold_by_hour):
    """A small file shaped like the G5NR input: LWTUP and PRECTOT on LATS x LONS, one time step
    for each entry of cold_by_hour (hours after WHEN -> its cold (row, col) cells)."""
    times = [np.datetime64(WHEN + timedelta(hours=h)) for h in cold_by_hour]
    lwtup = np.full((len(times), LATS.size, LONS.size), WARM)
    for k, cells in enumerate(cold_by_hour.values()):
        for r, c in cells:
            lwtup[k, r, c] = COLD
    xr.Dataset({"LWTUP": (("time", "lat", "lon"), lwtup), "PRECTOT": (("time", "lat", "lon"), np.zeros_like(lwtup))},
               coords={"time": times, "lat": LATS, "lon": LONS}).to_netcdf(path)


def test_a_chunk_of_time_steps_gives_the_storms_of_each_frame(tmp_path):
    path = tmp_path / "met.nc"
    write_data_file(path, {0: [(1, 1)], 1: [(1, 1), (3, 5)]})
    times, area = [WHEN, WHEN + timedelta(hours=1)], np.ones((LATS.size, LONS.size))
    chunk = process_frame_chunk(times, str(path), THRESHOLD, area)
    with xr.open_dataset(path) as ds:
        one_by_one = [s for t in times for s in process_frame(ds, t, THRESHOLD, area)]
    assert len(chunk) == 3 and chunk == one_by_one


def test_two_workers_find_the_same_storms_as_one(tmp_path):
    path = tmp_path / "met.nc"
    write_data_file(path, {0: [(1, 1)], 1: [(1, 1), (3, 5)], 2: [(0, 7)], 3: []})
    start, end = (t.replace(tzinfo=timezone.utc) for t in (WHEN, WHEN + timedelta(hours=3)))
    settings = dict(met_path=str(path), lwtup_threshold=THRESHOLD, const_area=np.ones((LATS.size, LONS.size)))
    one = run_node_generation(start, end, 1, **settings)
    two = run_node_generation(start, end, 2, **settings)
    key = lambda s: (str(s["time"]), s["cluster_id"])
    assert len(one) == 4 and sorted(one, key=key) == sorted(two, key=key)
