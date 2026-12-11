"""Sampling OSSE -- counting and summaries (src/gft/osse.py).

Known answers from the OSSE rules: a storm object is observed when the satellite's
footprint covers part of its polygon during its own graph-node interval (a real TAT-C
run on a short orbit); a lineage is observed when at least one of its storm objects
is; fractions are observed / total; per LTAN, the mean and standard error are taken
over the true-anomaly samples.
Skipped when TAT-C is not installed (pip install -e ".[osse]").
"""
from datetime import datetime, time, timezone

import pandas as pd
import pytest

pytest.importorskip("tatc")
import numpy as np                                        # noqa: E402
from shapely.geometry import box                          # noqa: E402
from tatc import utils                                    # noqa: E402
from tatc.analysis import compute_ground_track            # noqa: E402

from gft.osse import (                                    # noqa: E402
    FIG3_PNG, FIG4_PDF, FIG4_PNG, plot_node_observability_by_ltan, plot_temporal_lineage_age_density_shifted_linear,
    TRUTH_NODES_CSV, add_lineage_lifetime_to_observed_lineages, build_sample_times,
    compute_stats_by_ltan, compute_truth_lineage_table, create_single_sso_satellite, hour_of_day_decimal,
    lineage_observation_table, load_truth_storms,
    filter_long_lived_lineages, format_ltan_minutes, get_node_interval, lineage_age_points,
    ltan_minutes_to_time_obj, make_truth_geodataframe, observe_storms, shifted_hour, storm_polygons,
    summarize_design, truth_subset_summary,
)

T = pd.Timestamp("2005-07-18 12:00", tz="UTC")


def storms(rows):
    """rows: (app_id, Root_ID, time 'HH:MM' on 2005-07-18, lon, lat, relative_age)."""
    df = pd.DataFrame(rows, columns=["app_id", "Root_ID", "hhmm", "lon", "lat", "relative_age"])
    df["time"] = "2005-07-18 " + df["hhmm"]
    df["time_dt"] = pd.to_datetime(df["time"], utc=True)
    df["time_key"] = df["time_dt"].dt.strftime("%Y-%m-%d %H:%M")
    return df.drop(columns="hhmm")


TRUTH = storms([
    ("s1", "1", "12:00", 0.5, 0.5, 0.0),     # inside swath A, same hour  -> observed
    ("s2", "1", "13:00", 0.5, 0.5, 1.0),     # inside swath A's area, but no swath there at 13:00
    ("s3", "2", "12:00", 5.0, 5.0, 0.0),     # inside swath B's area, but B is drawn at 13:00
    ("s4", "3", "13:00", 9.0, 9.0, 0.0),     # outside every swath
    ("s5", "4", "12:00", 1.0, 0.5, 0.0),     # exactly on swath A's edge
])
EPOCH = datetime(2005, 7, 18, 12, tzinfo=timezone.utc)
SATELLITE = dict(altitude_m=700_000, swath_width_m=1_450_000, epoch=EPOCH, obs_sample_step_seconds=30)


def under_the_satellite(sat, t):
    """The middle (lon, lat) of the satellite's footprint at time t: about its sub-satellite point."""
    p = compute_ground_track(sat, [t]).geometry.iloc[0].centroid
    return p.x, p.y


def test_ltan_labels_and_times():
    assert format_ltan_minutes(0) == "00:00"
    assert format_ltan_minutes(790) == "13:10"
    assert format_ltan_minutes(1430) == "23:50"
    assert format_ltan_minutes(1500) == "01:00"            # wraps past midnight
    assert ltan_minutes_to_time_obj(790) == time(13, 10)


def test_node_interval_forward_and_centered():
    assert get_node_interval(T, node_interval_hours=1, node_window_mode="forward") == (T, T + pd.Timedelta(hours=1))
    assert get_node_interval(T, node_interval_hours=1, node_window_mode="centered") == (
        T - pd.Timedelta(minutes=30), T + pd.Timedelta(minutes=30))
    assert get_node_interval(datetime(2005, 7, 18, 12, 0), node_interval_hours=1,
                             node_window_mode="forward")[0] == T           # times without a zone are UTC
    with pytest.raises(ValueError):
        get_node_interval(T, node_interval_hours=1, node_window_mode="backward")


def test_one_hour_sampled_every_30_seconds_is_120_samples():
    s = build_sample_times([T], node_interval_hours=1, node_window_mode="forward", obs_sample_step_seconds=30)
    assert len(s) == 120
    assert s[0] == T and s[-1] == T + pd.Timedelta(minutes=59, seconds=30)


def test_sample_times_cover_each_interval_once():
    # 12:00 and 12:30, centered hours: 11:30-12:30 and 12:00-13:00 overlap; each time once
    s = build_sample_times(pd.Series([T, T + pd.Timedelta(minutes=30), T]), node_interval_hours=1,
                           node_window_mode="centered", obs_sample_step_seconds=60)
    assert len(s) == 90 and s.is_unique and s.is_monotonic_increasing
    assert s[0] == T - pd.Timedelta(minutes=30) and s[-1] == T + pd.Timedelta(minutes=59)
    assert build_sample_times([], node_interval_hours=1, node_window_mode="centered",
                              obs_sample_step_seconds=60).empty


def test_storm_polygons_are_the_union_of_their_cells_split_at_the_antimeridian():
    lat, lon = np.arange(-90, 90.1, 0.5), np.arange(-180, 180, 0.625)       # MERRA-2-like grid
    nlon = len(lon)
    row = int(np.searchsorted(lat, 10.0))                                  # lat 10.0
    two_cells = [row * nlon + 8, row * nlon + 9]                           # lon -175.0, -174.375
    seam = [row * nlon + 0, row * nlon + nlon - 1]                         # lon -180.0 and 179.375
    one, crossing = storm_polygons([two_cells, seam], np.array([-174.7, 179.7]), lat, lon)
    assert one.equals(box(-175.3125, 9.75, -174.0625, 10.25))
    assert crossing.geom_type == "MultiPolygon"                            # one storm across +-180
    assert sorted(g.bounds for g in crossing.geoms) == [(-180.0, 9.75, -179.6875, 10.25),
                                                        (179.0625, 9.75, 180.0, 10.25)]
    assert crossing.area == pytest.approx(2 * 0.625 * 0.5)


def test_storm_is_observed_only_under_the_satellite_during_its_own_interval():
    # A real TAT-C run: 2 x 2 degree storms at 12:00 (centered hours, sampled every 30 s)
    sat, _ = create_single_sso_satellite(810, 0.0, **SATELLITE)
    lon, lat = under_the_satellite(sat, T)
    truth = storms([
        ("under", "1", "12:00", lon, lat, 0.0),         # under the satellite in its own hour
        ("later", "1", "14:00", lon, lat, 1.0),         # same place, two hours later: satellite elsewhere
        ("far", "2", "12:00", lon + 90, 0.0, 0.0),      # a quarter of the globe away
    ])
    truth["geometry"] = [box(x - 1, y - 1, x + 1, y + 1).wkt for x, y in zip(truth["lon"], truth["lat"])]
    gdf = make_truth_geodataframe(truth, node_interval_hours=1, node_window_mode="centered")
    times = build_sample_times(truth["time_dt"], node_interval_hours=1, node_window_mode="centered",
                               obs_sample_step_seconds=30)
    observed = observe_storms(gdf, sat, times, min_viewed_fraction=0.0)
    assert observed["app_id"].tolist() == ["under"]
    row = observed.iloc[0]
    assert row["viewed_fraction"] == pytest.approx(1.0)                    # 2 degrees << 1450 km swath
    assert abs(pd.Timestamp(row["observation_time"]) - T) <= pd.Timedelta(minutes=1)
    # viewed area: the 2 x 2 degree box on the ellipsoid, about (2 * 111 km)^2 * cos(lat)
    assert row["viewed_area"] == pytest.approx((2 * 111.2e3) ** 2 * np.cos(np.radians(lat)), rel=0.02)
    assert observe_storms(gdf, sat, times, min_viewed_fraction=1.0).empty  # more than all: none


def test_a_storm_at_the_swath_edge_is_partly_viewed():
    sat, _ = create_single_sso_satellite(810, 0.0, **SATELLITE)
    lon, lat = under_the_satellite(sat, T)
    edge = storms([("edge", "1", "12:00", lon, lat, 0.0)])
    # 14 degrees wide (about 1500 km at the equator, more than the 1450 km swath): only partly viewed
    edge["geometry"] = [box(lon - 7, lat - 0.5, lon + 7, lat + 0.5).wkt]
    gdf = make_truth_geodataframe(edge, node_interval_hours=1, node_window_mode="centered")
    times = build_sample_times(edge["time_dt"], node_interval_hours=1, node_window_mode="centered",
                               obs_sample_step_seconds=30)
    (fraction,) = observe_storms(gdf, sat, times, min_viewed_fraction=0.0)["viewed_fraction"]
    assert 0.5 < fraction < 1.0
    assert observe_storms(gdf, sat, times, min_viewed_fraction=fraction).empty


def test_design_summary_fractions_and_first_observed_age():
    observed = TRUTH[TRUTH["app_id"].isin(["s2", "s3"])]
    row = summarize_design(780, 45, TRUTH, observed)
    assert (row["true_nodes"], row["observed_nodes"]) == (5, 2)
    assert row["node_observation_fraction"] == pytest.approx(2 / 5)
    assert (row["true_lineages"], row["observed_lineages"]) == (4, 2)
    assert row["lineage_observation_fraction"] == pytest.approx(2 / 4)
    # first observed storm of lineage 1 is s2 (relative age 1.0); of lineage 2, s3 (0.0)
    assert row["mean_first_observed_relative_age"] == pytest.approx(0.5)
    assert row["LTAN_label"] == "13:00"


def test_truth_lineage_table():
    t = compute_truth_lineage_table(TRUTH).set_index("Root_ID")
    assert t.loc["1", "lineage_node_count"] == 2
    assert t.loc["1", "lineage_lifetime_hours"] == pytest.approx(1.0)       # 12:00 to 13:00
    assert t.loc["2", "lineage_lifetime_hours"] == pytest.approx(0.0)


def test_long_lived_lineages_have_at_least_the_minimum_number_of_storms():
    truth_l = pd.DataFrame({"Root_ID": ["1", "2", "3"], "lineage_node_count": [1, 2, 3]})
    observed_l = pd.DataFrame({"Root_ID": ["1", "3"]})
    t, o = filter_long_lived_lineages(truth_l, observed_l, min_node_count=2)
    assert list(t["Root_ID"]) == ["2", "3"] and list(o["Root_ID"]) == ["3"]


def test_subset_summary_numbers():
    lineages = pd.DataFrame({"lineage_node_count": [1, 1, 2, 6], "lineage_lifetime_hours": [0.0, 0.0, 1.0, 5.0]})
    s = truth_subset_summary(pd.DataFrame({"app_id": range(10)}), lineages, n_edges=7)
    assert s["storm objects"] == 10 and s["temporal edges (both storms in subset)"] == 7 and s["lineages"] == 4
    assert s["single-node lineages"] == "2 (50.0%)" and s["multi-node lineages"] == "2 (50.0%)"
    assert s["  with 2-5 nodes"] == 1 and s["  with 6 or more nodes"] == 1
    assert s["multi-node lineage lifetime"] == "median 180 min, mean 180 min, max 300 min"


def test_per_ltan_mean_standard_error_and_true_anomaly_zero():
    summary = pd.DataFrame({
        "LTAN_min": [780] * 4, "true_anomaly_deg": [0.0, 90.0, 180.0, 270.0],
        "node_observation_fraction": [0.1, 0.2, 0.3, 0.4], "lineage_observation_fraction": [0.2, 0.2, 0.2, 0.2],
        "observed_nodes": [1, 2, 3, 4], "observed_lineages": [2, 2, 2, 2],
    })
    (row,) = compute_stats_by_ltan(summary).to_dict("records")
    sd = (((0.1 - 0.25) ** 2 + (0.2 - 0.25) ** 2 + (0.3 - 0.25) ** 2 + (0.4 - 0.25) ** 2) / 3) ** 0.5
    assert row["n_true_anomaly_samples"] == 4
    assert row["node_fraction_mean"] == pytest.approx(0.25)
    assert row["node_fraction_std"] == pytest.approx(sd)
    assert row["node_fraction_sem"] == pytest.approx(sd / 2)                 # sd / sqrt(4)
    assert row["lineage_fraction_sem"] == pytest.approx(0.0)
    assert row["ta0_node_fraction"] == pytest.approx(0.1)
    assert row["ta0_minus_mean_node_fraction_percent_points"] == pytest.approx(-15.0)


def test_figures_3_and_4_are_also_saved_in_the_figure_folder(tmp_path, monkeypatch):
    # With figure_dir, Figures 3 and 4 are also saved there: same file names, same PNG bytes.
    import matplotlib.pyplot as plt
    plt.switch_backend("Agg")
    monkeypatch.setattr(plt, "show", lambda: None)
    out, figs = tmp_path / "osse", tmp_path / "figures" / "osse"
    out.mkdir()
    pts = lineage_age_points(pd.DataFrame({
        "Root_ID": ["1", "1", "2"], "time": ["2005-07-18 18:00", "2005-07-18 19:00", "2005-07-19 00:30"],
        "absolute_age_min": [0.0, 60.0, 0.0]}))
    plot_temporal_lineage_age_density_shifted_linear(pts, title="t", output_path=str(out / FIG3_PNG),
                                                     figure_dir=str(figs))
    summary = pd.DataFrame({
        "LTAN_min": [0, 0, 600, 600], "true_anomaly_deg": [0.0, 180.0, 0.0, 180.0],
        "node_observation_fraction": [0.1, 0.2, 0.3, 0.4], "lineage_observation_fraction": [0.2, 0.3, 0.4, 0.5],
        "observed_nodes": [1, 2, 3, 4], "observed_lineages": [1, 2, 3, 4]})
    plot_node_observability_by_ltan(summary, compute_stats_by_ltan(summary), desirable_regions=[(2.0, 7.0, "r")],
                                    png_path=str(out / FIG4_PNG), pdf_path=str(out / FIG4_PDF), figure_dir=str(figs))
    assert sorted(p.name for p in figs.iterdir()) == sorted([FIG3_PNG, FIG4_PNG, FIG4_PDF])
    for name in (FIG3_PNG, FIG4_PNG):
        assert (figs / name).read_bytes() == (out / name).read_bytes()
    plt.close("all")


def test_figure_3_time_axis_starts_at_18_utc():
    assert list(shifted_hour([18.0, 0.0, 6.0, 12.0, 17.5])) == [0.0, 6.0, 12.0, 18.0, 23.5]
    pts = lineage_age_points(pd.DataFrame({
        "Root_ID": ["1", "1"], "time": ["2005-07-18 18:00", "2005-07-19 00:30"], "absolute_age_min": [0.0, 390.0]}))
    assert list(pts["plot_hour"]) == [0.0, 6.5] and list(pts["age_min"]) == [0.0, 390.0]


def test_hour_of_day_in_decimal_hours():
    s = pd.Series(pd.to_datetime(["2005-07-18 18:30:00", "2005-07-19 00:00:00", "2005-07-19 06:15:36"]))
    assert hour_of_day_decimal(s).tolist() == pytest.approx([18.5, 0.0, 6.26])


def test_each_observed_lineage_keeps_its_first_observation():
    observed = storms([("a2", "7", "13:00", 0, 0, 0.5), ("a1", "7", "12:00", 0, 0, 0.0),
                       ("b1", "9", "14:00", 0, 0, 1.0)])
    t = lineage_observation_table(780, 45, observed).set_index("Root_ID")
    assert t.loc["7", "first_observed_time"] == "2005-07-18 12:00" and t.loc["7", "first_observed_relative_age"] == 0.0
    assert t.loc["7", "number_observed_nodes"] == 2 and t.loc["9", "number_observed_nodes"] == 1
    assert (t["LTAN_label"].unique().tolist(), t["true_anomaly_deg"].unique().tolist()) == (["13:00"], [45.0])
    assert lineage_observation_table(780, 45, observed.iloc[0:0]).empty


def test_lineage_lifetime_is_added_to_observed_lineages():
    observed = pd.DataFrame({"Root_ID": ["7", "9"], "first_observed_relative_age": ["0.5", "n/a"]})
    truth = pd.DataFrame({"Root_ID": ["7", "9", "11"], "lineage_lifetime_hours": [2.0, 0.0, 5.0],
                          "lineage_node_count": [3, 1, 6]})
    out = add_lineage_lifetime_to_observed_lineages(observed, truth)
    assert out["lineage_lifetime_hours"].tolist() == [2.0, 0.0] and out["lineage_node_count"].tolist() == [3, 1]
    assert out["first_observed_relative_age"].iloc[0] == 0.5 and pd.isna(out["first_observed_relative_age"].iloc[1])
    assert add_lineage_lifetime_to_observed_lineages(pd.DataFrame(), truth).empty


def test_saved_storms_are_read_back_exactly(tmp_path):
    x = 0.1 + 0.2                                             # 0.30000000000000004: needs all 17 digits
    pd.DataFrame({"app_id": ["0042"], "Root_ID": ["11"], "Global_ID": ["11A"], "time": ["2005-07-18 20:30"],
                  "lon": [x], "lat": [33.0]}).to_csv(tmp_path / TRUTH_NODES_CSV, index=False)
    df = load_truth_storms(str(tmp_path))
    assert (df.loc[0, "app_id"], df.loc[0, "Root_ID"], df.loc[0, "lon"]) == ("0042", "11", x)
    assert df.loc[0, "time_key"] == "2005-07-18 20:30" and str(df.loc[0, "time_dt"].tz) == "UTC"


def test_satellite_carries_the_requested_swath():
    sat, inst = create_single_sso_satellite(810, 90.0, **SATELLITE)
    assert sat.instruments == [inst] and sat.name == "Single_SSO_Ltan_1330_TA_090"
    assert inst.is_rectangular
    assert utils.field_of_regard_to_swath_width(700_000, inst.cross_track_field_of_view) == pytest.approx(1_450_000)
    # along track: the distance the ground track advances in 30 s (about 7 km/s * 30 s)
    along = utils.field_of_regard_to_swath_width(700_000, inst.along_track_field_of_view)
    assert 180_000 < along < 230_000


def test_missing_ages_stay_missing_in_the_truth_table(caplog):
    from gft.graph import MemoryStore
    from gft.osse import read_region_storms
    nodes = pd.DataFrame({"node_id": ["a", "b"], "time": [T, T], "label": [1, 2], "lon": [0.5, 0.6],
                          "lat": [0.5, 0.5], "lineage": ["1", "2"], "branch": ["1", "2"],
                          "age_min": [0.0, None], "relative_age": [0.0, None]})
    with caplog.at_level("WARNING", logger="gft.osse"):
        truth, _ = read_region_storms(MemoryStore(nodes), start_time="2005-07-18 00:00",
                                      end_time="2005-07-19 00:00", region=(0, 1, 0, 1))
    assert truth["absolute_age_min"].isna().tolist() == [False, True]
    assert "1 of 2 storms have no absolute_age_min" in caplog.text


def test_a_failed_design_stops_the_sweep(tmp_path, monkeypatch):
    from gft import osse
    TRUTH.assign(geometry=[box(x - 1, y - 1, x + 1, y + 1).wkt for x, y in zip(TRUTH["lon"], TRUTH["lat"])]
                 ).to_csv(tmp_path / TRUTH_NODES_CSV, index=False)

    def fail(*args, **kwargs):
        raise ValueError("no orbit")

    monkeypatch.setattr(osse, "observe_storms", fail)
    with pytest.raises(RuntimeError, match="2 of 2 designs failed.*no orbit"):
        osse.run_sampling_sweep(str(tmp_path), ltan_values=[0, 600], true_anomaly_values=[0], n_workers=1,
                                altitude_m=7e5, swath_width_m=1e6, epoch=datetime(2005, 7, 18, tzinfo=timezone.utc),
                                obs_sample_step_seconds=30, node_interval_hours=1, node_window_mode="centered",
                                min_viewed_fraction=0.0, min_lineage_node_count=2, save_detailed_tables=False)
    assert (tmp_path / osse.RUNTIME_CSV).exists()
