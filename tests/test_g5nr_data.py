"""G5NR input data (src/gft/g5nr_data.py): file names and addresses follow NASA's pattern; the
download copies every hourly file of the window, keeps files already there, cuts each file to
what the pipeline uses (also with several threads at once) and rejects cut-off downloads;
combining keeps LWTUP and PRECTOT between 66.5 S and 66.5 N, in time order, compressed. No
network needed: the "server" in these tests is a local folder (a file:// address).
"""
import io
import os
import urllib.request
from datetime import datetime, timedelta

import numpy as np
import pytest
import xarray as xr

from gft.g5nr_data import (combine_g5nr_files, download_g5nr_hours, hourly_file_name, hourly_file_url,
                           hourly_times)

T = datetime(2005, 7, 18, 20, 30)


def test_file_name_and_address_follow_nasas_pattern():
    assert hourly_file_name(T) == "c1440_NR.tavg01hr_2d_met3_Cx.20050718_2030z.nc4"
    assert hourly_file_url(T) == ("https://g5nr.nccs.nasa.gov/data/DATA/0.5000_deg/tavg/tavg01hr_2d_met3_Cx/"
                                  "Y2005/M07/D18/c1440_NR.tavg01hr_2d_met3_Cx.20050718_2030z.nc4")


def test_the_papers_window_is_1781_hours():
    times = hourly_times(T, datetime(2005, 10, 1, 0, 30))
    assert len(times) == 1781 and times[0] == T and times[-1] == datetime(2005, 10, 1, 0, 30)


def server_path(folder, t):
    """Where the fake server keeps hour t (NASA's folder layout)."""
    day = folder / f"Y{t:%Y}" / f"M{t:%m}" / f"D{t:%d}"
    day.mkdir(parents=True, exist_ok=True)
    return day / hourly_file_name(t)


def test_download_copies_every_hour_and_keeps_files_already_there(tmp_path):
    times = hourly_times(T, T + timedelta(hours=4))          # crosses midnight: two day folders
    for t in times:
        server_path(tmp_path / "server", t).write_bytes(f"hour {t:%H:%M}".encode())
    url = (tmp_path / "server").as_uri()
    files = download_g5nr_hours(T, times[-1], str(tmp_path / "out"), subset=False, base_url=url)
    assert [os.path.basename(f) for f in files] == [hourly_file_name(t) for t in times]
    assert open(files[4], "rb").read() == b"hour 00:30"
    (tmp_path / "out" / hourly_file_name(T)).write_bytes(b"kept")
    download_g5nr_hours(T, times[-1], str(tmp_path / "out"), subset=False, base_url=url)
    assert open(files[0], "rb").read() == b"kept"             # not downloaded again


def test_download_keeps_only_what_the_pipeline_uses(tmp_path):
    """Eight hours with four threads at once: NetCDF is not thread-safe, the cutting must not crash."""
    times = hourly_times(T, T + timedelta(hours=7))
    lats = np.arange(-70.0, 70.5, 0.5)
    for t in times:
        fake_hour(server_path(tmp_path / "server", t), t, lats)
    files = download_g5nr_hours(T, times[-1], str(tmp_path / "out"), workers=4, base_url=(tmp_path / "server").as_uri())
    assert sorted(os.listdir(tmp_path / "out")) == sorted(hourly_file_name(t) for t in times)    # nothing left over
    for f, t in zip(files, times):
        with xr.open_dataset(f) as ds:
            assert sorted(ds.data_vars) == ["LWTUP", "PRECTOT"]
            assert (float(ds.lat.min()), float(ds.lat.max()), ds.lat.size) == (-66.5, 66.5, 267)
            assert float(ds.LWTUP.max()) == t.hour and float(ds.PRECTOT.max()) == t.hour / 10


class CutOffResponse(io.BytesIO):
    """A server answer that announces 100 bytes but sends fewer."""
    headers = {"Content-Length": "100"}


def test_a_cut_off_download_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout: CutOffResponse(b"only 12 bytes"))
    with pytest.raises(RuntimeError):
        download_g5nr_hours(T, T, str(tmp_path / "out"), subset=False, retries=2, wait=0)
    assert os.listdir(tmp_path / "out") == []                 # no file that looks complete


def test_a_missing_hour_is_an_error(tmp_path):
    with pytest.raises(RuntimeError):
        download_g5nr_hours(T, T, str(tmp_path / "out"), base_url=(tmp_path / "empty").as_uri(), retries=1, wait=0)


def fake_hour(path, t, lats):
    """One hourly file like NASA's: LWTUP, PRECTOT and one more variable; LWTUP = the hour; time
    stored as NASA does (whole minutes since that hour)."""
    shape = (1, lats.size, 3)
    xr.Dataset({"LWTUP": (("time", "lat", "lon"), np.full(shape, float(t.hour))),
                "PRECTOT": (("time", "lat", "lon"), np.full(shape, t.hour / 10)),
                "OTHER": (("time", "lat", "lon"), np.zeros(shape))},
               coords={"time": [np.datetime64(t)], "lat": lats, "lon": [0.0, 0.5, 1.0]}).to_netcdf(
        path, encoding={"time": {"units": f"minutes since {t:%Y-%m-%d %H:%M:%S}", "dtype": "int32"}})


def test_combine_keeps_two_variables_between_66_5_s_and_n_in_time_order(tmp_path):
    lats = np.arange(-70.0, 70.5, 0.5)                       # beyond 66.5 on both sides
    files = []
    for t in (T + timedelta(hours=1), T):                   # given out of time order
        files.append(str(tmp_path / hourly_file_name(t)))
        fake_hour(files[-1], t, lats)
    out = combine_g5nr_files(files, str(tmp_path / "combined.nc4"))
    with xr.open_dataset(out) as ds:
        assert sorted(ds.data_vars) == ["LWTUP", "PRECTOT"]
        assert (float(ds.lat.min()), float(ds.lat.max()), ds.lat.size) == (-66.5, 66.5, 267)
        assert ds.time.values.tolist() == sorted(ds.time.values.tolist())
        assert float(ds.LWTUP.isel(time=0).max()) == 20.0 and float(ds.PRECTOT.isel(time=1).max()) == 2.1
        assert ds.LWTUP.encoding["zlib"] and ds.LWTUP.encoding["complevel"] == 4
