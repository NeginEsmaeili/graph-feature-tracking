"""
G5NR input data: download NASA GMAO's hourly 0.5-degree GEOS-5 Nature Run files and combine
them into the single NetCDF file the pipeline reads (scripts/GFT Data Download.ipynb).

The input file of the paper (g5nr_0.5deg_met3_global_66.5_20050718-20051001_3months.nc4) is
made from NASA's 0.5-degree, 1-hourly, time-averaged, single-level product
"tavg01hr_2d_met3_Cx": one file per hour, stamped at hh:30 (the average over that hour). The
combined file keeps two variables, LWTUP (upwelling longwave flux at the top of the atmosphere,
W m-2) and PRECTOT (total precipitation, kg m-2 s-1), and the latitudes -66.5 to 66.5 (the
polar regions are left out); it is compressed like the paper's file (zlib level 4).

NASA's hourly files hold 71 variables on the whole globe, about 74 MB each (about 132 GB for the
1,781 hours), so by default each file is cut to that part right after it is downloaded and the
original is deleted. The values are not changed: the combined file equals the paper's file.
"""
from __future__ import annotations

import logging
import os
import shutil
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

BASE_URL = "https://g5nr.nccs.nasa.gov/data/DATA/0.5000_deg/tavg/tavg01hr_2d_met3_Cx"
FILE_PREFIX = "c1440_NR.tavg01hr_2d_met3_Cx"
VARIABLES = ("LWTUP", "PRECTOT")
LAT_MAX = 66.5

# The NetCDF/HDF5 libraries are not safe to use from several threads at once (it crashes):
# downloads run in parallel, the cutting one file at a time.
_NETCDF_LOCK = threading.Lock()


def hourly_file_name(t: datetime) -> str:
    """NASA's name of the file stamped t, e.g. c1440_NR.tavg01hr_2d_met3_Cx.20050718_2030z.nc4."""
    return f"{FILE_PREFIX}.{t:%Y%m%d_%H%M}z.nc4"


def hourly_file_url(t: datetime, base_url: str = BASE_URL) -> str:
    """Where NASA keeps that file: <base_url>/Y2005/M07/D18/<file name>."""
    return f"{base_url}/Y{t:%Y}/M{t:%m}/D{t:%d}/{hourly_file_name(t)}"


def hourly_times(start: datetime, end: datetime, step: timedelta = timedelta(hours=1)) -> list[datetime]:
    """The time stamps from start to end, both included, step apart."""
    times, t = [], start
    while t <= end:
        times.append(t)
        t += step
    return times


def _keep(ds, variables: tuple[str, ...], lat_max: float):
    """Only `variables`, and only the latitudes -lat_max..lat_max (in either latitude order)."""
    lat = ds["lat"].values
    ds = ds[list(variables)]
    return ds.sel(lat=slice(-lat_max, lat_max) if lat[0] < lat[-1] else slice(lat_max, -lat_max))


def subset_g5nr_file(src: str, dest: str, *, variables: tuple[str, ...] = VARIABLES,
                     lat_max: float = LAT_MAX) -> str:
    """Writes the part of one hourly file that the pipeline uses (`variables`, latitudes
    -lat_max..lat_max, values unchanged) to dest, compressed. Returns dest."""
    import xarray as xr

    with xr.open_dataset(src, engine="netcdf4") as ds:
        part = _keep(ds, variables, lat_max).load()
    part.to_netcdf(dest, format="NETCDF4", engine="netcdf4",
                   encoding={v: {"zlib": True, "complevel": 4} for v in variables})
    return dest


def _download_one(url: str, dest: str, *, retries: int, timeout: float, wait: float, subset: bool) -> str:
    """Downloads url to dest through dest + ".part" (cut to the part the pipeline uses if
    subset), trying up to `retries` times (waiting wait, 2 x wait, ... seconds in between). A
    download shorter than the size the server announced counts as failed. Returns "ok", "skip"
    (dest already there and not empty) or "fail"."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return "skip"
    part = dest + ".part"
    request = urllib.request.Request(url, headers={"User-Agent": "gft-data-download/1.0"})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response, open(part, "wb") as f:
                expected = response.headers.get("Content-Length")
                shutil.copyfileobj(response, f, 1024 * 1024)
            if expected is not None and os.path.getsize(part) != int(expected):
                raise OSError(f"download cut off: {os.path.getsize(part):,} of {int(expected):,} bytes")
            if subset:
                with _NETCDF_LOCK:
                    subset_g5nr_file(part, dest + ".tmp")
                os.replace(dest + ".tmp", dest)
                os.remove(part)
            else:
                os.replace(part, dest)
            return "ok"
        except Exception as e:       # network errors: wait a little longer each time, then retry
            logger.warning(f"[try {attempt}/{retries}] {os.path.basename(dest)}: {e}")
            time.sleep(wait * attempt)
    for leftover in (part, dest + ".tmp"):
        if os.path.exists(leftover):
            os.remove(leftover)
    return "fail"


def download_g5nr_hours(start: datetime, end: datetime, out_dir: str, *, workers: int = 4, retries: int = 6,
                        timeout: float = 60, wait: float = 2, subset: bool = True,
                        base_url: str = BASE_URL) -> list[str]:
    """Downloads NASA's hourly files stamped start to end (both included, :30 stamps) into
    out_dir, a few at a time (workers; more can get throttled), skipping files already there.
    subset=True keeps only the part the pipeline uses (subset_g5nr_file) under NASA's file name;
    subset=False keeps NASA's whole files. Returns the paths in time order; raises if any file
    could not be downloaded."""
    os.makedirs(out_dir, exist_ok=True)
    times = hourly_times(start, end)
    jobs = [(hourly_file_url(t, base_url), os.path.join(out_dir, hourly_file_name(t))) for t in times]
    logger.info(f"{len(jobs)} hourly files, {times[0]:%Y-%m-%d %H:%M} to {times[-1]:%Y-%m-%d %H:%M}, into {out_dir}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda job: _download_one(*job, retries=retries, timeout=timeout, wait=wait,
                                                          subset=subset), jobs))
    failed = [os.path.basename(dest) for (_, dest), r in zip(jobs, results) if r == "fail"]
    logger.info(f"downloaded {results.count('ok')}, already there {results.count('skip')}, failed {len(failed)}")
    if failed:
        raise RuntimeError(f"{len(failed)} files could not be downloaded (run again to retry): {failed[:5]} ...")
    return [dest for _, dest in jobs]


def combine_g5nr_files(files: list[str], out_path: str, *, variables: tuple[str, ...] = VARIABLES,
                       lat_max: float = LAT_MAX) -> str:
    """Combines hourly files (whole or cut) into one NetCDF4 file at out_path: only `variables`,
    only latitudes -lat_max..lat_max, sorted by time, compressed (zlib level 4). Reads the files
    lazily (dask), so the whole period never has to fit in memory. Returns out_path."""
    import xarray as xr

    with xr.open_mfdataset(sorted(files), combine="nested", concat_dim="time",
                           preprocess=lambda ds: _keep(ds, variables, lat_max),
                           data_vars="minimal", coords="minimal", compat="override",
                           chunks={"time": 24}) as ds:
        ds = ds.sortby("time")
        encoding = {v: {"zlib": True, "complevel": 4} for v in variables}
        ds.to_netcdf(out_path, format="NETCDF4", encoding=encoding, unlimited_dims=["time"])
    logger.info(f"wrote {out_path} ({len(files)} time steps)")
    return out_path
