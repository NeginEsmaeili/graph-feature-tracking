"""Grid-cell areas on a sphere for the regular latitude-longitude grid (shared by Stages 1 and 2)."""
from __future__ import annotations

import numpy as np
import xarray as xr


def analytic_cell_area_by_row(lat_values: np.ndarray | list[float], grid_size_deg: float) -> np.ndarray:
    """
    Physically exact area (m^2) of a lat-lon grid cell on a sphere, one
    value per latitude ROW (area depends only on latitude, not longitude).

    Uses the CELL-CENTER convention: lat_values are the center of each
    box. Confirmed (not assumed) from this G5NR grid's own metadata --
    the full global grid has 361 points from exactly -90 to +90 at 0.5deg
    resolution, which is only possible if points sit at box centers (with
    special half-size polar caps at the poles). Check: summing this formula
    over the full 361x720 global grid gives 4*pi*R^2*cos(0.25 deg), within
    0.001% of Earth's true surface area -- the two polar rows (centers at
    +/-90) come out with zero area, so the 0.25-degree caps around the poles
    are not counted. This does not affect the analysis grid (-66.5 to 66.5
    degrees), whose cells add up exactly to the area of that latitude band
    (both checked in tests/test_area_geo.py).

        A(phi) = R^2 * dlambda * (sin(phi + dphi/2) - sin(phi - dphi/2))

    Replaces both (a) the G5NR constants file's 'area' variable, which is
    labeled 'agrid_cell_area' and is the NATIVE ~7km cubed-sphere cell
    area -- it was not re-aggregated when the file was coarsened to
    0.5deg, so it is off by ~60x and does not vary correctly with
    latitude (verified against the real area of Arizona: the file gives
    4,311 km^2 vs the true 295,234 km^2; this formula gives 276,109 km^2)
    -- and (b) the Mercator-projection weighting used previously, which
    over-weights high latitudes (about 6.3x too much at 66.5N, where the
    Mercator area stretch is 1/cos^2(66.5 deg) = 6.29) because a flat-map
    projection distorts area away from the equator.
    """
    R = 6371008.8  # mean Earth radius, m (IUGG mean radius)
    dphi = np.deg2rad(grid_size_deg)
    phi = np.deg2rad(np.asarray(lat_values, dtype=np.float64))
    dlambda = np.deg2rad(grid_size_deg)
    return R**2 * dlambda * (np.sin(phi + dphi / 2) - np.sin(phi - dphi / 2))


def build_cell_area_weights(const_path: str, grid_size_deg: float) -> tuple[np.ndarray, int, int]:
    """Area (m^2) of every cell of the grid in the constants file, as a flat array
    (row-major: row * nlon + col, the same flat index Stage 1 stores in "cells").
    Only the file's latitudes and number of longitudes are used; the areas come from
    analytic_cell_area_by_row. Returns (weights_flat, nlat, nlon)."""
    with xr.open_dataset(const_path, decode_times=False) as ds:
        lat = ds["lat"].values.astype(np.float64)
        nlon = ds["lon"].size

    row_area = analytic_cell_area_by_row(lat, grid_size_deg)
    weights_flat = np.repeat(row_area, nlon).astype(np.float64)

    return weights_flat, lat.size, nlon
