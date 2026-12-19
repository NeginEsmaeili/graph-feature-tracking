"""Great-circle distance and centroid velocity (Stage 2 edges, Stage 3 split ordering)."""
from __future__ import annotations

from math import radians, sin, cos, sqrt, atan2
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datetime import datetime


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance (km) between two points given in degrees, on a sphere of
    radius 6371 km (haversine formula)."""
    R = 6371.0   # src/gft/area.py uses 6,371.0088 km (IUGG mean radius) for the cell areas; the
    #              0.00014% difference is far below the velocities' precision, and changing R
    #              here would change every stored velocity, so it is kept.
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = (
        sin(dlat / 2.0) ** 2
        + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2.0) ** 2
    )
    return R * 2 * atan2(sqrt(a), sqrt(1.0 - a))


def compute_velocity_kph(p_time: datetime, c_time: datetime, p_lat: float, p_lon: float,
                         c_lat: float, c_lon: float) -> float:
    """Speed (km/h) of a storm's centroid from the parent (p_*) to the child (c_*):
    great-circle distance / time between them (order of the times does not matter).
    Returns 0.0 if the times are equal or a value cannot be read as a number."""
    try:
        plat = float(p_lat)
        plon = float(p_lon)
        clat = float(c_lat)
        clon = float(c_lon)
    except Exception:
        return 0.0

    try:
        dt_seconds = (c_time - p_time).total_seconds()
    except Exception:
        return 0.0

    if dt_seconds == 0:
        return 0.0
    if dt_seconds < 0:
        dt_seconds = abs(dt_seconds)

    hours = max(dt_seconds / 3600.0, 1e-3)
    dist_km = haversine_km(plat, plon, clat, clon)
    return float(dist_km / hours)
