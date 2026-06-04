from __future__ import annotations

import numpy as np


def latlon_to_local_xy_meters(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    *,
    origin_lat_deg: float,
    origin_lon_deg: float,
) -> np.ndarray:
    """Convert WGS84 lat/lon to a local tangent-plane (x,y) in meters.

    This uses an equirectangular approximation around the origin.
    It is sufficient for small areas at VPAIR route scale.

    Args:
        lat_deg: array-like latitudes in degrees
        lon_deg: array-like longitudes in degrees
        origin_lat_deg: origin latitude in degrees
        origin_lon_deg: origin longitude in degrees

    Returns:
        array of shape (N, 2) with x (east) and y (north) in meters.
    """
    lat_rad = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon_rad = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    lat0 = np.deg2rad(float(origin_lat_deg))
    lon0 = np.deg2rad(float(origin_lon_deg))
    earth_radius_m = 6_371_000.0
    x = (lon_rad - lon0) * np.cos(lat0) * earth_radius_m
    y = (lat_rad - lat0) * earth_radius_m
    return np.column_stack([x, y])
