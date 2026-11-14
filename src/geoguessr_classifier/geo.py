"""Geographic helpers."""

import numpy as np
from sklearn.neighbors import BallTree

EARTH_RADIUS_KM = 6371.0


def within_km(query_latlon: np.ndarray, ref_latlon: np.ndarray, km: float) -> np.ndarray:
    """For each query point, True if at least one reference point is closer than `km`.

    Both arrays have shape (n, 2) with columns (latitude, longitude) in degrees.
    Uses great-circle (haversine) distance.
    """
    if len(ref_latlon) == 0 or len(query_latlon) == 0:
        return np.zeros(len(query_latlon), dtype=bool)
    tree = BallTree(np.radians(ref_latlon), metric="haversine")
    counts = tree.query_radius(np.radians(query_latlon), r=km / EARTH_RADIUS_KM, count_only=True)
    return counts > 0
