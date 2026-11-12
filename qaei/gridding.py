"""Great-circle tracks and allocation of fuel burn to a regular 1 x 1 degree grid."""

import numpy as np

from . import constants as c
from .mission import great_circle_distance, mass_along_track

LAT_EDGES = np.arange(-90.0, 91.0, 1.0)
LON_EDGES = np.arange(-180.0, 181.0, 1.0)
LEVEL_DEPTH = 100.0   # m


def _unit_vector(point):
    phi, lam = np.radians(point)
    return np.array([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)])


def track_points(start, end, fraction):
    """Latitude and longitude (degrees) at given fractions of the great circle."""
    a, b = _unit_vector(start), _unit_vector(end)
    sigma = np.arccos(np.clip(a @ b, -1.0, 1.0))
    f = np.asarray(fraction, dtype=float)[:, None]
    xyz = (np.sin((1.0 - f) * sigma) * a + np.sin(f * sigma) * b) / np.sin(sigma)
    lat = np.degrees(np.arcsin(np.clip(xyz[:, 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    return lat, lon


def calc_waypoints(start, end, N):
    """N evenly spaced (lat, lon) waypoints from start to end inclusive."""
    lat, lon = track_points(start, end, np.linspace(0.0, 1.0, N))
    return np.column_stack([lat, lon])


def calc_area(lat_edges=LAT_EDGES, lon_edges=LON_EDGES):
    """Area (m2) of each cell of a regular latitude-longitude grid."""
    dlam = np.radians(np.diff(lon_edges))
    dsin = np.diff(np.sin(np.radians(lat_edges)))
    return c.R_EARTH ** 2 * np.outer(dsin, dlam)


def grid_mission(origin, destination, mass_end, breguet_c, n_seg=200_000):
    """Fuel burned (kg) in each 1 x 1 degree cell for a single flight.

    The track is cut into n_seg short segments. Each segment's fuel burn is
    the Breguet mass change across it, assigned to the cell holding the
    segment midpoint. With segments of a few tens of metres the allocation
    error at cell boundaries is negligible.
    """
    distance = great_circle_distance(origin, destination)
    edges = np.linspace(0.0, 1.0, n_seg + 1)
    mass = mass_along_track(edges * distance, distance, mass_end, breguet_c)
    burn = mass[:-1] - mass[1:]
    lat, lon = track_points(origin, destination, 0.5 * (edges[:-1] + edges[1:]))
    i = np.clip(np.floor(lat + 90.0).astype(int), 0, 179)
    j = np.floor(lon + 180.0).astype(int) % 360
    grid = np.zeros((180, 360))
    np.add.at(grid, (i, j), burn)
    return grid


def level_index(altitude):
    """Index of the 100 m vertical level containing a given altitude."""
    return int(altitude // LEVEL_DEPTH)


def to_3d(grid_2d, altitude, n_levels=150):
    """Place a single-level burn map on the 1 x 1 degree x 100 m grid."""
    grid = np.zeros((n_levels,) + grid_2d.shape, dtype=np.float32)
    grid[level_index(altitude)] = grid_2d
    return grid
