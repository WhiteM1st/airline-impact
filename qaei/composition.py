"""Scale the course GEOS-Chem response to the airline's annual NOx.

Subtract the C48 baseline from the route run to isolate the 28.1 Gg/yr
NOx perturbation. The calculation assumes that ozone and PM2.5 change
in proportion to the NOx inventory.
"""

from pathlib import Path

import numpy as np
import xarray as xr

from . import constants as c

# One Dobson unit corresponds to 2.687e20 ozone molecules per square metre.
DU_MOL_PER_M2 = 4.4615e-4


def load_grid(data_dir):
    """Read the centre and corner coordinates and areas of the C48 cells."""
    with xr.open_dataset(Path(data_dir) / "GC_Output" / "c48_grid.nc4") as g:
        return {k: g[k].values for k in ("lat", "lon", "lat_b", "lon_b", "area")}


def load_population(data_dir):
    """Read the 2015 population count for each C48 cell."""
    with xr.open_dataset(Path(data_dir) / "GC_Output" / "Population_2015_c48.nc") as p:
        return p["pop"].values[0]


def load_response(data_dir, name):
    """Read one GEOS-Chem annual mean and cast the arrays to float64."""
    path = Path(data_dir) / "GC_Output" / f"{name}_data_v2.npz"
    try:
        with np.load(path) as z:
            return {k: z[k].astype(np.float64) for k in z.files}
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing {path}. Use the v2 GEOS-Chem files from the course archive.") from exc


def nox_by_layer(path):
    """Integrate the course NOx flux by layer, in kg NO2 per year."""
    with xr.open_dataset(path) as ds:
        flux = ds["nox"].values[0]                       # kg m-2 s-1, (lev, lat, lon)
        lat = ds["lat"].values
        levels = ds["lev"].values
    edges = np.radians(np.append(lat - 0.5, lat[-1] + 0.5))
    area = c.R_EARTH ** 2 * np.radians(1.0) * np.diff(np.sin(edges))
    mass = (flux * area[:, None]).sum(axis=(1, 2)) * c.SECONDS_PER_YEAR
    return dict(zip(levels.tolist(), mass.tolist()))


def nox_in_emissions_file(path):
    """Check the stated annual NOx inventory against the gridded file."""
    return sum(nox_by_layer(path).values())


def level_28_pressure_edges(surface_pressure=c.P_SL):
    """Return the bottom and top pressures of GEOS-Chem layer 28, in Pa.

    A and B are for edges 28 and 29 of the native GEOS vertical grid.
    https://geos-chem.readthedocs.io/en/14.7.1/supplemental-guides/vertical-grids.html
    """
    bottom = 223.898e2 + 0.1136021 * surface_pressure
    top = 224.363e2 + 0.06372006 * surface_pressure
    return bottom, top


class Response:
    """Store the route-minus-baseline fields and the grid used to weight them."""

    def __init__(self, data_dir, data_name, reference_nox=c.NOX_REFERENCE):
        case = load_response(data_dir, data_name.lower())
        base = load_response(data_dir, "base")
        self.grid = load_grid(data_dir)
        self.population = load_population(data_dir)
        self.reference_nox = reference_nox
        if not np.allclose(case["cs_area"], self.grid["area"]):
            raise ValueError("grid file does not match the GEOS-Chem output")
        # Subtract the baseline before applying the airline's NOx scale factor.
        self.d_o3_mass = case["mean_global_O3"] - base["mean_global_O3"]      # kg, 3D
        self.d_sfc_o3 = case["mean_sfc_O3"] - base["mean_sfc_O3"]             # mol/mol
        self.d_sfc_pm = case["mean_sfc_PM"] - base["mean_sfc_PM"]             # ug/m3
        self.area = base["cs_area"]

    def scale(self, nox):
        """Divide the annual NOx (kg) by the reference inventory."""
        return nox / self.reference_nox

    def ozone_burden(self, nox):
        """Sum the change in ozone mass over all cells and levels (kg)."""
        return self.scale(nox) * self.d_o3_mass.sum()

    def ozone_column(self, nox):
        """Return the global area-weighted change in the ozone column (DU)."""
        column = self.d_o3_mass.sum(axis=0) / c.M_O3 / self.area / DU_MOL_PER_M2
        return self.scale(nox) * (column * self.area).sum() / self.area.sum()

    def surface_ozone(self, nox):
        """Map of the change in surface ozone (mol/mol)."""
        return self.scale(nox) * self.d_sfc_o3

    def surface_pm(self, nox):
        """Map of the change in surface PM2.5 (ug/m3)."""
        return self.scale(nox) * self.d_sfc_pm

    def population_weighted(self, field):
        return float((self.population * field).sum() / self.population.sum())

    def exposure(self, nox):
        """Return population-weighted ozone (ppbv) and PM2.5 (ug/m3) changes."""
        return (self.population_weighted(self.surface_ozone(nox)) * 1e9,
                self.population_weighted(self.surface_pm(nox)))

    def sensitivity(self):
        """Return the composition changes per kg of NOx for impact.assess."""
        o3_ppb, pm = self.exposure(1.0)
        return {
            "ozone_kg": self.ozone_burden(1.0),
            "ozone_du": self.ozone_column(1.0),
            "ozone_ppb": o3_ppb,
            "pm_ugm3": pm,
        }
