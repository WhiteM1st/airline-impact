"""Ozone and PM2.5 response to the route's NOx, from the pre-computed GEOS-Chem runs.

Each GC_Output file is the annual mean of a GEOS-Chem High Performance run on
a C48 cubed-sphere grid. The route file has 28.1 Gg/yr of NOx added along the
route and the baseline file has none, so (route - baseline) is the response
to 28.1 Gg. Responses are assumed linear and scaled to the airline's NOx.
"""

from pathlib import Path

import numpy as np
import xarray as xr

from . import constants as c

# Mass of one Dobson unit of ozone per m2: 2.687e20 molecules m-2 = 4.4615e-4 mol m-2
DU_MOL_PER_M2 = 4.4615e-4


def load_grid(data_dir):
    """Cell-centre and corner coordinates and cell areas of the C48 grid."""
    with xr.open_dataset(Path(data_dir) / "GC_Output" / "c48_grid.nc4") as g:
        return {k: g[k].values for k in ("lat", "lon", "lat_b", "lon_b", "area")}


def load_population(data_dir):
    """Population (people) in each C48 cell, year 2015."""
    with xr.open_dataset(Path(data_dir) / "GC_Output" / "Population_2015_c48.nc") as p:
        return p["pop"].values[0]


def load_response(data_dir, name):
    """Annual mean fields from one GEOS-Chem run, as float64 arrays."""
    with np.load(Path(data_dir) / "GC_Output" / f"{name}_data_v2.npz") as z:
        return {k: z[k].astype(np.float64) for k in z.files}


def nox_in_emissions_file(path):
    """Annual NOx (kg, NO2 basis) in one of the route emissions files.

    Only used as a check: the files are described as holding 28.1 Gg/yr.
    """
    with xr.open_dataset(path) as ds:
        flux = ds["nox"].values[0]                       # kg m-2 s-1, (lev, lat, lon)
        lat = ds["lat"].values
    edges = np.radians(np.append(lat - 0.5, lat[-1] + 0.5))
    area = c.R_EARTH ** 2 * np.radians(1.0) * np.diff(np.sin(edges))
    return float((flux.sum(axis=0) * area[:, None]).sum() * c.SECONDS_PER_YEAR)


class Response:
    """Change in ozone and PM2.5 per unit of route NOx, with the grid and population."""

    def __init__(self, data_dir, data_name, reference_nox=c.NOX_REFERENCE):
        case = load_response(data_dir, data_name.lower())
        base = load_response(data_dir, "base")
        self.grid = load_grid(data_dir)
        self.population = load_population(data_dir)
        self.reference_nox = reference_nox
        if not np.allclose(case["cs_area"], self.grid["area"]):
            raise ValueError("grid file does not match the GEOS-Chem output")
        # Differences for the full 28.1 Gg perturbation
        self.d_o3_mass = case["mean_global_O3"] - base["mean_global_O3"]      # kg, 3D
        self.d_sfc_o3 = case["mean_sfc_O3"] - base["mean_sfc_O3"]             # mol/mol
        self.d_sfc_pm = case["mean_sfc_PM"] - base["mean_sfc_PM"]             # ug/m3
        self.area = base["cs_area"]

    def scale(self, nox):
        """Linear scaling factor for an annual NOx emission in kg."""
        return nox / self.reference_nox

    def ozone_burden(self, nox):
        """Change in the global ozone burden (kg)."""
        return self.scale(nox) * self.d_o3_mass.sum()

    def ozone_column(self, nox):
        """Area-weighted mean change in the total ozone column (DU)."""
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
        """Population-weighted changes: ozone in ppbv and PM2.5 in ug/m3."""
        return (self.population_weighted(self.surface_ozone(nox)) * 1e9,
                self.population_weighted(self.surface_pm(nox)))

    def sensitivity(self):
        """Responses per kg of NOx, used by impact.assess."""
        o3_ppb, pm = self.exposure(1.0)
        return {
            "ozone_kg": self.ozone_burden(1.0),
            "ozone_du": self.ozone_column(1.0),
            "ozone_ppb": o3_ppb,
            "pm_ugm3": pm,
        }
