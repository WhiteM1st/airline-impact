"""Health and climate impact functions and their monetary valuation."""

import numpy as np

from . import constants as c


def population_over_30():
    return c.WORLD_POPULATION * c.FRACTION_OVER_30


def pm25_to_morts(delta_pm):
    """Annual premature deaths from a change in population-weighted PM2.5 (ug/m3)."""
    beta = np.log(c.RR_PM25_PER_UGM3)
    return population_over_30() * c.MORTALITY_ALL_CAUSE_30 * np.expm1(beta * delta_pm)


def o3_to_morts(delta_o3):
    """Annual premature deaths from a change in population-weighted ozone (ppbv)."""
    beta = np.log(c.RR_O3_PER_10PPB) / 10.0
    return population_over_30() * c.MORTALITY_RESPIRATORY * np.expm1(beta * delta_o3)


def nox_to_co2e(nox):
    """kg CO2e (GWP100) for a NOx emission in kg on an NO2 mass basis."""
    return c.GWP100_NOX * nox


def deaths_to_usd(deaths, vsl=c.VSL_USD):
    return deaths * vsl


def co2e_to_usd(co2e_kg, scc=c.SCC_USD):
    return co2e_kg * 1e-3 * scc
