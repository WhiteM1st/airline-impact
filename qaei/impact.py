"""Estimate annual premature deaths, CO2e and their social costs."""

import numpy as np

from . import constants as c
from .contrails import ef_to_co2e


def population_over_30():
    return c.WORLD_POPULATION * c.FRACTION_OVER_30


def pm25_to_morts(delta_pm, rr=c.RR_PM25_PER_UGM3):
    """Apply the PM2.5 health slope to population-weighted exposure (ug/m3)."""
    beta = np.log(rr)
    return population_over_30() * c.MORTALITY_ALL_CAUSE_30 * np.expm1(beta * delta_pm)


def o3_to_morts(delta_o3, rr=c.RR_O3_PER_10PPB):
    """Apply the ozone health slope to population-weighted exposure (ppbv)."""
    beta = np.log(rr) / 10.0
    return population_over_30() * c.MORTALITY_RESPIRATORY * np.expm1(beta * delta_o3)


def gridded_mortality(response, nox):
    """Apply the same health slopes by cell, using the same total population."""
    ozone = o3_to_morts(response.surface_ozone(nox) * 1e9)
    pm = pm25_to_morts(response.surface_pm(nox))
    return response.population_weighted(ozone), response.population_weighted(pm)


def so2_to_morts(so2):
    """Estimate sulphate-related premature deaths from annual SO2 (kg/yr)."""
    return c.DEATHS_PER_KG_SO2 * so2


def nox_to_co2e(nox, gwp=c.GWP100_NOX):
    """Convert NOx (kg as NO2) to kg CO2e using GWP100."""
    return gwp * nox


def deaths_to_usd(deaths, vsl=c.VSL_USD):
    return deaths * vsl


def co2e_to_usd(co2e_kg, scc=c.SCC_USD):
    return co2e_kg * 1e-3 * scc


def assess(annual, sensitivity, contrail_ef, p=None):
    """Estimate the annual climate and air quality costs of the route.

    annual gives emissions in kg and the nvPM particle count. sensitivity
    gives the atmospheric response per kg of NOx. contrail_ef is the
    annual contrail energy forcing in J. Pass parameter overrides as p for
    uncertainty runs. Each input can be a scalar or an array of samples.
    """
    p = p or {}
    nox = annual["NOx"]
    f_o3 = p.get("response_o3", 1.0)
    f_pm = p.get("response_pm", 1.0)
    scc = p.get("scc", c.SCC_USD)
    vsl = p.get("vsl", c.VSL_USD)

    out = {
        "ozone_burden": nox * sensitivity["ozone_kg"] * f_o3,
        "ozone_column": nox * sensitivity["ozone_du"] * f_o3,
        "sfc_ozone": nox * sensitivity["ozone_ppb"] * f_o3,
        "sfc_pm": nox * sensitivity["pm_ugm3"] * f_pm,
    }
    out["deaths_o3"] = o3_to_morts(out["sfc_ozone"], p.get("rr_o3", c.RR_O3_PER_10PPB))
    out["deaths_pm"] = pm25_to_morts(out["sfc_pm"], p.get("rr_pm", c.RR_PM25_PER_UGM3))
    out["co2e_co2"] = annual["CO2"] * 1.0
    out["co2e_nox"] = nox_to_co2e(nox, p.get("gwp_nox", c.GWP100_NOX))
    out["co2e_contrail"] = ef_to_co2e(contrail_ef)

    out["usd_co2"] = co2e_to_usd(out["co2e_co2"], scc)
    out["usd_nox"] = co2e_to_usd(out["co2e_nox"], scc)
    out["usd_contrail"] = co2e_to_usd(out["co2e_contrail"], scc)
    out["usd_o3"] = deaths_to_usd(out["deaths_o3"], vsl)
    out["usd_pm"] = deaths_to_usd(out["deaths_pm"], vsl)
    out["usd_climate"] = out["usd_co2"] + out["usd_nox"] + out["usd_contrail"]
    out["usd_air_quality"] = out["usd_o3"] + out["usd_pm"]
    out["usd_total"] = out["usd_climate"] + out["usd_air_quality"]

    # Keep literature-based sulphate and soot effects separate for the SAF comparison.
    so2 = annual.get("SO2", 0.0)
    soot = annual.get("nvPM_mass", 0.0)
    out["deaths_so2"] = so2_to_morts(so2) * p.get("so2_health", 1.0)
    out["co2e_so2"] = c.GWP100_SO2 * so2 * p.get("so2_climate", 1.0)
    out["co2e_soot"] = c.GWP100_SOOT * soot
    out["usd_so2_health"] = deaths_to_usd(out["deaths_so2"], vsl)
    out["usd_so2_climate"] = co2e_to_usd(out["co2e_so2"], scc)
    out["usd_soot_climate"] = co2e_to_usd(out["co2e_soot"], scc)
    return out


def available_seat_km(seats, distance_km, flights):
    return seats * distance_km * flights


def gbp_per_ask(usd, ask):
    return usd * c.GBP_PER_USD / ask
