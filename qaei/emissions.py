"""Fuel-proportional emissions and Boeing Fuel Flow Method 2 for NOx and nvPM."""

import numpy as np

from . import constants as c
from .airline import engine_arrays

# Installation corrections applied to the databank fuel flows
# (idle, approach, climb-out, take-off)
INSTALLATION = np.array([1.100, 1.020, 1.013, 1.010])


def calc_LTO(ei_vec, fuel_flow_vec, n_engines=2, times=c.LTO_TIMES):
    """Fuel burn (kg) and emission (units of EI x kg) over one LTO cycle."""
    fuel = n_engines * np.asarray(fuel_flow_vec) * np.asarray(times)
    return fuel.sum(), (fuel * np.asarray(ei_vec)).sum()


def fixed_emissions(fuel):
    """CO2, H2O, SO2 and sulphate (as SO4) masses for a given fuel burn."""
    return {
        "CO2": c.EI_CO2 * fuel,
        "H2O": c.EI_H2O * fuel,
        "SO2": c.S_TO_SO2 * c.FSC * (64.0 / 32.0) * fuel,
        "SO4": (1.0 - c.S_TO_SO2) * c.FSC * (96.0 / 32.0) * fuel,
    }


def sea_level_fuel_flow(ff, mach, T, p):
    """Convert an in-flight fuel flow (kg/s per engine) to its sea-level equivalent."""
    theta = T / c.T_SL
    delta = p / c.P_SL
    return ff * theta ** 3.8 / delta * np.exp(0.2 * mach ** 2)


def _interp_loglog(x, xs, ys):
    """Piecewise-linear interpolation in log-log space, held constant outside the data.

    Falls back to linear interpolation if any ordinate is zero. Works on
    scalars or arrays of x.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if np.any(ys <= 0.0):
        return np.interp(x, xs, ys)
    return np.exp(np.interp(np.log(x), np.log(xs), np.log(ys)))


def NOx_EI(engine, mach, T, p, ff, q=0.0):
    """NOx emissions index (g/kg, NO2 basis) at cruise.

    ff is the in-flight fuel flow per engine (kg/s) and q the ambient
    specific humidity (kg/kg).
    """
    fuel_flow, ei_nox, _, _ = engine_arrays(engine)
    theta = T / c.T_SL
    delta = p / c.P_SL
    ei_sl = _interp_loglog(sea_level_fuel_flow(ff, mach, T, p),
                           fuel_flow * INSTALLATION, ei_nox)
    H = -19.0 * (q - 0.0063)
    return ei_sl * np.sqrt(delta ** 1.02 / theta ** 3.3) * np.exp(H)


def nvPM_EI(engine, mach, T, p, ff):
    """nvPM mass (mg/kg) and number (particles/kg) emissions indices at cruise.

    The databank values are interpolated at the sea-level equivalent fuel flow.
    No altitude correction is applied.
    """
    fuel_flow, _, ei_mass, ei_number = engine_arrays(engine)
    ff_sl = sea_level_fuel_flow(ff, mach, T, p)
    ref = fuel_flow * INSTALLATION
    return _interp_loglog(ff_sl, ref, ei_mass), _interp_loglog(ff_sl, ref, ei_number)


def nvPM_EI_MEEM(engine_sl, mach, T, p, ff, hydrogen_content=13.8):
    """nvPM mass (mg/kg) and number (particles/kg) EIs with MEEM2 (Ahrens et al., 2025).

    engine_sl holds the system-loss-corrected databank values (not the
    as-measured ones on the data card). The databank profile is interpolated
    at the sea-level-equivalent fuel flow and then taken to altitude with
    the MEEM pressure and temperature scaling, as implemented in pycontrails.
    """
    from pycontrails.models.emissions import nvpm

    ff_ref = engine_sl.fuel_flow    # idle, approach, climb-out, take-off
    mass = np.array(engine_sl.ei_nvpm_mass) * 1e-6     # mg/kg -> kg/kg
    number = np.array(engine_sl.ei_nvpm_number)
    args = dict(combustor=engine_sl.combustor, hydrogen_content=hydrogen_content,
                ff_7=ff_ref[0], ff_30=ff_ref[1], ff_85=ff_ref[2], ff_100=ff_ref[3])
    m_prof = nvpm.nvpm_mass_emission_profiles_meem(
        **args, nvpm_ei_m_7=mass[0], nvpm_ei_m_30=mass[1],
        nvpm_ei_m_85=mass[2], nvpm_ei_m_100=mass[3])
    n_prof = nvpm.nvpm_number_emission_profiles_meem(
        **args, nvpm_ei_n_7=number[0], nvpm_ei_n_30=number[1],
        nvpm_ei_n_85=number[2], nvpm_ei_n_100=number[3])
    tas = np.asarray(mach) * np.sqrt(c.GAMMA * c.R_AIR * np.asarray(T))
    ei_m, ei_n = nvpm.estimate_nvpm_meem(
        m_prof, n_prof, np.atleast_1d(np.asarray(ff, dtype=float)),
        np.atleast_1d(tas), np.atleast_1d(np.asarray(p, dtype=float)),
        np.atleast_1d(np.asarray(T, dtype=float)), ff_ref[0], ff_ref[3])
    return ei_m * 1e6, ei_n


def cruise_emissions(engine, n_engines, fuel, time, mach, T, p, q=0.0):
    """Emissions for one flight from the mean cruise fuel flow.

    Returns a dictionary of masses in kg, plus the nvPM particle count and
    the emissions indices used.
    """
    ff = fuel / time / n_engines
    ei_nox = NOx_EI(engine, mach, T, p, ff, q)
    ei_mass, ei_number = nvPM_EI(engine, mach, T, p, ff)
    out = fixed_emissions(fuel)
    out.update({
        "fuel": fuel,
        "NOx": ei_nox * 1e-3 * fuel,
        "nvPM_mass": ei_mass * 1e-6 * fuel,
        "nvPM_number": ei_number * fuel,
        "EI_NOx": ei_nox,
        "EI_nvPM_mass": ei_mass,
        "EI_nvPM_number": ei_number,
        "fuel_flow_per_engine": ff,
    })
    return out
