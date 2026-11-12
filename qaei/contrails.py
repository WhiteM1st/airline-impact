"""Contrail formation thermodynamics and conversion of energy forcing to CO2-equivalent."""

from pathlib import Path

import numpy as np

from . import constants as c


def p_sat_liquid(T):
    """Saturation vapour pressure over liquid water (Pa), T in K."""
    return 611.2 * np.exp((17.62 * T - 4812.9) / (T - 30.03))


def p_sat_ice(T):
    """Saturation vapour pressure over ice (Pa), T in K."""
    return 611.2 * np.exp((22.46 * T - 6134.9) / (T - 0.53))


def mixing_line(p, eta, ei_h2o=c.EI_H2O, lhv=c.LHV):
    """Gradient of the exhaust mixing line (Pa/K) at ambient pressure p (Pa)."""
    return ei_h2o * c.CP_AIR * p / (c.EPSILON * lhv * (1.0 - eta))


def estimate_critical_temperature(G, p_h2o):
    """Threshold temperature T_LC (K) for contrail formation.

    Uses the Gierens (2021) fit for the temperature T_LM at which the mixing
    line is tangent to the liquid saturation curve (valid for G <= 2 Pa/K),
    then follows the mixing line down to the ambient water partial pressure.
    """
    x = np.log(G - 0.053)
    T_lm = 226.69 + 9.43 * x + 0.720 * x ** 2
    return T_lm - (p_sat_liquid(T_lm) - p_h2o) / G


def sac_margin(T, p, rhi, eta):
    """Ambient temperature minus the threshold temperature (K).

    A negative value means the Schmidt-Appleman criterion is met.
    """
    G = mixing_line(p, eta)
    return T - estimate_critical_temperature(G, rhi * p_sat_ice(T))


def forms_and_persists(T, p, rhi, eta):
    """Whether a contrail forms (SAC) and whether it persists (ice supersaturation)."""
    return sac_margin(T, p, rhi, eta) < 0.0, rhi > 1.0


def load_contrail_ef(folder, data_name):
    """Daily contrail energy forcing (J per flight) for a year and the simulated route length (km)."""
    ef = []
    for month in range(1, 13):
        with np.load(Path(folder) / f"{data_name}_{month:02d}.npz") as z:
            ef.append(z["ef"])
            distance = float(z["distance_in_km"])
    return np.concatenate(ef), distance


def annual_energy_forcing(ef, data_distance, distance, flights):
    """Annual contrail energy forcing (J), scaling the mean forcing per km to our route.

    data_distance and distance are in km. The return leg is assumed to
    produce the same forcing as the outbound leg.
    """
    return ef.mean() / data_distance * distance * flights


def contrail_fractions(ef):
    """Fraction of flights with a net warming and a net cooling contrail."""
    return np.mean(ef > 0.0), np.mean(ef < 0.0)


def ef_to_co2e(energy_forcing):
    """Convert contrail energy forcing (J) to kg CO2e on a GWP100 basis.

    Follows Teoh et al. (2020): the forcing is scaled by the ERF/RF ratio and
    divided by the energy retained over 100 years per kg of CO2.
    """
    seconds = 365 * 24 * 3600
    return (np.asarray(energy_forcing) * c.CONTRAIL_ERF_RF
            / (c.AGWP100_CO2 * c.A_EARTH * seconds))
