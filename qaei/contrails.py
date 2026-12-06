"""Schmidt-Appleman calculations and conversion of contrail energy forcing to CO2e."""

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
    """Return the exhaust mixing-line gradient (Pa/K) at pressure p (Pa)."""
    return ei_h2o * c.CP_AIR * p / (c.EPSILON * lhv * (1.0 - eta))


def estimate_critical_temperature(G, p_h2o):
    """Estimate the critical temperature T_LC (K) for contrail formation.

    Use the Gierens (2021) fit for T_LM, the temperature where the mixing
    line touches the liquid saturation curve. The fit applies for
    G <= 2 Pa/K. Follow the line down to the ambient water partial pressure.
    """
    x = np.log(G - 0.053)
    T_lm = 226.69 + 9.43 * x + 0.720 * x ** 2
    return T_lm - (p_sat_liquid(T_lm) - p_h2o) / G


def sac_margin(T, p, rhi, eta):
    """Subtract the formation threshold from the ambient temperature (K).

    A negative margin satisfies the Schmidt-Appleman criterion.
    """
    G = mixing_line(p, eta)
    return T - estimate_critical_temperature(G, rhi * p_sat_ice(T))


def forms_and_persists(T, p, rhi, eta):
    """Return separate flags for contrail formation and ice supersaturation."""
    return sac_margin(T, p, rhi, eta) < 0.0, rhi > 1.0


def load_contrail_ef(folder, data_name):
    """Read the daily forcing (J per flight) and simulated route length (km)."""
    ef = []
    for month in range(1, 13):
        with np.load(Path(folder) / f"{data_name}_{month:02d}.npz") as z:
            ef.append(z["ef"])
            distance = float(z["distance_in_km"])
    return np.concatenate(ef), distance


def annual_energy_forcing(ef, data_distance, distance, flights):
    """Scale the mean forcing per kilometre to the modelled annual distance.

    Both distance arguments are in km. Use the same forcing per kilometre
    in both directions, as specified in the coursework.
    """
    return ef.mean() / data_distance * distance * flights


def contrail_fractions(ef):
    """Return the fractions of flights with positive and negative net forcing."""
    return np.mean(ef > 0.0), np.mean(ef < 0.0)


def ef_to_co2e(energy_forcing):
    """Convert energy forcing (J) to kg CO2e on a 100-year basis.

    Apply the ERF/RF ratio and divide by the 100-year forcing integral per
    kg of CO2, expressed as energy over the Earth's surface.
    """
    seconds = 365 * 24 * 3600
    return (np.asarray(energy_forcing) * c.CONTRAIL_ERF_RF
            / (c.AGWP100_CO2 * c.A_EARTH * seconds))
