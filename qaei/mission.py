"""Mission characterisation: standard atmosphere, cruise time and cruise fuel."""

import numpy as np

from . import constants as c


def isa(altitude):
    """ISA static temperature (K) and pressure (Pa) for altitudes up to 20 km."""
    h = np.asarray(altitude, dtype=float)
    T = c.T_SL - c.LAPSE * np.minimum(h, c.H_TROP)
    p = c.P_SL * (T / c.T_SL) ** (c.G0 / (c.LAPSE * c.R_AIR))
    above = np.maximum(h - c.H_TROP, 0.0)
    p = p * np.exp(-c.G0 * above / (c.R_AIR * T))
    return T, p


def speed_of_sound(T):
    return np.sqrt(c.GAMMA * c.R_AIR * T)


def great_circle_distance(origin, destination):
    """Great-circle distance (m) between two (lat, lon) pairs in degrees."""
    phi0, lam0 = np.radians(origin)
    phi1, lam1 = np.radians(destination)
    cos_sigma = (np.sin(phi0) * np.sin(phi1)
                 + np.cos(phi0) * np.cos(phi1) * np.cos(lam1 - lam0))
    return c.R_EARTH * np.arccos(np.clip(cos_sigma, -1.0, 1.0))


def cruise_mission(origin, destination, mach, altitude):
    """Distance (m) and flight time (s), treating the whole flight as cruise."""
    T, _ = isa(altitude)
    distance = great_circle_distance(origin, destination)
    return distance, distance / (mach * speed_of_sound(T))


def operating_empty_mass(aircraft):
    """OEW estimated as MTOW less the maximum payload and maximum fuel."""
    return aircraft.mtow - c.PAX_MASS * aircraft.seats - aircraft.fuel_capacity


def end_of_cruise_mass(aircraft, load_factor):
    """Aircraft mass at the end of cruise. Reserve fuel is not carried."""
    return operating_empty_mass(aircraft) + c.PAX_MASS * aircraft.seats * load_factor


def breguet_constant(L_over_D, eta, lhv=c.LHV):
    """Fractional mass loss per metre flown, g / (L/D * LHV * eta)."""
    return c.G0 / (L_over_D * lhv * eta)


def cruise_fuel(L_over_D, distance, mass_end, eta, lhv=c.LHV):
    """Fuel (kg) needed to cruise a given distance, from the Breguet range equation."""
    return mass_end * (np.exp(breguet_constant(L_over_D, eta, lhv) * distance) - 1.0)


def mass_along_track(s, distance, mass_end, breguet_c):
    """Aircraft mass (kg) after flying a distance s (m) of the cruise."""
    return mass_end * np.exp(breguet_c * (distance - np.asarray(s, dtype=float)))
