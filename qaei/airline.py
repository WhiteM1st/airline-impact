"""Aircraft, engine and airport parameters from the Tutorial 1 data cards."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Aircraft:
    name: str
    mtow: float            # kg
    fuel_capacity: float   # kg
    mach: float
    seats: int
    lift_to_drag: float
    wingspan: float        # m
    n_engines: int = 2


@dataclass(frozen=True)
class Engine:
    """ICAO databank values in idle, approach, climb-out and take-off order."""
    name: str
    fuel_flow: tuple       # kg/s per engine
    ei_nox: tuple          # g/kg
    ei_nvpm_mass: tuple    # mg/kg
    ei_nvpm_number: tuple  # particles/kg
    combustor: str = ""


@dataclass(frozen=True)
class Airline:
    name: str
    aircraft: Aircraft
    engine: Engine
    origin: tuple          # (lat, lon), degrees
    destination: tuple
    load_factor: float
    data_name: str         # key used in the QAEI input data


def _dms(deg, minutes, seconds, hemisphere):
    value = deg + minutes / 60.0 + seconds / 3600.0
    return -value if hemisphere in "SW" else value


AIRPORTS = {
    "STN": (_dms(51, 53, 6, "N"), _dms(0, 14, 6, "E")),
    "BER": (_dms(52, 22, 0, "N"), _dms(13, 30, 12, "E")),
    "LAX": (_dms(33, 56, 33, "N"), _dms(118, 24, 29, "W")),
    "JMK": (_dms(37, 26, 6, "N"), _dms(25, 20, 53, "E")),
    "LHR": (_dms(51, 28, 39, "N"), _dms(0, 27, 41, "W")),
    "BOS": (_dms(42, 21, 47, "N"), _dms(71, 0, 23, "W")),
}

B737_MAX8 = Aircraft("Boeing 737 MAX 8", 82.6e3, 20.7e3, 0.79, 178, 18.0, 35.92)
A321NEO = Aircraft("Airbus A321neo", 97.0e3, 26.3e3, 0.78, 206, 20.0, 35.80)
G650ER = Aircraft("Gulfstream G650ER", 47.0e3, 21.9e3, 0.88, 19, 17.0, 30.35)

LEAP_1B = Engine(
    "CFM LEAP-1B27",
    fuel_flow=(0.095, 0.273, 0.826, 1.014),
    ei_nox=(4.59, 11.59, 23.26, 55.26),
    ei_nvpm_mass=(0.2, 3.2, 0.0, 0.0),
    ei_nvpm_number=(2.00e13, 1.11e14, 2.62e10, 2.80e10),
)
BR725 = Engine(
    "Rolls-Royce BR725",
    fuel_flow=(0.085, 0.221, 0.650, 0.789),
    ei_nox=(3.38, 7.81, 13.32, 16.92),
    ei_nvpm_mass=(22.4, 20.8, 227.3, 216.7),
    ei_nvpm_number=(1.34e15, 1.09e15, 1.65e15, 1.13e15),
)
PW1100G = Engine(
    "Pratt & Whitney PW1130G-JM",
    fuel_flow=(0.099, 0.279, 0.839, 1.023),
    ei_nox=(5.74, 10.79, 22.01, 28.88),
    ei_nvpm_mass=(2.7, 0.4, 31.4, 37.7),
    ei_nvpm_number=(3.25e14, 4.07e13, 4.01e14, 3.12e14),
    combustor="TALON X, Block-D",
)

# MEEM2 uses the indices corrected for particle losses in the sampling line.
# The corrected values are in the ICAO v32 databank for the same engine.
# For UID 01P22PW165, use the EImass_SL and EInum_SL columns.
PW1100G_LOSS_CORRECTED = Engine(
    "Pratt & Whitney PW1130G-JM (loss corrected)",
    fuel_flow=PW1100G.fuel_flow,
    ei_nox=PW1100G.ei_nox,
    ei_nvpm_mass=(6.025, 0.8665, 38.71, 44.89),
    ei_nvpm_number=(4.507e15, 4.302e14, 1.380e15, 8.716e14),
    combustor="TALON X, Block-D",
)

AIRLINES = {
    "budget": Airline("Budget airline", B737_MAX8, LEAP_1B,
                      AIRPORTS["STN"], AIRPORTS["BER"], 0.99, "EUR"),
    "premium": Airline("Premium airline", G650ER, BR725,
                       AIRPORTS["LAX"], AIRPORTS["JMK"], 0.60, "LONG"),
    "legacy": Airline("Legacy airline", A321NEO, PW1100G,
                      AIRPORTS["LHR"], AIRPORTS["BOS"], 0.80, "ATLANTIC"),
}


def engine_arrays(engine):
    """Return fuel flow and the NOx, nvPM mass and nvPM number indices."""
    return (np.array(engine.fuel_flow), np.array(engine.ei_nox),
            np.array(engine.ei_nvpm_mass), np.array(engine.ei_nvpm_number))
