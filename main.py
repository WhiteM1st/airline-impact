"""Airline impact assessment beyond CO2.

Usage:
    python3 main.py path/to/data

where path/to/data holds the Emissions and GC_Output directories of the
QAEI coursework input data.
"""

import argparse
from pathlib import Path

from qaei import constants as c
from qaei import contrails
from qaei.airline import AIRLINES
from qaei.emissions import cruise_emissions
from qaei.gridding import calc_area, grid_mission
from qaei.mission import (breguet_constant, cruise_fuel, cruise_mission,
                          end_of_cruise_mass, isa)
from qaei.plotting import plot_fuelburn

AIRLINE = "legacy"
CRUISE_ALTITUDE = 11000.0   # m
ETA_OVERALL = 0.30


def fly_mission(airline, altitude=CRUISE_ALTITUDE, eta=ETA_OVERALL):
    """Cruise fuel burn and emissions for a single flight."""
    ac = airline.aircraft
    T, p = isa(altitude)
    distance, time = cruise_mission(airline.origin, airline.destination, ac.mach, altitude)
    mass_end = end_of_cruise_mass(ac, airline.load_factor)
    fuel = cruise_fuel(ac.lift_to_drag, distance, mass_end, eta)
    if fuel > ac.fuel_capacity:
        raise ValueError("cruise fuel exceeds the tank capacity")
    flight = cruise_emissions(airline.engine, ac.n_engines, fuel, time, ac.mach, T, p)
    flight.update(distance=distance, time=time, mass_end=mass_end,
                  breguet_c=breguet_constant(ac.lift_to_drag, eta))
    return flight


def annual_fuel_map(airline, flight):
    """Annual fuel burn per unit area (kg km-2) on the 1 x 1 degree grid."""
    out = grid_mission(airline.origin, airline.destination,
                       flight["mass_end"], flight["breguet_c"])
    back = grid_mission(airline.destination, airline.origin,
                        flight["mass_end"], flight["breguet_c"])
    annual = 0.5 * c.FLIGHTS_PER_YEAR * (out + back)
    return annual / (calc_area() * 1e-6)


def write_numerical(path, rows):
    """Write labelled results, one per line, as 'label = value unit'."""
    width = max(len(label) for label, _, _ in rows)
    with open(path, "w") as f:
        for label, value, unit in rows:
            f.write(f"{label:<{width}} = {value:.6e} {unit}\n")


def run_basic(data_dir, out_dir):
    airline = AIRLINES[AIRLINE]
    out_dir.mkdir(exist_ok=True)

    flight = fly_mission(airline)
    n = c.FLIGHTS_PER_YEAR
    rows = [
        ("Great-circle distance", flight["distance"] * 1e-3, "km"),
        ("Cruise fuel per flight", flight["fuel"], "kg"),
        ("Cruise NOx emissions index", flight["EI_NOx"], "g/kg"),
        ("Cruise nvPM number emissions index", flight["EI_nvPM_number"], "1/kg"),
        ("Annual fuel burn", n * flight["fuel"], "kg"),
        ("Annual CO2 emissions", n * flight["CO2"], "kg"),
        ("Annual NOx emissions", n * flight["NOx"], "kg"),
        ("Annual nvPM emissions", n * flight["nvPM_number"], "particles"),
    ]

    ef, ef_distance = contrails.load_contrail_ef(data_dir / "QAEI_Contrails", airline.data_name)
    ef_year = contrails.annual_energy_forcing(ef, ef_distance, flight["distance"] * 1e-3, n)
    warming, cooling = contrails.contrail_fractions(ef)
    rows += [
        ("Mean contrail energy forcing", ef.mean() / ef_distance, "J/km"),
        ("Climate impact of contrails", contrails.ef_to_co2e(ef_year) * 1e-3, "tCO2e"),
        ("Flights with net warming contrail", 100 * warming, "%"),
        ("Flights with net cooling contrail", 100 * cooling, "%"),
    ]
    write_numerical(out_dir / "numerical.dat", rows)
    plot_fuelburn(annual_fuel_map(airline, flight), out_dir / "Fuelburn.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path, help="directory holding Emissions and GC_Output")
    args = parser.parse_args()
    run_basic(args.data, Path("Results_Basic"))


if __name__ == "__main__":
    main()
