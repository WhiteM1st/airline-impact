"""Compare how individual modelling choices affect fuel and emissions.

Compare annual fuel, NOx and nvPM as the mission assumptions change.
Check the integration time step and the effect of nvPM sampling losses.

    python scripts/compare_methods.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import fly_mission  # noqa: E402
from qaei import constants as c  # noqa: E402
from qaei.advanced import Inputs, fly_year, phase_summary  # noqa: E402
from qaei.airline import AIRLINES, PW1100G  # noqa: E402
from qaei.emissions import NOx_EI, nvPM_EI, nvPM_EI_MEEM  # noqa: E402
from qaei.mission import isa  # noqa: E402
from qaei.performance import FT, Profile, PSAircraft  # noqa: E402


def totals(label, annual, cruise):
    fuel, nox, nvpm = (float(np.squeeze(annual[key])) for key in ("fuel", "NOx", "nvPM_number"))
    print(f"{label:<44} {fuel / 1e6:8.3f} {cruise / 1e6:10.3f} "
          f"{nox / 1e3:8.1f} {nvpm / 1e21:8.2f}")


def cruise_fuel(legs, flights):
    return sum(phase_summary(leg)["cruise"][1] for leg in legs.values()) * flights / len(legs)


def print_time_step_check(airline, nominal):
    """Repeat the same mission at coarser and finer integration steps."""
    print("\nTime-step check, nominal airborne mission above 3,000 ft")
    print(f"{'step (s)':>8} {'fuel (kt)':>12} {'NOx (t)':>12} {'nvPM (1e21)':>14}")
    tests = {20: nominal}
    for step in (10, 40):
        _, tests[step] = fly_year(airline, prof=Profile(dt=step))
    keys = ("fuel", "NOx", "nvPM_number")
    for step, annual in sorted(tests.items()):
        fuel, nox, nvpm = (float(np.squeeze(annual[key])) for key in keys)
        print(f"{step:8d} {fuel / 1e6:12.4f} {nox / 1e3:12.4f} {nvpm / 1e21:14.4f}")
    change = [max(abs(float(np.squeeze(annual[key] / nominal[key])) - 1)
                  for annual in tests.values()) * 100 for key in keys]
    print(f"Maximum change from 20 s: fuel {change[0]:.3f}%, "
          f"NOx {change[1]:.3f}%, nvPM {change[2]:.3f}%")


def main():
    airline = AIRLINES["legacy"]
    n = c.FLIGHTS_PER_YEAR
    print(f"{'case':<44} {'fuel kt':>8} {'cruise kt':>10} {'NOx t':>8} {'nvPM e21':>8}")

    f = fly_mission(airline)
    basic = {key: n * f[key] for key in ("fuel", "NOx", "nvPM_number")}
    totals("basic (Breguet, L/D 20, eta 0.30, 11 km)", basic, basic["fuel"])

    legs, nominal = fly_year(airline, prof=Profile(dt=20))
    totals("advanced, nominal", nominal, cruise_fuel(legs, n))
    cases = {
        "advanced, no wind": Inputs(wind_east=0.0, wind_west=0.0),
        "advanced, symmetric winds (+/-15 m/s)": Inputs(wind_east=15.0, wind_west=15.0),
        "advanced, basic OEW at nominal winds": Inputs(oew=50.1e3),
        "advanced, no wind, no reserve beyond 5%": Inputs(wind_east=0.0, wind_west=0.0,
                                                           reserve_minutes=0.0),
        "advanced, no wind, basic OEW (50.1 t)": Inputs(wind_east=0.0, wind_west=0.0,
                                                         oew=50.1e3),
    }
    for label, inputs in cases.items():
        case_legs, annual = fly_year(airline, inputs)
        totals(label, annual, cruise_fuel(case_legs, n))

    # Keep the trajectory fixed while changing the nvPM calculation.
    print("\nnvPM number EI on the nominal trajectory (fuel-weighted mean, 1/kg)")
    for name, fn in [
        ("BFFM2-style, data card values (basic)", lambda m, T, p, ff: nvPM_EI(PW1100G, m, T, p, ff)[1]),
        ("MEEM, data card (not loss corrected)", lambda m, T, p, ff: nvPM_EI_MEEM(PW1100G, m, T, p, ff)[1]),
        ("MEEM, loss corrected (advanced)", None),
    ]:
        num = den = 0.0
        for leg_d in legs.values():
            leg, em = leg_d["leg"], leg_d["em"]
            fuel = em["fuel"][0]
            if fn is None:
                ei = em["EI_nvPM_number"][0]
            else:
                used = leg["dt"][0] > 0
                ff_e = np.where(used, leg["ff"][0] / 2, PW1100G.fuel_flow[0])
                ei = np.asarray(fn(leg["mach"][0], leg["T"][0], leg["p"][0], ff_e))
            num += (ei * fuel).sum()
            den += fuel.sum()
        print(f"  {name:<40} {num / den:.3e}")

    # Share of fuel burned in each altitude band.
    print("\nShare of annual fuel by altitude band (nominal)")
    fuel = np.concatenate([d["em"]["fuel"][0] for d in legs.values()])
    alt = np.concatenate([d["alt"][0] for d in legs.values()])
    for lo, hi in [(0, 8000), (8000, 10000), (10000, 10500), (10500, 11000), (11000, 13000)]:
        sel = (alt >= lo) & (alt < hi)
        print(f"  {lo / 1e3:4.1f}-{hi / 1e3:4.1f} km  {100 * fuel[sel].sum() / fuel.sum():5.1f} %")

    # Evaluate L/D and efficiency at a representative cruise point.
    ac = PSAircraft()
    T, p = isa(np.array([35000 * FT]))
    cl, cd = ac.drag(np.array([75e3]), np.array([0.78]), T, p, 0.0)
    ff, _ = ac.fuel_flow(np.array([75e3]), np.array([0.78]), T, p, np.zeros(1), np.zeros(1),
                         np.array([35000 * FT]))
    tas = 0.78 * np.sqrt(1.4 * 287.05 * T)
    eta = (75e3 * c.G0 * cd / cl * tas) / (ff * 43.13e6)
    print(f"\nPS at FL350, M0.78, 75 t: L/D = {(cl / cd)[0]:.2f}, overall efficiency = {eta[0]:.3f}")
    print(f"basic NOx EI at 11 km: {f['EI_NOx']:.2f} g/kg; BFFM2 at FL350 with the same fuel flow: "
          f"{float(NOx_EI(PW1100G, 0.78, T[0], p[0], f['fuel_flow_per_engine'])):.2f} g/kg")
    print_time_step_check(airline, nominal)


if __name__ == "__main__":
    main()
