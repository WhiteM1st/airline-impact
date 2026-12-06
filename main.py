"""Airline impact assessment beyond CO2.

Run from the repository root with:

    python3 main.py path/to/data [--samples N]

Pass the directory containing Emissions, GC_Output and QAEI_Contrails.
The script writes the basic runs to Results_Basic/ and repeats the
assessment with advanced emissions in Results_Advanced/.
"""

import argparse
from calendar import month_abbr
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from qaei import constants as c
from qaei.advanced import (GROUPS, Inputs, annual_fuel_grid, compare_nox_resolution,
                           fly_year, nox_vertical_summary, phase_summary, sample_inputs,
                           sampled_emissions)
from qaei.airline import AIRLINES
from qaei.assessment import (Contrails, compare_saf, result_rows, saf_emissions,
                             saf_health_sensitivity_rows, saf_rows, scenario, write_numerical)
from qaei.composition import Response, level_28_pressure_edges, nox_by_layer, nox_in_emissions_file
from qaei.emissions import cruise_emissions, fixed_emissions
from qaei.gridding import calc_area, grid_mission
from qaei.impact import gridded_mortality
from qaei.mission import (breguet_constant, cruise_fuel, cruise_mission,
                          end_of_cruise_mass, isa)
from qaei.plotting import plot_cubed_sphere, plot_fuelburn

AIRLINE = "legacy"
CRUISE_ALTITUDE = 11000.0   # m
ETA_OVERALL = 0.30
MC_SAMPLES = 2048


def fly_mission(airline, altitude=CRUISE_ALTITUDE, eta=ETA_OVERALL):
    """Estimate fuel burn and emissions for one cruise-only leg."""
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
    """Sum fuel from both directions and divide by cell area (kg/km2 per year)."""
    out = grid_mission(airline.origin, airline.destination,
                       flight["mass_end"], flight["breguet_c"])
    back = grid_mission(airline.destination, airline.origin,
                        flight["mass_end"], flight["breguet_c"])
    annual = 0.5 * c.FLIGHTS_PER_YEAR * (out + back)
    return annual / (calc_area() * 1e-6)


def contrail_rows(con, distance_km):
    annual = [
        ("Mean contrail energy forcing per flight-km", con.per_km, "J/km"),
        ("Annual contrail energy forcing", con.annual(distance_km, c.FLIGHTS_PER_YEAR), "J"),
        ("Flights with net warming contrail", 100 * con.warming, "%"),
        ("Flights with net cooling contrail", 100 * con.cooling, "%"),
        ("Flights with zero net contrail forcing", 100 * (1 - con.warming - con.cooling), "%"),
    ]
    monthly = [(f"{month_abbr[month]} mean forcing per flight-km", value * 1e-9, "GJ/km")
               for month, value in enumerate(con.monthly_per_km, 1)]
    omitted = [(f"Mean forcing without {month_abbr[month]}", value * 1e-9, "GJ/km")
               for month, value in enumerate(con.forcing_without_each_month(), 1)]
    return annual + monthly + omitted


def gridded_mortality_rows(response, cases):
    """Compare the order of averaging and applying the health functions."""
    rows = []
    for label, nox, impact in cases:
        ozone, pm = gridded_mortality(response, nox)
        mean_first = impact["deaths_o3"] + impact["deaths_pm"]
        rows += [
            (f"{label}: grid-cell ozone deaths", ozone, "deaths/yr"),
            (f"{label}: grid-cell PM2.5 deaths", pm, "deaths/yr"),
            (f"{label}: grid-cell minus mean-exposure deaths", ozone + pm - mean_first, "deaths/yr"),
        ]
    return rows


def valuation_rows(annual, sens, ef, fuel_paid):
    """Revalue the same health impacts under alternative common VSLs."""
    rows = [("Central value of a statistical life", c.VSL_USD, "USD2024")]
    for amount in (3.0, 5.0, 17.1):
        params = {"vsl": amount * 1e6}
        bau = scenario(annual, sens, ef, fuel_paid, p=params)
        saf = scenario(saf_emissions(annual), sens, ef, fuel_paid, p=params,
                       fuel_price=c.JET_FUEL_USD_PER_KG * c.SAF_PRICE_FACTOR)
        delta = compare_saf(bau, saf, c.SAF_CONTRAIL_FACTOR, fuel_paid)
        rows.extend([
            (f"BAU environmental cost at USD {amount:g}m VSL", bau["usd_total"], "USD2024/yr"),
            (f"SAF net benefit at USD {amount:g}m VSL", delta["net"], "USD2024/yr"),
        ])
    return rows


def nox_height_rows(legs, path):
    layer_mass = {level: mass for level, mass in nox_by_layer(path).items() if mass > 0}
    rows = [(f"Reference NOx at GEOS-Chem layer {level}", mass, "kg/yr")
            for level, mass in layer_mass.items()]
    if set(layer_mass) != {28}:
        return rows

    bottom, top = level_28_pressure_edges()
    height, (below, within, above) = nox_vertical_summary(legs, bottom, top)
    rows += [
        ("Reference NOx layer 28 bottom pressure at ISA sea level", bottom / 100, "hPa"),
        ("Reference NOx layer 28 top pressure at ISA sea level", top / 100, "hPa"),
        ("NOx-weighted mean altitude above 3000 ft", height / 1000, "km"),
        ("Modelled airborne NOx below layer 28", 100 * below, "%"),
        ("Modelled airborne NOx within layer 28", 100 * within, "%"),
        ("Modelled airborne NOx above layer 28", 100 * above, "%"),
    ]
    return rows


def maps(out_dir, response, nox, fuel_density):
    plot_fuelburn(fuel_density, out_dir / "Fuelburn.png")
    plot_cubed_sphere(response.grid, response.surface_ozone(nox) * 1e12, out_dir / "Ozone.png",
                      "Change in annual mean surface ozone, pptv")
    plot_cubed_sphere(response.grid, response.surface_pm(nox) * 1e3, out_dir / "PM.png",
                      "Change in annual mean surface PM$_{2.5}$, ng m$^{-3}$")


def run_basic(data_dir, out_dir):
    airline = AIRLINES[AIRLINE]
    out_dir.mkdir(exist_ok=True)
    n = c.FLIGHTS_PER_YEAR
    seats = airline.aircraft.seats

    flight = fly_mission(airline)
    distance_km = flight["distance"] * 1e-3
    annual = {k: n * flight[k] for k in ("fuel", "CO2", "NOx", "nvPM_number", "nvPM_mass", "SO2")}

    response = Response(data_dir, airline.data_name)
    sens = response.sensitivity()
    con = Contrails(data_dir, airline.data_name)
    ef_year = con.annual(distance_km, n)

    bau = scenario(annual, sens, ef_year, annual["fuel"])
    saf_annual = saf_emissions(annual)
    saf_price = c.JET_FUEL_USD_PER_KG * c.SAF_PRICE_FACTOR
    saf = scenario(saf_annual, sens, ef_year, annual["fuel"], fuel_price=saf_price)
    delta = compare_saf(bau, saf, c.SAF_CONTRAIL_FACTOR, annual["fuel"])

    file_nox = nox_in_emissions_file(data_dir / "Emissions" / f"{airline.data_name}.nc")
    sections = [
        (f"{airline.name}: {airline.aircraft.name}, {airline.engine.name} x2, LHR-BOS, "
         f"load factor {airline.load_factor:.0%}. Basic methods.", [
            ("Great-circle distance", distance_km, "km"),
            ("Flights per year (one return trip a day)", n, "flights"),
            ("Cruise fuel per flight", flight["fuel"], "kg"),
            ("Cruise time per flight", flight["time"] / 3600, "h"),
            ("Cruise NOx emissions index", flight["EI_NOx"], "g/kg"),
            ("Cruise nvPM number emissions index", flight["EI_nvPM_number"], "1/kg"),
            ("Cruise nvPM mass emissions index", flight["EI_nvPM_mass"], "mg/kg"),
            ("NOx in the GEOS-Chem route run (as stated)", c.NOX_REFERENCE, "kg/yr"),
            ("NOx in the route emissions file (integrated)", file_nox, "kg/yr"),
        ]),
        ("Business as usual (conventional jet fuel)",
         result_rows("", annual, bau, seats, distance_km, n)),
        ("Contrails (pre-computed pyContrails runs, 2019 weather)",
         contrail_rows(con, distance_km)),
        ("SAF scenario: sulphur-free, 50% fewer particles, 5% less NOx, twice the fuel price",
         result_rows("SAF: ", saf_annual, saf, seats, distance_km, n)),
        ("SAF versus business as usual", saf_rows(delta)),
        ("Health sensitivity, apply risk before averaging C48 cells",
         gridded_mortality_rows(response, [("BAU", annual["NOx"], bau),
                                          ("SAF", saf_annual["NOx"], saf)])),
        ("Sensitivity of SAF economics to the NOx-related health gain",
         saf_health_sensitivity_rows(bau, saf, delta)),
        ("Valuation sensitivity (basic mission, only VSL changed)",
         valuation_rows(annual, sens, ef_year, annual["fuel"])),
    ]
    write_numerical(out_dir / "numerical.dat", sections)
    maps(out_dir, response, annual["NOx"], annual_fuel_map(airline, flight))
    return {"annual": annual, "bau": bau, "saf": saf, "delta": delta, "flight": flight}


def run_advanced(data_dir, out_dir, n_samples=MC_SAMPLES, seed=2026):
    airline = AIRLINES[AIRLINE]
    out_dir.mkdir(exist_ok=True)
    n = c.FLIGHTS_PER_YEAR
    seats = airline.aircraft.seats

    legs, annual = fly_year(airline, Inputs())
    annual = {k: float(np.squeeze(v)) for k, v in annual.items()}
    distance_km = legs["out"]["leg"]["distance"] * 1e-3
    fuel_paid = annual["fuel"] + annual["lto_fuel"]

    response = Response(data_dir, airline.data_name)
    sens = response.sensitivity()
    con = Contrails(data_dir, airline.data_name)
    ef_year = con.annual(distance_km, n)

    bau = scenario(annual, sens, ef_year, fuel_paid)
    saf_annual = saf_emissions(annual)
    saf_price = c.JET_FUEL_USD_PER_KG * c.SAF_PRICE_FACTOR
    saf = scenario(saf_annual, sens, ef_year, fuel_paid, fuel_price=saf_price)
    delta = compare_saf(bau, saf, c.SAF_CONTRAIL_FACTOR, fuel_paid)

    flight_rows = []
    for key, name in (("out", "LHR-BOS"), ("back", "BOS-LHR")):
        leg = legs[key]["leg"]
        em = legs[key]["em"]
        fuel = em["fuel"][0].sum()
        flight_rows += [
            (f"{name} start mass at 3000 ft", leg["start_mass"][0], "kg"),
            (f"{name} reserve fuel carried", leg["reserve"][0], "kg"),
            (f"{name} time above 3000 ft", leg["dt"][0].sum() / 3600, "h"),
            (f"{name} fuel above 3000 ft", fuel, "kg"),
            (f"{name} NOx emissions index (mean)", em["NOx"][0].sum() / fuel * 1e3, "g/kg"),
            (f"{name} nvPM number emissions index (mean)", em["nvPM_number"][0].sum() / fuel, "1/kg"),
        ]
        for phase, (t, f, nox) in phase_summary(legs[key]).items():
            flight_rows += [(f"{name} {phase} time", t / 60, "min"),
                            (f"{name} {phase} fuel", f, "kg"),
                            (f"{name} {phase} NOx (NO2 basis)", nox, "kg")]
    flight_rows += [
        ("Annual LTO fuel (fuel bill only)", annual["lto_fuel"], "kg"),
        ("Annual LTO NOx (not in totals)", annual["lto_nox"], "kg"),
    ]

    cruise = compare_nox_resolution(legs, airline, cruise_only=True)
    airborne = compare_nox_resolution(legs, airline)
    cruise.update(fixed_emissions(cruise["fuel"]))
    cruise_bau = scenario(cruise, sens, ef_year, cruise["fuel"])
    cruise_saf = scenario(saf_emissions(cruise), sens, ef_year, cruise["fuel"], fuel_price=saf_price)
    cruise_delta = compare_saf(cruise_bau, cruise_saf, c.SAF_CONTRAIL_FACTOR, cruise["fuel"])
    diagnostic_rows = [
        ("Annual cruise-only NOx, stepwise (NO2 basis)", cruise["NOx"], "kg"),
        ("Annual cruise-only NOx, per-leg mean state (NO2 basis)", cruise["NOx_mean_state"], "kg"),
        ("Annual airborne NOx, stepwise (NO2 basis)", airborne["NOx"], "kg"),
        ("Annual airborne NOx, per-leg mean state (NO2 basis)", airborne["NOx_mean_state"], "kg"),
    ]

    mc_rows, mc = monte_carlo(airline, sens, con, distance_km, n_samples, seed)

    sections = [
        (f"{airline.name}: advanced emissions method (Poll-Schumann trajectory, "
         "BFFM2 per time step, MEEM nvPM)", [
            ("Great-circle distance", distance_km, "km"),
            ("Flights per year (one return trip a day)", n, "flights"),
        ] + flight_rows),
        ("Business as usual (conventional jet fuel), cruise only",
         result_rows("", cruise, cruise_bau, seats, distance_km, n)),
        ("Business as usual (conventional jet fuel), airborne above 3000 ft",
         result_rows("", annual, bau, seats, distance_km, n)),
        ("NOx resolution check on the same BAU trajectory", diagnostic_rows),
        ("NOx release height compared with the GEOS-Chem reference input",
         nox_height_rows(legs, data_dir / "Emissions" / f"{airline.data_name}.nc")),
        ("Contrails (pre-computed pyContrails runs, 2019 weather)",
         contrail_rows(con, distance_km)),
        ("SAF scenario: sulphur-free, 50% fewer particles, 5% less NOx, twice the fuel price",
         result_rows("SAF: ", saf_annual, saf, seats, distance_km, n)),
        ("SAF versus business as usual, including climb and descent", saf_rows(delta)),
        ("SAF versus business as usual, cruise only", saf_rows(cruise_delta)),
        ("Health sensitivity, apply risk before averaging C48 cells (airborne)",
         gridded_mortality_rows(response, [("BAU", annual["NOx"], bau),
                                          ("SAF", saf_annual["NOx"], saf)])),
        ("Sensitivity of SAF economics to the NOx-related health gain (airborne)",
         saf_health_sensitivity_rows(bau, saf, delta)),
        ("Valuation sensitivity (airborne, only VSL changed)",
         valuation_rows(annual, sens, ef_year, fuel_paid)),
        (f"Monte Carlo uncertainty ({n_samples} samples): mean, 5th, 50th, 95th percentiles",
         mc_rows),
    ]
    write_numerical(out_dir / "numerical.dat", sections)

    grid = annual_fuel_grid(legs)
    save_fuel_grid(grid, out_dir / "Fuelburn_3d.nc")
    maps(out_dir, response, annual["NOx"], grid.sum(axis=0) / (calc_area() * 1e-6))
    from qaei.plotting import plot_profile, plot_uncertainty
    plot_profile(legs, out_dir / "Profile.png")
    plot_uncertainty(mc, out_dir / "Uncertainty.png")
    return {"annual": annual, "bau": bau, "saf": saf, "delta": delta, "mc": mc, "legs": legs}


def monte_carlo(airline, sens, con, distance_km, n_samples, seed):
    """Draw uncertain inputs once per sample and use that draw for both fuels."""
    rng = np.random.default_rng(seed)
    em_inputs, p = sample_inputs(n_samples, rng)
    annual = sampled_emissions(airline, em_inputs, n_samples)
    n = c.FLIGHTS_PER_YEAR
    def run(params, ann):
        fuel_paid = ann["fuel"] + ann["lto_fuel"]
        ef = con.annual(distance_km, n, params.get("contrail_warm", 1.0),
                        params.get("contrail_cool", 1.0))
        price = params.get("fuel_price", c.JET_FUEL_USD_PER_KG)
        bau = scenario(ann, sens, ef, fuel_paid, params, price)
        saf = scenario(saf_emissions(ann), sens, ef, fuel_paid, params, price * c.SAF_PRICE_FACTOR)
        delta = compare_saf(bau, saf, params.get("saf_contrail", c.SAF_CONTRAIL_FACTOR),
                            fuel_paid, price)
        return bau, delta

    bau, delta = run(p, annual)
    climate = (bau["co2e_co2"] + bau["co2e_nox"] + bau["co2e_contrail"]) * 1e-3
    deaths = bau["deaths_o3"] + bau["deaths_pm"]
    mc = {"fuel": annual["fuel"], "NOx": annual["NOx"], "nvPM": annual["nvPM_number"],
          "deaths": deaths, "climate": climate, "cost": bau["usd_total"],
          "saf_net": delta["net"], "saf_env": delta["environment"]}

    # Vary one group at a time around median mission totals and central impact inputs.
    nominal_annual = {k: np.full(n_samples, np.median(v)) for k, v in annual.items()}
    variances = {"BAU cost": {}, "SAF net benefit": {}}
    for group, keys in GROUPS.items():
        if keys:
            b, d = run({k: p[k] for k in keys}, nominal_annual)
        else:
            b, d = run({}, annual)
        variances["BAU cost"][group] = np.var(b["usd_total"])
        variances["SAF net benefit"][group] = np.var(d["net"])

    def stats(label, x, unit):
        q = np.percentile(x, [5, 50, 95])
        return [(f"{label} (mean)", np.mean(x), unit), (f"{label} (5th)", q[0], unit),
                (f"{label} (50th)", q[1], unit), (f"{label} (95th)", q[2], unit)]

    rows = []
    rows += stats("Annual fuel burn above 3000 ft", mc["fuel"], "kg")
    rows += stats("Annual NOx emissions", mc["NOx"], "kg")
    rows += stats("Annual nvPM emissions (number)", mc["nvPM"], "particles")
    rows += stats("Ozone + PM2.5 mortalities", deaths, "deaths/yr")
    rows += stats("Climate impact (CO2 + NOx + contrails)", climate, "tCO2e")
    rows += stats("Climate impact of contrails", bau["co2e_contrail"] * 1e-3, "tCO2e")
    rows += stats("Total environmental cost", bau["usd_total"], "USD2024/yr")
    rows += stats("SAF total environmental benefit", delta["environment"], "USD2024/yr")
    rows += stats("SAF net benefit", delta["net"], "USD2024/yr")
    rows += stats("SAF price premium at break-even", 100 * delta["breakeven_premium"], "%")
    successes = np.count_nonzero(delta["net"] > 0)
    ci = binomtest(successes, n_samples).proportion_ci(method="exact")
    rows += [("SAF draws with positive net benefit", successes, "draws"),
             ("Probability that SAF pays for itself", 100 * successes / n_samples, "%"),
             ("SAF probability Monte Carlo 95% lower bound", 100 * ci.low, "%"),
             ("SAF probability Monte Carlo 95% upper bound", 100 * ci.high, "%"),
             ("Probability that contrails cool on balance",
              100 * np.mean(bau["co2e_contrail"] < 0), "%")]
    mc["shares"] = {}
    for (label, groups), outcome in zip(variances.items(), (mc["cost"], mc["saf_net"])):
        oat_total = sum(groups.values())
        joint = np.var(outcome)
        mc["shares"][label] = {group: v / oat_total if oat_total else 0.0
                               for group, v in groups.items()}
        for group, v in groups.items():
            rows += [(f"{label} OAT share: {group}", 100 * mc["shares"][label][group], "%"),
                     (f"{label} OAT/joint variance: {group}", 100 * v / joint if joint else 0.0, "%")]
    return rows, mc


def save_fuel_grid(grid, path):
    """Write annual fuel burn (kg) to compressed NetCDF on the 1 x 1 degree x 100 m grid."""
    import xarray as xr
    from qaei.gridding import LAT_EDGES, LEVEL_DEPTH, LON_EDGES
    ds = xr.Dataset(
        {"fuel_burn": (("altitude", "lat", "lon"), grid.astype(np.float32),
                       {"units": "kg/yr", "long_name": "annual fuel burn"})},
        coords={"altitude": (np.arange(grid.shape[0]) + 0.5) * LEVEL_DEPTH,
                "lat": 0.5 * (LAT_EDGES[1:] + LAT_EDGES[:-1]),
                "lon": 0.5 * (LON_EDGES[1:] + LON_EDGES[:-1])})
    ds["altitude"].attrs["units"] = "m"
    ds.to_netcdf(path, encoding={"fuel_burn": {"zlib": True, "complevel": 4}})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path,
                        help="directory holding Emissions, GC_Output and QAEI_Contrails")
    parser.add_argument("--samples", type=int, default=MC_SAMPLES,
                        help=f"Monte Carlo samples for the advanced run (default {MC_SAMPLES})")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be at least 1")
    run_basic(args.data, Path("Results_Basic"))
    run_advanced(args.data, Path("Results_Advanced"), args.samples)


if __name__ == "__main__":
    main()
