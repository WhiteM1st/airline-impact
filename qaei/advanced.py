"""Set 1 estimates emissions along a time-stepped flight profile.

Poll-Schumann supplies the aircraft performance. BFFM2 and MEEM2 give
NOx and nvPM at each step. The nominal run also produces a fuel grid.
"""

from dataclasses import dataclass, field

import numpy as np

from . import constants as c
from .airline import PW1100G, PW1100G_LOSS_CORRECTED, engine_arrays
from .emissions import NOx_EI, calc_LTO, fixed_emissions, nvPM_EI_MEEM
from .gridding import LEVEL_DEPTH, track_points
from .mission import isa
from .performance import CRUISE, PSAircraft, Profile, plan_flight

MINUTES = 60.0


@dataclass
class Inputs:
    """Flight inputs for a single case or arrays of Monte Carlo samples."""
    fuel_factor: object = 1.0           # Poll-Schumann fuel-flow multiplier
    oew: object = None                  # kg, default from the Poll-Schumann database
    pax_mass: object = c.PAX_MASS       # kg per passenger with bags
    reserve_minutes: object = 75.0      # minutes for final reserve and alternate
    wind_east: object = 21.0            # m/s tailwind on BOS-LHR (Williams, 2016)
    wind_west: object = 10.0            # m/s headwind on LHR-BOS
    nox_factor: object = 1.0            # BFFM2 NOx multiplier
    nvpm_factor: object = 1.0           # MEEM2 nvPM multiplier
    extra: dict = field(default_factory=dict)


def lto_split(engine=PW1100G, n_engines=2):
    """Return total LTO fuel and NOx, then fuel for approach and taxi-in.

    The calculation uses the databank's fuel flows and the Tutorial 1 mode
    durations. All three values are in kg.
    """
    ff = np.array(engine.fuel_flow)
    fuel, nox_g = calc_LTO(engine.ei_nox, ff, n_engines)
    t_idle, t_app = c.LTO_TIMES[0], c.LTO_TIMES[1]
    arrival = n_engines * (ff[1] * t_app + ff[0] * t_idle / 2.0)
    return fuel, nox_g * 1e-3, arrival


def leg_emissions(leg, engine=PW1100G, engine_sl=PW1100G_LOSS_CORRECTED, n_engines=2,
                  nox_factor=1.0, nvpm_factor=1.0):
    """Return fuel, NOx and nvPM for each sample and time step."""
    dt = leg["dt"]
    used = dt > 0
    fuel = leg["ff"] * dt
    ff_engine = np.where(used, leg["ff"] / n_engines, engine.fuel_flow[0])
    ei_nox = NOx_EI(engine, leg["mach"], leg["T"], leg["p"], ff_engine)
    shape = ff_engine.shape
    ei_m, ei_n = nvPM_EI_MEEM(engine_sl, leg["mach"].ravel(), leg["T"].ravel(),
                              leg["p"].ravel(), ff_engine.ravel())
    ei_m, ei_n = ei_m.reshape(shape), ei_n.reshape(shape)
    nox_factor = np.reshape(nox_factor, (-1, 1))
    nvpm_factor = np.reshape(nvpm_factor, (-1, 1))
    return {
        "fuel": fuel,
        "NOx": fuel * ei_nox * 1e-3 * nox_factor,
        "nvPM_number": fuel * ei_n * nvpm_factor,
        "nvPM_mass": fuel * ei_m * 1e-6 * nvpm_factor,
        "EI_NOx": ei_nox,
        "EI_nvPM_number": ei_n,
    }


def leg_positions(leg, origin, destination):
    """Locate each step midpoint along the great circle and in altitude."""
    s = leg["s"]
    s_next = np.concatenate([s[:, 1:], s[:, -1:]], axis=1)
    frac = np.clip(0.5 * (s + s_next) / leg["distance"], 0.0, 1.0)
    lat, lon = track_points(origin, destination, frac.ravel())
    h = leg["h"]
    h_next = np.concatenate([h[:, 1:], h[:, -1:]], axis=1)
    return lat.reshape(s.shape), lon.reshape(s.shape), 0.5 * (h + h_next)


def grid_3d(lat, lon, alt, values, n_levels=130):
    """Bin values on the 1 x 1 degree x 100 m grid in (level, lat, lon) order."""
    i = np.clip(np.floor(lat + 90.0).astype(int), 0, 179)
    j = np.floor(lon + 180.0).astype(int) % 360
    k = np.clip((alt // LEVEL_DEPTH).astype(int), 0, n_levels - 1)
    grid = np.zeros((n_levels, 180, 360))
    np.add.at(grid, (k.ravel(), i.ravel(), j.ravel()), values.ravel())
    return grid


def fly_year(airline, inputs=Inputs(), ac=None, prof=Profile()):
    """Fly each direction and total the emissions from 365 legs each way.

    The airborne totals include climb, cruise and descent above 3,000 ft.
    The LTO fuel and NOx are returned separately.
    """
    ac = ac or PSAircraft()
    oew = ac.p.amass_oew if inputs.oew is None else inputs.oew
    payload = np.asarray(inputs.pax_mass) * airline.aircraft.seats * airline.load_factor
    zfm = np.atleast_1d(oew + payload).astype(float)
    n = zfm.size
    lto_fuel, lto_nox, lto_arrival = lto_split(airline.engine, airline.aircraft.n_engines)

    legs = {}
    for key, o, d, wind, east in [
        ("out", airline.origin, airline.destination, -np.asarray(inputs.wind_west), False),
        ("back", airline.destination, airline.origin, np.asarray(inputs.wind_east), True),
    ]:
        leg = plan_flight(o, d, zfm, np.broadcast_to(wind, (n,)),
                          np.broadcast_to(inputs.fuel_factor, (n,)),
                          np.broadcast_to(inputs.reserve_minutes, (n,)) * 1.0,
                          lto_arrival, ac, prof, eastbound=east)
        em = leg_emissions(leg, airline.engine, PW1100G_LOSS_CORRECTED,
                           airline.aircraft.n_engines,
                           np.broadcast_to(inputs.nox_factor, (n,)),
                           np.broadcast_to(inputs.nvpm_factor, (n,)))
        lat, lon, alt = leg_positions(leg, o, d)
        legs[key] = {"leg": leg, "em": em, "lat": lat, "lon": lon, "alt": alt,
                     "origin": o, "destination": d}

    days = 365
    annual = {k: days * (legs["out"]["em"][k].sum(axis=1) + legs["back"]["em"][k].sum(axis=1))
              for k in ("fuel", "NOx", "nvPM_number", "nvPM_mass")}
    fixed = fixed_emissions(annual["fuel"])
    annual.update(CO2=fixed["CO2"], SO2=fixed["SO2"], H2O=fixed["H2O"])
    annual["lto_fuel"] = 2 * days * lto_fuel
    annual["lto_nox"] = 2 * days * lto_nox
    return legs, annual


def annual_fuel_grid(legs, flights_each_way=365):
    """Annual fuel burn (kg) on the 3D grid for the first sample."""
    grid = 0.0
    for leg in legs.values():
        grid = grid + grid_3d(leg["lat"][0], leg["lon"][0], leg["alt"][0], leg["em"]["fuel"][0])
    return grid * flights_each_way


def phase_summary(leg_dict, sample=0):
    """Time (s), fuel (kg) and NOx (kg) by flight phase for one leg and sample."""
    leg, em = leg_dict["leg"], leg_dict["em"]
    out = {}
    for code, name in [(0, "climb"), (1, "cruise"), (2, "descent")]:
        sel = (leg["phase"][sample] == code) & (leg["dt"][sample] > 0)
        out[name] = (leg["dt"][sample][sel].sum(), em["fuel"][sample][sel].sum(),
                     em["NOx"][sample][sel].sum())
    return out


def nox_vertical_summary(legs, bottom_pressure, top_pressure):
    """Return mean NOx release altitude and NOx fractions below, in and above a layer."""
    altitude = np.concatenate([item["alt"][0] for item in legs.values()])
    nox = np.concatenate([item["em"]["NOx"][0] for item in legs.values()])
    _, pressure = isa(altitude)
    below = pressure > bottom_pressure
    above = pressure < top_pressure
    within = ~(below | above)
    total_nox = nox.sum()
    fractions = [nox[band].sum() / total_nox for band in (below, within, above)]
    return np.average(altitude, weights=nox), fractions


def compare_nox_resolution(legs, airline, *, cruise_only=False):
    """Compare stepwise BFFM2 with one time-averaged operating point per leg."""
    keys = ("fuel", "NOx", "nvPM_number", "nvPM_mass")
    annual = dict.fromkeys(keys, 0.0)
    annual["NOx_mean_state"] = 0.0
    flights_per_leg = c.FLIGHTS_PER_YEAR / 2
    for item in legs.values():
        leg, emissions = item["leg"], item["em"]
        selected = leg["dt"][0] > 0
        if cruise_only:
            selected &= leg["phase"][0] == CRUISE
        duration = leg["dt"][0, selected]
        if not duration.size:
            continue
        for key in keys:
            annual[key] += flights_per_leg * emissions[key][0, selected].sum()
        fuel = emissions["fuel"][0, selected].sum()
        mach, temperature, pressure = (
            np.average(leg[key][0, selected], weights=duration)
            for key in ("mach", "T", "p")
        )
        engine_flow = fuel / (duration.sum() * airline.aircraft.n_engines)
        index = NOx_EI(airline.engine, mach, temperature, pressure, engine_flow)
        annual["NOx_mean_state"] += flights_per_leg * fuel * index * 1e-3
    return annual


def sample_inputs(n, rng):
    """Draw scenario ranges around the nominal aircraft and impact inputs."""
    # Aircraft and response spreads explore model sensitivity with the course data.
    lognorm = lambda sigma: np.exp(rng.normal(0.0, sigma, n))
    ac = PSAircraft()
    emissions = Inputs(
        fuel_factor=rng.normal(1.0, 0.05, n),
        oew=rng.normal(ac.p.amass_oew, 1000.0, n),
        pax_mass=rng.normal(c.PAX_MASS, 5.0, n),
        reserve_minutes=rng.uniform(60.0, 90.0, n),
        wind_east=np.clip(rng.normal(21.0, 6.0, n), 0.0, None),
        wind_west=np.clip(rng.normal(10.0, 6.0, n), 0.0, None),
        nox_factor=lognorm(0.10),
        nvpm_factor=lognorm(0.40),
    )
    # EPA (2023), Table ES.1, 2020 emissions at 2.5%, 2.0% and 1.5%.
    # Apply the Tutorial 4 conversion from 2020 to 2024 dollars.
    scc_options = np.array([120.0, 190.0, 340.0]) * c.SCC_USD / 190.0
    impact = {
        "response_o3": lognorm(0.30),
        "response_pm": lognorm(0.50),
        "rr_pm": np.exp(np.log(c.RR_PM25_PER_UGM3) * lognorm(0.30)),
        "rr_o3": np.exp(np.log(c.RR_O3_PER_10PPB) * lognorm(0.30)),
        "gwp_nox": c.GWP100_NOX * np.clip(rng.normal(1.0, 0.5, n), 0.0, None),
        "contrail_warm": lognorm(0.50),
        "contrail_cool": lognorm(0.50),
        "vsl": c.VSL_USD * lognorm(0.30),
        "scc": rng.choice(scc_options, n),
        # The log-width of the Kapadia et al. (2016) 230–1020 interval gives 0.38.
        "so2_health": lognorm(0.38),
        "so2_climate": lognorm(0.50),
        "saf_contrail": rng.uniform(0.70, 0.95, n),
        "fuel_price": rng.uniform(80.0, 120.0, n) / (c.BARREL * c.JET_DENSITY),
    }
    return emissions, impact


GROUPS = {
    "Emissions": [],
    "Atmospheric response": ["response_o3", "response_pm"],
    "Health response": ["rr_pm", "rr_o3"],
    "Climate and contrails": ["gwp_nox", "contrail_warm", "contrail_cool"],
    "Valuation": ["vsl", "scc"],
    "Fuel price": ["fuel_price"],
    "SAF adjustments": ["so2_health", "so2_climate", "saf_contrail"],
}


def sampled_emissions(airline, inputs, n_samples, batch_size=256):
    """Keep annual totals from each batch and release its timestep arrays."""
    batches = []
    for start in range(0, n_samples, batch_size):
        stop = min(start + batch_size, n_samples)
        selection = {key: value[start:stop] if isinstance(value, np.ndarray) else value
                     for key, value in vars(inputs).items()}
        legs, annual = fly_year(airline, Inputs(**selection))
        del legs
        batches.append({key: np.broadcast_to(value, (stop - start,))
                        for key, value in annual.items()})
    return {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}
