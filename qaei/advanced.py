"""Advanced emissions method (set 1): Poll-Schumann trajectory, BFFM2 NOx and MEEM nvPM
evaluated at every time step, gridded at 1 x 1 degree x 100 m, with a Monte Carlo
for the uncertainty.
"""

from dataclasses import dataclass, field

import numpy as np

from . import constants as c
from .airline import PW1100G, PW1100G_LOSS_CORRECTED, engine_arrays
from .emissions import NOx_EI, calc_LTO, fixed_emissions, nvPM_EI_MEEM
from .gridding import LEVEL_DEPTH, track_points
from .performance import PSAircraft, Profile, plan_flight

MINUTES = 60.0


@dataclass
class Inputs:
    """Inputs of the advanced model. Each can be a scalar or an array of samples."""
    fuel_factor: object = 1.0           # error of the PS fuel flow
    oew: object = None                  # kg; default from the PS database
    pax_mass: object = c.PAX_MASS       # kg per passenger with bags
    reserve_minutes: object = 75.0      # final reserve + alternate
    wind_east: object = 21.0            # m/s tailwind on BOS-LHR (Williams, 2016)
    wind_west: object = 10.0            # m/s headwind on LHR-BOS
    nox_factor: object = 1.0            # error of BFFM2 at cruise
    nvpm_factor: object = 1.0           # error of MEEM at cruise
    extra: dict = field(default_factory=dict)


def lto_split(engine=PW1100G, n_engines=2):
    """LTO fuel (kg) and NOx (kg), plus the fuel for approach and taxi-in only.

    Uses the databank fuel flows and times in mode directly, as in Tutorial 1.
    """
    ff = np.array(engine.fuel_flow)
    fuel, nox_g = calc_LTO(engine.ei_nox, ff, n_engines)
    t_idle, t_app = c.LTO_TIMES[0], c.LTO_TIMES[1]
    arrival = n_engines * (ff[1] * t_app + ff[0] * t_idle / 2.0)
    return fuel, nox_g * 1e-3, arrival


def leg_emissions(leg, engine=PW1100G, engine_sl=PW1100G_LOSS_CORRECTED, n_engines=2,
                  nox_factor=1.0, nvpm_factor=1.0):
    """Fuel, NOx and nvPM at every time step of a flown leg (arrays of shape (n, steps))."""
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
    """Latitude, longitude and altitude at the middle of every step."""
    s = leg["s"]
    s_next = np.concatenate([s[:, 1:], s[:, -1:]], axis=1)
    frac = np.clip(0.5 * (s + s_next) / leg["distance"], 0.0, 1.0)
    lat, lon = track_points(origin, destination, frac.ravel())
    h = leg["h"]
    h_next = np.concatenate([h[:, 1:], h[:, -1:]], axis=1)
    return lat.reshape(s.shape), lon.reshape(s.shape), 0.5 * (h + h_next)


def grid_3d(lat, lon, alt, values, n_levels=130):
    """Sum values onto the 1 x 1 degree x 100 m grid, shape (level, lat, lon)."""
    i = np.clip(np.floor(lat + 90.0).astype(int), 0, 179)
    j = np.floor(lon + 180.0).astype(int) % 360
    k = np.clip((alt // LEVEL_DEPTH).astype(int), 0, n_levels - 1)
    grid = np.zeros((n_levels, 180, 360))
    np.add.at(grid, (k.ravel(), i.ravel(), j.ravel()), values.ravel())
    return grid


def fly_year(airline, inputs=Inputs(), ac=None, prof=Profile()):
    """Fly the outbound and return legs for every sample in inputs.

    Returns per-flight results for each direction and the annual totals
    (365 flights each way). Annual quantities are 'airborne above 3000 ft',
    i.e. the part of the flight the basic method treats as cruise.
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


def sample_inputs(n, rng):
    """Monte Carlo samples of everything that is uncertain (see README / report)."""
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
    # EPA (2023) SCC at 2.5%, 2.0% and 1.5% discounting: 140, 190, 310 USD2020,
    # brought to 2024 dollars with the same 226/190 ratio as the central value.
    scc_options = np.array([140.0, 190.0, 310.0]) * c.SCC_USD / 190.0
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
        "so2_health": lognorm(0.38),
        "so2_climate": lognorm(0.50),
        "saf_contrail": rng.uniform(0.70, 0.95, n),
        "fuel_price": rng.uniform(80.0, 120.0, n) / (c.BARREL * c.JET_DENSITY),
    }
    return emissions, impact


GROUPS = {
    "emissions (fuel, NOx, nvPM)": [],
    "atmospheric response": ["response_o3", "response_pm"],
    "health response functions": ["rr_pm", "rr_o3"],
    "climate metrics and contrails": ["gwp_nox", "contrail_warm", "contrail_cool"],
    "valuation (VSL, SCC)": ["vsl", "scc"],
}
