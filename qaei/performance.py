"""Full-flight performance model for the advanced method.

The aerodynamics and engine efficiency come from the Poll-Schumann (PS) model
(Poll and Schumann 2021, parts 1-3) as implemented in pycontrails, using its
A321neo coefficients. What is done here is the mission itself: a climb,
cruise with step climbs and descent flown along the great circle with a
fixed time step, an along-track wind, and an iteration on the start mass so
that the aircraft carries its trip fuel plus reserves.

Everything is vectorised over samples, so the nominal flight (one sample) and
the Monte Carlo (hundreds of samples) run through the same code.
"""

from dataclasses import dataclass

import numpy as np
from pycontrails.models.ps_model import ps_model as ps
from pycontrails.models.ps_model import ps_operational_limits as lims
from pycontrails.models.ps_model.ps_aircraft_params import load_aircraft_engine_params

from . import constants as c
from .mission import great_circle_distance, isa, speed_of_sound

FT = 0.3048                # m
KT = 1852.0 / 3600.0       # m/s
FPM = FT / 60.0            # m/s
Q_FUEL_PS = 43.13e6        # J/kg, the LHV the PS coefficients were fitted with


@dataclass
class Profile:
    """Speed schedule and procedures. Defaults are typical A320-family values."""
    mach: float = 0.78                 # cruise Mach number (data card)
    cas_low: float = 250.0 * KT        # below FL100
    cas_climb: float = 290.0 * KT
    cas_descent: float = 280.0 * KT
    h_slow: float = 10000.0 * FT
    h_start: float = 3000.0 * FT       # LTO cycle ends / starts at 3000 ft
    descent_angle: float = 3.0         # degrees, relative to the ground
    min_climb_rate: float = 300.0 * FPM
    max_accel: float = 0.4             # m/s2
    step_gain: float = 0.01            # step climb if fuel per km drops by more than this
    dt: float = 20.0                   # s
    engine_deterioration: float = 0.025


def flight_levels(eastbound, ceiling_ft):
    """Allowed cruise altitudes (m): odd thousands of feet eastbound, even westbound."""
    first = 290 if eastbound else 300
    fl = np.arange(first, 431, 20)
    return fl[fl * 100 <= ceiling_ft] * 100 * FT


def mach_from_cas(cas, p):
    """Mach number for a calibrated airspeed (m/s) at static pressure p (Pa)."""
    a0 = speed_of_sound(c.T_SL)
    qc = c.P_SL * ((1.0 + 0.2 * (cas / a0) ** 2) ** 3.5 - 1.0)
    return np.sqrt(5.0 * ((qc / p + 1.0) ** (2.0 / 7.0) - 1.0))


class PSAircraft:
    """Thin wrapper around the PS functions for one aircraft type."""

    def __init__(self, icao_type="A21N", engine_deterioration=0.025):
        self.p = load_aircraft_engine_params()[icao_type]
        self.edf = engine_deterioration

    def drag(self, mass, mach, T, p, gamma_deg):
        """Lift and drag coefficients and drag force (N)."""
        a = self.p
        rn = ps.reynolds_number(a.wing_surface_area, mach, T, p)
        cl = ps.lift_coefficient(a.wing_surface_area, mass, p, mach, gamma_deg)
        cd0 = ps.zero_lift_drag_coefficient(ps.skin_friction_coefficient(rn), a.psi_0)
        e = ps.oswald_efficiency_factor(cd0, a)
        cdw = ps.wave_drag_coefficient(mach, cl, a)
        cd = ps.airframe_drag_coefficient(cd0, cdw, cl, e, a.wing_aspect_ratio)
        return cl, cd

    def max_thrust(self, mach, T, p):
        """Maximum available thrust (N, all engines), PS operational limits."""
        a = self.p
        ct_eta_b = ps.thrust_coefficient_at_max_efficiency(mach, a.m_des, a.c_t_des)
        ct_max = lims.max_available_thrust_coefficient(T, mach, ct_eta_b, a)
        return ct_max * 0.5 * c.GAMMA * p * mach ** 2 * a.wing_surface_area

    def fuel_flow(self, mass, mach, T, p, gamma_deg, dv_dt, h, descent=None):
        """Total fuel flow (kg/s) and thrust (N) for the given state."""
        a = self.p
        cl, cd = self.drag(mass, mach, T, p, gamma_deg)
        thrust = ps.thrust_force(mass, cl, cd, dv_dt, gamma_deg)
        ct = ps.engine_thrust_coefficient(thrust, mach, p, a.wing_surface_area)
        ct_eta_b = ps.thrust_coefficient_at_max_efficiency(mach, a.m_des, a.c_t_des)
        ct = np.minimum(ct, lims.max_available_thrust_coefficient(T, mach, ct_eta_b, a))
        eta = ps.overall_propulsion_efficiency(mach, ct, ct_eta_b, a, self.edf, 0.5)
        ff = ps.fuel_mass_flow_rate(p, T, mach, ct, eta, a.wing_surface_area, Q_FUEL_PS)
        ff_idle = lims.fuel_flow_idle(a.ff_idle_sls, h / FT)
        ff_max = a.ff_max_sls * (T / c.T_SL) ** -3.8 * (p / c.P_SL) * np.exp(-0.2 * mach ** 2)
        if descent is not None:
            ff_max = np.where(descent, 0.3 * a.ff_max_sls, ff_max)
        return np.clip(ff, ff_idle, ff_max), thrust

    def specific_fuel(self, mass, mach, T, p, h, ground_speed):
        """Fuel per metre over the ground in level flight (kg/m)."""
        zero = np.zeros_like(mass)
        ff, _ = self.fuel_flow(mass, mach, T, p, zero, zero, h)
        return ff / ground_speed


CLIMB, CRUISE, DESCENT, DONE = 0, 1, 2, 3


def climb_rate_schedule(h):
    """Nominal rate of climb (m/s) against altitude (m)."""
    h_ft = h / FT
    return np.interp(h_ft, [0, 10000, 10001, 24000, 30000, 40000],
                     [2500, 2500, 2000, 1800, 1200, 800]) * FPM


def fly(origin, destination, start_mass, wind, fuel_factor, ac, prof=Profile(),
        eastbound=True, record=True):
    """Fly one leg for a batch of samples.

    origin, destination   (lat, lon) in degrees
    start_mass            aircraft mass at 3000 ft after take-off (kg), array (n,)
    wind                  along-track wind (m/s, positive = tailwind), array (n,)
    fuel_factor           multiplier on PS fuel flow (model error), array (n,)

    Returns a dict of (n, steps) arrays describing the trajectory, plus the
    fuel burned and the cruise fuel flow at top of descent for each sample.
    """
    start_mass = np.atleast_1d(np.asarray(start_mass, dtype=float))
    n = start_mass.size
    wind = np.broadcast_to(wind, (n,)).astype(float)
    fuel_factor = np.broadcast_to(fuel_factor, (n,)).astype(float)
    distance = great_circle_distance(origin, destination)
    levels = flight_levels(eastbound, ac.p.fl_max * 100.0)
    tan_g = np.tan(np.radians(prof.descent_angle))
    dt = prof.dt

    s = np.zeros(n)
    h = np.full(n, prof.h_start)
    m = start_mass.copy()
    phase = np.full(n, CLIMB)
    tas_prev = np.full(n, np.nan)
    ff_tod = np.full(n, np.nan)

    # Initial cruise level: the allowed level with the lowest fuel per km for
    # the start mass, among those the aircraft can still climb into.
    target = _best_level(ac, levels, m * 0.98, prof.mach, wind, prof)

    keys = ("s", "h", "mass", "ff", "tas", "mach", "T", "p", "phase", "dt")
    rec = {k: [] for k in keys}
    burn = np.zeros(n)

    for _ in range(100000):
        active = phase != DONE
        if not active.any():
            break
        T, p = isa(h)
        a = speed_of_sound(T)
        cas = np.where(phase == DESCENT, prof.cas_descent, prof.cas_climb)
        cas = np.where(h < prof.h_slow, prof.cas_low, cas)
        mach = np.minimum(mach_from_cas(cas, p), prof.mach)
        mach = np.where(phase == CRUISE, prof.mach, mach)
        tas = mach * a
        # Speed changes (e.g. accelerating at FL100) are limited to a_max
        lim = prof.max_accel * dt
        tas = np.where(np.isnan(tas_prev), tas,
                       np.clip(tas, tas_prev - lim, tas_prev + lim))
        mach = tas / a
        dv_dt = np.where(np.isnan(tas_prev), 0.0, (tas - tas_prev) / dt)
        gs = tas + wind * np.clip((h - prof.h_start) / (9000.0 - prof.h_start), 0.0, 1.0)

        # Vertical speed
        zero = np.zeros(n)
        cl, cd = ac.drag(m, mach, T, p, zero)
        excess = ac.max_thrust(mach, T, p) - m * c.G0 * cd / cl - m * dv_dt
        vs_max = 0.9 * excess * tas / (m * c.G0)
        vs = np.zeros(n)
        climbing = (phase == CLIMB) | ((phase == CRUISE) & (h < target - 1.0))
        rate = np.where(phase == CLIMB, climb_rate_schedule(h), 1000.0 * FPM)
        vs = np.where(climbing, np.clip(np.minimum(rate, vs_max), 0.0, None), vs)
        # If the aircraft can no longer climb usefully (and is not just
        # accelerating), settle at the highest allowed level already reached.
        stuck = climbing & (vs_max < prof.min_climb_rate) & (np.abs(dv_dt) < 0.05) \
            & (h >= levels[0])
        if stuck.any():
            below = np.array([levels[levels <= hh].max() for hh in h[stuck]])
            target[stuck] = below
        vs = np.where(phase == DESCENT, -gs * tan_g, vs)
        vs = np.where(active, vs, 0.0)
        gamma = np.degrees(np.arcsin(np.clip(vs / tas, -0.3, 0.3)))

        ff, _ = ac.fuel_flow(m, mach, T, p, gamma, dv_dt, h, descent=phase == DESCENT)
        ff = np.where(active, ff * fuel_factor, 0.0)

        if record:
            for k, v in zip(keys, (s, h, m, ff, tas, mach, T, p, phase,
                                   np.where(active, dt, 0.0))):
                rec[k].append(np.array(v, dtype=float))

        # Advance
        ds = np.where(active, gs * np.cos(np.radians(gamma)) * dt, 0.0)
        s = s + ds
        h = h + vs * dt
        m = m - ff * dt
        burn += ff * dt
        tas_prev = tas

        # Phase changes
        top = (phase == CLIMB) & (h >= target)
        h = np.where(top | ((phase == CRUISE) & (h > target)), np.minimum(h, target), h)
        phase = np.where(top, CRUISE, phase)

        cruising = (phase == CRUISE) & (np.abs(h - target) < 1.0)
        if cruising.any():
            up = _next_level(levels, target)
            better = _step_climb_pays(ac, m, h, up, prof, wind)
            target = np.where(cruising & better & (up > target), up, target)

        remaining = distance - s
        tod = (phase == CRUISE) & (remaining <= (h - prof.h_start) / tan_g + 5e3)
        ff_tod = np.where(tod & np.isnan(ff_tod), ff, ff_tod)
        phase = np.where(tod, DESCENT, phase)
        landed = (phase == DESCENT) & ((h <= prof.h_start) | (remaining <= 0.0))
        phase = np.where(landed, DONE, phase)
        h = np.maximum(h, prof.h_start)

    out = {k: np.stack(v, axis=1) for k, v in rec.items()} if record else {}
    out.update(burn=burn, ff_tod=ff_tod, distance=distance, final_s=s)
    return out


def _next_level(levels, current):
    idx = np.searchsorted(levels, current + 1.0)
    return np.where(idx < levels.size, levels[np.minimum(idx, levels.size - 1)], current)


def _best_level(ac, levels, mass, mach, wind, prof):
    """Allowed level with the lowest fuel per km that can still be reached."""
    best = np.full(mass.shape, levels[0])
    best_sf = np.full(mass.shape, np.inf)
    for lev in levels:
        T, p = isa(np.full(mass.shape, lev))
        tas = mach * speed_of_sound(T)
        sf = ac.specific_fuel(mass, np.full(mass.shape, mach), T, p, lev, tas + wind)
        cl, cd = ac.drag(mass, np.full(mass.shape, mach), T, p, 0.0)
        excess = ac.max_thrust(mach, T, p) - mass * c.G0 * cd / cl
        ok = 0.9 * excess * tas / (mass * c.G0) > prof.min_climb_rate
        pick = ok & (sf < best_sf)
        best = np.where(pick, lev, best)
        best_sf = np.where(pick, sf, best_sf)
    return best


def _step_climb_pays(ac, mass, h, up, prof, wind):
    """True where cruising one allowed level higher saves more than step_gain."""
    mach = np.full(mass.shape, prof.mach)
    T0, p0 = isa(h)
    T1, p1 = isa(up)
    gs0 = mach * speed_of_sound(T0) + wind
    gs1 = mach * speed_of_sound(T1) + wind
    sf0 = ac.specific_fuel(mass, mach, T0, p0, h, gs0)
    sf1 = ac.specific_fuel(mass, mach, T1, p1, up, gs1)
    cl, cd = ac.drag(mass, mach, T1, p1, 0.0)
    excess = ac.max_thrust(mach, T1, p1) - mass * c.G0 * cd / cl
    can = 0.9 * excess * mach * speed_of_sound(T1) / (mass * c.G0) > prof.min_climb_rate
    return can & (sf1 < (1.0 - prof.step_gain) * sf0)


def plan_flight(origin, destination, zero_fuel_mass, wind, fuel_factor, reserve_minutes,
                lto_arrival_fuel, ac, prof=Profile(), eastbound=True, n_iter=5):
    """Fly one leg, iterating on the start mass until the fuel load is consistent.

    Fuel on board at 3000 ft = trip fuel above 3000 ft + fuel for the approach
    and taxi-in + 5% contingency + reserve_minutes at the end-of-cruise fuel
    flow (final reserve plus alternate).
    """
    zfm = np.atleast_1d(np.asarray(zero_fuel_mass, dtype=float))
    reserve_minutes = np.broadcast_to(reserve_minutes, zfm.shape)
    fuel = np.full(zfm.shape, 20e3)
    for _ in range(n_iter):
        leg = fly(origin, destination, zfm + fuel, wind, fuel_factor, ac, prof,
                  eastbound, record=False)
        trip = leg["burn"]
        reserve = 0.05 * trip + reserve_minutes * 60.0 * leg["ff_tod"]
        fuel = trip + lto_arrival_fuel + reserve
    leg = fly(origin, destination, zfm + fuel, wind, fuel_factor, ac, prof, eastbound)
    leg["start_mass"] = zfm + fuel
    leg["reserve"] = reserve
    return leg
