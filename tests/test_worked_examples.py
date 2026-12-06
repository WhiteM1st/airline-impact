"""Check the numerical methods against course examples and physical limits."""

import numpy as np
import pytest

from qaei import constants as c
from qaei import contrails, emissions, gridding, impact, mission
from qaei.airline import AIRLINES, AIRPORTS, PW1100G
from qaei.assessment import Contrails


def test_isa_table():
    # Problem set 1 atmosphere table
    for h, T, p in [(0, 288.2, 101325.0), (9000, 229.6, 30742.1),
                    (10500, 219.9, 24474.0), (12000, 216.7, 19330.1)]:
        T_isa, p_isa = mission.isa(h)
        assert T_isa == pytest.approx(T, abs=0.1)
        assert p_isa == pytest.approx(p, rel=2e-3)


def test_london_boston_distance():
    # Tutorial 2: about 5,300 km
    d = mission.great_circle_distance(AIRPORTS["LHR"], AIRPORTS["BOS"])
    assert d == pytest.approx(5.3e6, rel=0.02)


def test_berlin_manchester_flight_time():
    # Problem set 1a: 1 h 10 min at Mach 0.84 and 244.7 hPa
    _, t = mission.cruise_mission((52.37, 13.50), (53.35, -2.28), 0.84, 10500.0)
    assert t / 60.0 == pytest.approx(70.0, abs=2.0)


def test_breguet_a380():
    # Lecture 1: A380 London to Boston burns about 64 t
    d = mission.great_circle_distance(AIRPORTS["LHR"], AIRPORTS["BOS"])
    fuel = mission.cruise_fuel(19.0, d, 285e3, 0.3, lhv=44.1e6)
    assert fuel == pytest.approx(64e3, rel=0.02)


def test_fixed_emissions_indices():
    em = emissions.fixed_emissions(1.0)
    assert em["SO2"] == pytest.approx(1.176e-3, rel=1e-3)
    assert em["SO4"] == pytest.approx(3.6e-5, rel=1e-3)


def test_bffm2_recovers_databank_at_sea_level():
    ff = PW1100G.fuel_flow[2] * emissions.INSTALLATION[2]
    ei = emissions.NOx_EI(PW1100G, 0.0, c.T_SL, c.P_SL, ff, q=0.0063)
    assert ei == pytest.approx(PW1100G.ei_nox[2], rel=1e-6)


def test_waypoints_and_gridding_conserve_fuel():
    legacy = AIRLINES["legacy"]
    wp = gridding.calc_waypoints(legacy.origin, legacy.destination, 11)
    assert wp[0] == pytest.approx(legacy.origin)
    assert wp[-1] == pytest.approx(legacy.destination)
    assert wp[:, 0].max() > legacy.origin[0]   # track arcs north of both airports

    d = mission.great_circle_distance(legacy.origin, legacy.destination)
    cb = mission.breguet_constant(20.0, 0.3)
    grid = gridding.grid_mission(legacy.origin, legacy.destination, 66e3, cb)
    assert grid.sum() == pytest.approx(mission.cruise_fuel(20.0, d, 66e3, 0.3), rel=1e-9)


def test_grid_area():
    assert gridding.calc_area().sum() == pytest.approx(4 * np.pi * c.R_EARTH ** 2, rel=1e-12)


def test_saturation_pressures():
    # Problem set 5: 2.65 Pa over ice at 220 K; curves meet near 273 K
    assert contrails.p_sat_ice(220.0) == pytest.approx(2.65, abs=0.02)
    assert contrails.p_sat_ice(273.15) == pytest.approx(contrails.p_sat_liquid(273.15), rel=0.01)


def test_mixing_line_gradient():
    # Problem set 5: 1.67 Pa/K at 250 hPa and 30 % efficiency
    assert contrails.mixing_line(250e2, 0.3, ei_h2o=1.25) == pytest.approx(1.67, abs=0.01)


@pytest.mark.parametrize("T, p, rhi, margin, forms, persists", [
    (220.0, 200e2, 0.99, -1.5, True, False),
    (230.0, 300e2, 1.10, 1.6, False, True),
    (240.0, 250e2, 1.05, 0.6, False, True),
])
def test_sac_examples(T, p, rhi, margin, forms, persists):
    # Tutorial 3 table
    assert contrails.sac_margin(T, p, rhi, 0.3) == pytest.approx(margin, abs=0.5)
    assert contrails.forms_and_persists(T, p, rhi, 0.3) == (forms, persists)


def test_contrail_monthly_forcing_uses_daily_weights(tmp_path):
    folder = tmp_path / "QAEI_Contrails"
    folder.mkdir()
    for month in range(1, 13):
        force, distance = {1: ([100, 200, 0], 100), 2: ([-400], 200)}.get(month, ([0], 100))
        np.savez(folder / f"TEST_{month:02d}.npz", ef=force, distance_in_km=distance)

    runs = Contrails(tmp_path, "TEST")
    assert runs.monthly_per_km[:2] == pytest.approx([1.0, -2.0])
    assert runs.per_km == pytest.approx((1 + 2 - 2) / 14)
    assert runs.warming == pytest.approx(2 / 14)
    assert runs.cooling == pytest.approx(1 / 14)
    assert runs.forcing_without_each_month()[:3] == pytest.approx([-2 / 11, 3 / 13, 1 / 13])


def test_contrail_co2e():
    # Tutorial 3: -2.1e12 J per flight, four flights a day, gives about -910 t CO2e a year
    per_year = contrails.ef_to_co2e(-2.1e12) * 4 * 365.25
    assert per_year == pytest.approx(-910e3, rel=0.01)


def test_mortality_and_valuation():
    # Tutorial 4 worked case
    pm = impact.pm25_to_morts(12e-6)
    o3 = impact.o3_to_morts(2e-4)
    assert pm == pytest.approx(4.5, abs=0.1)
    assert o3 == pytest.approx(6.8, abs=0.1)
    assert impact.deaths_to_usd(pm + o3, vsl=17.1e6) == pytest.approx(193e6, rel=0.02)
    assert c.VSL_USD == pytest.approx(12.93e6, rel=1e-4)
    co2e = 262e6 + impact.nox_to_co2e(1.4e6) - 910e3
    assert impact.co2e_to_usd(co2e) == pytest.approx(70.0e6, rel=0.01)
