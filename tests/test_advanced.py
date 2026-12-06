"""Check the advanced mission, gridding and SAF arithmetic."""

import numpy as np
import pytest

from qaei import constants as c
from qaei.advanced import compare_nox_resolution, grid_3d, lto_split, nox_vertical_summary
from qaei.airline import AIRLINES, PW1100G, PW1100G_LOSS_CORRECTED
from qaei.assessment import compare_saf, saf_health_sensitivity_rows
from qaei.composition import level_28_pressure_edges
from qaei.emissions import NOx_EI, nvPM_EI_MEEM
from qaei.mission import isa, speed_of_sound
from qaei.performance import CLIMB, CRUISE, DONE, FT, KT, PSAircraft, flight_levels, mach_from_cas, plan_flight
from qaei.plotting import cell_polygons


def test_cas_to_mach_at_sea_level():
    assert mach_from_cas(250 * KT, c.P_SL) == pytest.approx(250 * KT / speed_of_sound(c.T_SL))


def test_semicircular_levels():
    east = np.round(flight_levels(True, 39100) / FT / 100)
    west = np.round(flight_levels(False, 39100) / FT / 100)
    assert np.all(east % 20 == 10) and np.all(west % 20 == 0)
    assert east.max() == 390 and west.max() == 380


def test_ps_cruise_is_sensible():
    # A321neo at FL350, M0.78, 72 t: L/D should be high teens and fuel flow ~0.6 kg/s
    ac = PSAircraft()
    T, p = isa(np.array([35000 * FT]))
    cl, cd = ac.drag(np.array([72e3]), np.array([0.78]), T, p, 0.0)
    ff, _ = ac.fuel_flow(np.array([72e3]), np.array([0.78]), T, p, np.zeros(1),
                         np.zeros(1), np.array([35000 * FT]))
    assert 17.0 < (cl / cd)[0] < 20.0
    assert 0.5 < ff[0] < 0.7


def test_mission_reaches_destination_and_conserves_mass():
    legacy = AIRLINES["legacy"]
    ac = PSAircraft()
    zfm = ac.p.amass_oew + 16480.0
    leg = plan_flight(legacy.origin, legacy.destination, zfm, 0.0, 1.0, 75.0, 300.0, ac,
                      eastbound=False, n_iter=3)
    burned = (leg["ff"] * leg["dt"]).sum()
    assert leg["final_s"][0] == pytest.approx(leg["distance"], rel=0.005)
    assert leg["mass"][0, 0] - burned == pytest.approx(zfm + 300.0 + leg["reserve"][0], rel=0.01)
    assert leg["start_mass"][0] < legacy.aircraft.mtow


def test_meem_uses_loss_corrected_profile():
    # At sea level and the climb-out fuel flow, MEEM returns the loss-corrected
    # databank value times its fixed 1.1^2.5 factor.
    ff = PW1100G.fuel_flow[2] * 1.013
    ei_m, ei_n = nvPM_EI_MEEM(PW1100G_LOSS_CORRECTED, 0.0, c.T_SL, c.P_SL, ff)
    assert ei_n[0] == pytest.approx(PW1100G_LOSS_CORRECTED.ei_nvpm_number[2] * 1.1 ** 2.5, rel=1e-3)
    assert ei_m[0] == pytest.approx(PW1100G_LOSS_CORRECTED.ei_nvpm_mass[2] * 1.1 ** 2.5, rel=1e-3)


def test_nox_resolution_uses_the_same_cruise_segments_and_fuel():
    airline = AIRLINES["legacy"]
    leg = {
        "dt": np.array([[10.0, 10.0, 20.0, 0.0]]),
        "phase": np.array([[CLIMB, CRUISE, CRUISE, DONE]]),
        "mach": np.array([[0.5, 0.75, 0.78, np.nan]]),
        "T": np.array([[270.0, 222.0, 216.0, np.nan]]),
        "p": np.array([[82000.0, 26000.0, 23000.0, np.nan]]),
    }
    emissions = {
        "fuel": np.array([[10.0, 6.0, 12.0, 0.0]]),
        "NOx": np.array([[0.12, 0.08, 0.17, 0.0]]),
        "nvPM_number": np.array([[3e14, 6e14, 9e14, 0.0]]),
        "nvPM_mass": np.array([[7e-5, 3e-5, 4e-5, 0.0]]),
    }
    legs = {"out": {"leg": leg, "em": emissions}}
    cruise = compare_nox_resolution(legs, airline, cruise_only=True)
    airborne = compare_nox_resolution(legs, airline)
    mean_index = NOx_EI(airline.engine, 0.77, 218.0, 24000.0, 0.30)
    assert cruise["fuel"] == pytest.approx(365 * 18.0)
    assert cruise["NOx"] == pytest.approx(365 * 0.25)
    assert cruise["NOx_mean_state"] == pytest.approx(365 * 18.0 * mean_index * 1e-3)
    assert airborne["fuel"] == pytest.approx(365 * 28.0)
    assert airborne["NOx"] == pytest.approx(365 * 0.37)


def test_nox_layer_comparison_weights_by_emitted_mass():
    leg = {"alt": np.array([[3000.0, 8500.0, 10000.0, 0.0]]),
           "em": {"NOx": np.array([[1.0, 1.0, 8.0, 0.0]])}}
    height, fractions = nox_vertical_summary({"out": leg}, *level_28_pressure_edges())
    assert height == pytest.approx(9150.0)
    assert fractions == pytest.approx([0.1, 0.1, 0.8])


def test_lto_fuel_matches_databank():
    # ICAO databank: 374.9 kg of fuel per engine per LTO cycle
    fuel, _, _ = lto_split(PW1100G, 1)
    assert fuel == pytest.approx(374.9, rel=1e-3)


def test_grid_3d_conserves():
    rng = np.random.default_rng(1)
    lat, lon = rng.uniform(-89, 89, 100), rng.uniform(-180, 180, 100)
    alt, val = rng.uniform(0, 12000, 100), rng.uniform(0, 5, 100)
    assert grid_3d(lat, lon, alt, val).sum() == pytest.approx(val.sum())


def test_cubed_sphere_polygons_do_not_wrap():
    # Synthetic C2-like corner grid: every cell must span less than 180 degrees.
    lon_b = np.tile(np.linspace(0, 350, 3)[None, :], (3, 1))[None].repeat(6, axis=0)
    lat_b = np.tile(np.array([-30.0, 0.0, 90.0])[:, None], (1, 3))[None].repeat(6, axis=0)
    polys = cell_polygons(lon_b, lat_b)
    span = polys[..., 0].max(axis=1) - polys[..., 0].min(axis=1)
    assert polys.shape == (6 * 4, 4, 2)
    assert np.all(span < 180.0)


def test_saf_comparison_arithmetic():
    bau = {"usd_total": 100.0, "usd_so2_health": 3.0, "usd_so2_climate": -2.0,
           "usd_soot_climate": 1.0, "usd_contrail": -10.0, "usd_co2": 50.0}
    saf = {"usd_total": 95.0, "usd_so2_health": 0.0, "usd_so2_climate": 0.0,
           "usd_soot_climate": 0.5, "usd_contrail": -10.0, "usd_co2": 50.0}
    d = compare_saf(bau, saf, 0.8, 10.0, fuel_price=1.0)
    assert d["environment"] == pytest.approx(5.0 + 3.0 - 2.0 + 0.5 - 2.0)
    assert d["net"] == pytest.approx(4.5 - 10.0)
    assert d["breakeven_premium"] == pytest.approx(4.5 / 10.0)
    assert d["breakeven_lca"] == pytest.approx(5.5 / 50.0)


def test_saf_health_stress_test_holds_other_benefits_fixed():
    rows = saf_health_sensitivity_rows({"usd_air_quality": 100.0}, {"usd_air_quality": 80.0},
                                       {"net": -55.0})
    _, zero_health, twice_health, break_even = (value for _, value, _ in rows)
    assert (zero_health, twice_health, break_even) == pytest.approx((-75.0, -35.0, 3.75))


def test_sampled_scc_uses_one_epa_emissions_year():
    from qaei.advanced import sample_inputs

    _, impact = sample_inputs(128, np.random.default_rng(2026))
    np.testing.assert_allclose(np.unique(impact["scc"]) * 190.0 / 226.0,
                               [120.0, 190.0, 340.0])
