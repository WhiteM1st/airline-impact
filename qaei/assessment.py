"""Putting the pieces together: BAU and SAF scenarios, costs, and the output rows."""

import numpy as np

from . import constants as c
from . import contrails
from .impact import assess, available_seat_km, gbp_per_ask


class Contrails:
    """Contrail forcing from the supplied pyContrails runs, scaled to our route length."""

    def __init__(self, data_dir, data_name):
        self.ef, self.data_distance = contrails.load_contrail_ef(
            data_dir / "QAEI_Contrails", data_name)
        self.warming, self.cooling = contrails.contrail_fractions(self.ef)
        # Mean forcing per flight-km, split into warming and cooling flights
        self.per_km_warm = np.where(self.ef > 0, self.ef, 0.0).mean() / self.data_distance
        self.per_km_cool = np.where(self.ef < 0, self.ef, 0.0).mean() / self.data_distance

    @property
    def per_km(self):
        return self.per_km_warm + self.per_km_cool

    def annual(self, distance_km, flights, warm=1.0, cool=1.0, factor=1.0):
        """Annual energy forcing (J). warm/cool scale the two parts (Monte Carlo)."""
        return factor * (warm * self.per_km_warm + cool * self.per_km_cool) * distance_km * flights


def saf_emissions(annual):
    """Annual emissions with the brief's SAF: no sulphur, half the particles, 5% less NOx."""
    saf = dict(annual)
    saf["NOx"] = annual["NOx"] * c.SAF_NOX_FACTOR
    saf["nvPM_number"] = annual["nvPM_number"] * c.SAF_NVPM_FACTOR
    saf["nvPM_mass"] = annual["nvPM_mass"] * c.SAF_NVPM_FACTOR
    saf["SO2"] = annual["SO2"] * c.SAF_FSC / c.FSC
    return saf


def scenario(annual, sensitivity, contrail_ef, fuel_kg, p=None, fuel_price=c.JET_FUEL_USD_PER_KG):
    out = assess(annual, sensitivity, contrail_ef, p)
    out["fuel_cost"] = fuel_kg * fuel_price
    return out


def compare_saf(bau, saf, contrail_factor, fuel_kg, fuel_price=c.JET_FUEL_USD_PER_KG):
    """Benefits (positive = good) and costs of switching to SAF, USD per year.

    'brief' is what the basic tools can see: the NOx-driven ozone and PM2.5
    deaths and the NOx climate term. The other lines are literature-based
    adjustments for things the pre-computed data cannot represent.
    """
    d = {}
    d["brief"] = bau["usd_total"] - saf["usd_total"]
    d["sulphate_health"] = bau["usd_so2_health"] - saf["usd_so2_health"]
    d["sulphate_climate"] = bau["usd_so2_climate"] - saf["usd_so2_climate"]
    d["soot_climate"] = bau["usd_soot_climate"] - saf["usd_soot_climate"]
    d["contrail"] = bau["usd_contrail"] * (1.0 - contrail_factor)
    d["environment"] = (d["brief"] + d["sulphate_health"] + d["sulphate_climate"]
                        + d["soot_climate"] + d["contrail"])
    d["extra_fuel_cost"] = (c.SAF_PRICE_FACTOR - 1.0) * fuel_kg * fuel_price
    d["net"] = d["environment"] - d["extra_fuel_cost"]
    # Life-cycle CO2 cut that SAF would need to deliver for the switch to pay
    d["breakeven_lca"] = np.clip(-d["net"] / bau["usd_co2"], 0.0, None)
    return d


def result_rows(prefix, annual, res, seats, distance_km, flights):
    """Output rows shared by the basic and advanced runs."""
    ask = available_seat_km(seats, distance_km, flights)
    rows = [
        ("Annual fuel burn", annual["fuel"], "kg"),
        ("Annual CO2 emissions", annual["CO2"], "kg"),
        ("Annual NOx emissions (NO2 basis)", annual["NOx"], "kg"),
        ("Annual nvPM emissions (number)", annual["nvPM_number"], "particles"),
        ("Annual nvPM emissions (mass)", annual["nvPM_mass"], "kg"),
        ("Annual SO2 emissions", annual["SO2"], "kg"),
        ("Change in global ozone burden", res["ozone_burden"] * 1e-9, "Tg"),
        ("Mean change in total ozone column", res["ozone_column"] * 1e3, "mDU"),
        ("Population-weighted change in surface ozone", res["sfc_ozone"] * 1e3, "pptv"),
        ("Population-weighted change in surface PM2.5", res["sfc_pm"] * 1e3, "ng m-3"),
        ("Ozone mortalities", res["deaths_o3"], "deaths/yr"),
        ("PM2.5 mortalities", res["deaths_pm"], "deaths/yr"),
        ("Total mortalities (ozone + PM2.5)", res["deaths_o3"] + res["deaths_pm"], "deaths/yr"),
        ("Climate impact of CO2", res["co2e_co2"] * 1e-3, "tCO2e"),
        ("Climate impact of NOx", res["co2e_nox"] * 1e-3, "tCO2e"),
        ("Climate impact of NOx and CO2", (res["co2e_co2"] + res["co2e_nox"]) * 1e-3, "tCO2e"),
        ("Climate impact of contrails", res["co2e_contrail"] * 1e-3, "tCO2e"),
        ("Cost of CO2", res["usd_co2"], "USD2024/yr"),
        ("Cost of NOx (climate)", res["usd_nox"], "USD2024/yr"),
        ("Cost of contrails", res["usd_contrail"], "USD2024/yr"),
        ("Cost of climate impacts", res["usd_climate"], "USD2024/yr"),
        ("Cost of ozone mortalities", res["usd_o3"], "USD2024/yr"),
        ("Cost of PM2.5 mortalities", res["usd_pm"], "USD2024/yr"),
        ("Cost of air quality impacts", res["usd_air_quality"], "USD2024/yr"),
        ("Total environmental cost", res["usd_total"], "USD2024/yr"),
        ("Total environmental cost (GBP)", res["usd_total"] * c.GBP_PER_USD, "GBP/yr"),
        ("Environmental cost per available seat-km", gbp_per_ask(res["usd_total"], ask), "GBP/ASK"),
        ("Climate share of environmental cost", 100 * res["usd_climate"] / res["usd_total"], "%"),
        ("Fuel cost", res["fuel_cost"], "USD2024/yr"),
        ("Memo: sulphate PM2.5 mortalities (not in totals)", res["deaths_so2"], "deaths/yr"),
        ("Memo: sulphate aerosol climate effect (not in totals)", res["co2e_so2"] * 1e-3, "tCO2e"),
        ("Memo: soot aerosol climate effect (not in totals)", res["co2e_soot"] * 1e-3, "tCO2e"),
    ]
    return [(f"{prefix}{label}", value, unit) for label, value, unit in rows]


def saf_rows(d):
    return [
        ("SAF benefit seen by the basic tools (NOx chain)", d["brief"], "USD2024/yr"),
        ("SAF benefit, sulphate PM2.5 deaths avoided", d["sulphate_health"], "USD2024/yr"),
        ("SAF benefit, sulphate cooling lost", d["sulphate_climate"], "USD2024/yr"),
        ("SAF benefit, soot warming avoided", d["soot_climate"], "USD2024/yr"),
        ("SAF benefit, contrail change (fewer ice crystals)", d["contrail"], "USD2024/yr"),
        ("SAF total environmental benefit", d["environment"], "USD2024/yr"),
        ("SAF extra fuel cost", d["extra_fuel_cost"], "USD2024/yr"),
        ("SAF net benefit (benefit - extra fuel cost)", d["net"], "USD2024/yr"),
        ("Life-cycle CO2 cut needed for SAF to break even", 100 * d["breakeven_lca"], "%"),
    ]


def write_numerical(path, sections):
    """Write labelled results as 'label = value unit', grouped under '#' headings."""
    width = max(len(label) for _, rows in sections for label, _, _ in rows)
    with open(path, "w") as f:
        for title, rows in sections:
            f.write(f"# {title}\n")
            for label, value, unit in rows:
                f.write(f"{label:<{width}} = {float(value): .6e} {unit}\n")
            f.write("\n")
