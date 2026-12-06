"""Define the two fuel scenarios and write their annual results."""

import numpy as np

from . import constants as c
from . import contrails
from .impact import assess, available_seat_km, gbp_per_ask


class Contrails:
    """Read the supplied contrail forcing and express it per flight-kilometre."""

    def __init__(self, data_dir, data_name):
        monthly = contrails.load_monthly_contrail_ef(
            data_dir / "QAEI_Contrails", data_name)
        self.monthly_per_km = [days.mean() for days in monthly]
        self.days_per_month = np.array([days.size for days in monthly])
        daily = np.concatenate(monthly)
        self.warming, self.cooling = contrails.contrail_fractions(daily)
        # Use all days for both signed terms, including zero-forcing days.
        self.per_km_warm = np.maximum(daily, 0.0).mean()
        self.per_km_cool = np.minimum(daily, 0.0).mean()

    @property
    def per_km(self):
        return self.per_km_warm + self.per_km_cool

    def forcing_without_each_month(self):
        """Mean daily forcing (J/km) after dropping each month in turn."""
        month_totals = self.days_per_month * self.monthly_per_km
        return (month_totals.sum() - month_totals) / (self.days_per_month.sum() - self.days_per_month)

    def annual(self, distance_km, flights, warm=1.0, cool=1.0, factor=1.0):
        """Return annual forcing (J), with separate multipliers for warming and cooling."""
        return factor * (warm * self.per_km_warm + cool * self.per_km_cool) * distance_km * flights


def saf_emissions(annual):
    """Set sulphur to zero, halve nvPM and reduce annual NOx by 5%."""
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
    """Compare the environmental benefit and extra fuel cost in USD per year.

    The course model accounts for NOx-driven ozone, PM2.5 and climate
    effects. Literature factors estimate the changes in sulphate, soot and
    contrails. A positive benefit means lower environmental cost.
    """
    d = {}
    d["brief"] = bau["usd_total"] - saf["usd_total"]
    d["sulphate_health"] = bau["usd_so2_health"] - saf["usd_so2_health"]
    d["sulphate_climate"] = bau["usd_so2_climate"] - saf["usd_so2_climate"]
    d["soot_climate"] = bau["usd_soot_climate"] - saf["usd_soot_climate"]
    d["contrail"] = bau["usd_contrail"] * (1.0 - contrail_factor)
    d["environment"] = (d["brief"] + d["sulphate_health"] + d["sulphate_climate"]
                        + d["soot_climate"] + d["contrail"])
    jet_fuel_bill = fuel_kg * fuel_price
    d["extra_fuel_cost"] = (c.SAF_PRICE_FACTOR - 1.0) * jet_fuel_bill
    d["net"] = d["environment"] - d["extra_fuel_cost"]
    d["breakeven_premium"] = d["environment"] / jet_fuel_bill
    # Express the remaining cost as a fraction of BAU combustion CO2 cost.
    d["breakeven_lca"] = np.clip(-d["net"] / bau["usd_co2"], 0.0, None)
    return d


def saf_health_sensitivity_rows(bau, saf, delta):
    """Stress-test the benefit of avoided NOx-related deaths alone."""
    health_benefit = bau["usd_air_quality"] - saf["usd_air_quality"]
    rows = [
        ("SAF benefit from avoided NOx-related deaths", health_benefit, "USD2024/yr"),
        ("SAF net benefit with no NOx-related health gain", delta["net"] - health_benefit, "USD2024/yr"),
        ("SAF net benefit with twice the NOx-related health gain",
         delta["net"] + health_benefit, "USD2024/yr"),
    ]
    if health_benefit > 0:
        rows.append(("Multiple of NOx-related health gain at break-even",
                     1.0 - delta["net"] / health_benefit, "times"))
    return rows


def result_rows(prefix, annual, res, seats, distance_km, flights):
    """Format the same annual quantities for basic and advanced output."""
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
        ("SAF price premium at break-even", 100 * d["breakeven_premium"], "%"),
        ("Life-cycle CO2 cut needed for SAF to break even", 100 * d["breakeven_lca"], "%"),
    ]


def write_numerical(path, sections):
    """Write units and values as 'label = value unit' under section headings."""
    width = max(len(label) for _, rows in sections for label, _, _ in rows)
    with open(path, "w", encoding="utf-8", newline="\r\n") as f:
        for index, (title, rows) in enumerate(sections):
            if index:
                f.write("\n")
            f.write(f"# {title}\n")
            for label, value, unit in rows:
                f.write(f"{label:<{width}} = {float(value): .6e} {unit}\n")
