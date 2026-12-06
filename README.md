# Heathrow to Boston airline impact

This is the AERO70042 coursework model for the legacy airline case. It flies an A321neo with two PW1130G-JM engines and an 80% load factor between Heathrow and Boston, with 365 flights in each direction. The model estimates the annual climate and air quality costs of using Jet A-1 or the SAF specified in the coursework.

## Run the model

From the repository root, pass the directory containing `Emissions`, `GC_Output` and `QAEI_Contrails`.

    python3 main.py path/to/data

The [course input archive](https://drive.google.com/drive/folders/1Q4ZbQyN-yj331aDKt85j2ipwMkhzWJmh) supplies those directories. The model uses the corrected `ATLANTIC` case, the GEOS-Chem baseline, the C48 grid and population, and the twelve months of `ATLANTIC` contrail forcing. The archive goes in a separate input directory.

The coursework's conda command sets up the runtime.

    conda create --name qaei -c conda-forge python=3.12 numpy scipy xarray netCDF4 pandas matplotlib cartopy pycontrails tqdm
    conda activate qaei

The archived run used pycontrails 0.66.1. Cartopy may fetch its coastlines on the first run. With the default 400 Monte Carlo samples the model takes about a minute on the machine used for the report. Set `--samples N` to change the sample count.

Both output directories, `Results_Basic/` and `Results_Advanced/`, contain `numerical.dat` and maps of fuel burn, surface ozone and surface PM2.5. The advanced numerical file gives the cruise-only and above-3,000-ft BAU estimates separately. The advanced maps and NetCDF fuel grid cover the airborne mission, as do the flight profile and Monte Carlo plots.

Run the checks with `python -m pytest` after installing pytest in the environment. The data tests look in `./data` or at the directory set in `QAEI_DATA`. Run `python scripts/compare_methods.py` to repeat the one-at-a-time checks, the three nvPM comparisons on the same trajectory, and the 10, 20 and 40 s integration check. The archived run is in `Results_Advanced/validation.dat`.

## Basic method

The basic calculation treats each leg as still-air cruise at 11 km. It uses the Breguet equation with L/D = 20 and efficiency = 0.30. The 50.1 t operating empty mass comes from the data card's MTOW less maximum fuel and payload. Passenger mass is 100 kg including baggage, and the model carries no cargo. BFFM2 estimates NOx at the mean cruise fuel flow. The basic nvPM indices come from log-log interpolation of the data card at the equivalent sea-level flow. The model distributes the Breguet fuel burn on a one-degree grid.

For air quality, it subtracts the GEOS-Chem baseline from the ATLANTIC run and scales the response by the airline's annual NOx divided by 28.1 Gg. The emissions file integrates to 28.0 Gg, close to the stated reference. The course's 2015 C48 population weights the surface changes before the Tutorial 4 health functions are applied.

The contrail calculation uses the mean forcing per kilometre from the supplied runs in both directions. The annual mean weights each simulated day equally. The numerical files give the monthly means and repeat the annual average with one month omitted at a time. This checks how much any one month drives the result at the supplied departure time. CO2 and NOx are converted to CO2e alongside contrails, using a GWP100 of 34.7 per kg of NOx on an NO2 mass basis.

The health check applies the same exposure-response slopes to each C48 cell before summing, keeping the total population and NOx-scaled concentration fields fixed. The numerical files show the difference from applying the slopes to population-weighted mean exposure. The main health results use the mean-exposure method.

The central valuation uses USD 12.93 million per statistical life and USD 226 per tonne of CO2e, both in 2024 dollars. The VSL scales the [US EPA's 2006 value of USD 7.4 million](https://www.epa.gov/environmental-economics/mortality-risk-valuation) by the [real US GDP per capita](https://fred.stlouisfed.org/series/A939RX0Q048SBEA) ratio `(68788.5 / 54993.5)^0.7` and the [GDP deflator](https://fred.stlouisfed.org/series/A191RD3A086NBEA) ratio `125.587 / 84.071`. The real GDP figures are annual averages of the quarterly series. The basic numerical file also reports a one-at-a-time sensitivity using USD 17.1 million.

## Advanced emissions (Set 1)

The Poll-Schumann model in pycontrails supplies A321neo performance coefficients and an operating empty mass of 48.5 t. The mission runs in 20 s steps starting at 3,000 ft after take-off and ending at 3,000 ft on approach. It climbs at 250/290 kt, cruises at Mach 0.78 with step climbs and descends at three degrees. The start mass includes the trip fuel, 5% contingency and 75 min of reserve. The assumed along-track wind is a 21 m/s tailwind eastbound (Williams, 2016) and a 10 m/s headwind westbound.

The model applies BFFM2 at each step. It calculates nvPM number and mass with MEEM2 using the loss-corrected ICAO databank values for the PW1130G-JM. The loss correction accounts for most of the increase in particle count from the basic run. Fuel goes into a 1 x 1 degree x 100 m grid.

The advanced airborne totals include climb and descent above 3,000 ft. LTO (landing and take-off cycle) fuel and NOx have their own output rows, and LTO fuel is included in the advanced fuel bill. The GEOS-Chem input puts its NOx into a layer at about 8.8 km, while most of the modelled cruise is at 10 to 11 km. The impact calculation scales the supplied response by total NOx and therefore carries that altitude difference as a limitation. The Monte Carlo varies emissions, response, health and valuation parameters and uses the same draw for both fuels.

The advanced numerical file checks the inventory in `ATLANTIC.nc` by layer. It compares the modelled NOx release with the edges of layer 28 at standard sea-level pressure, using the [GEOS-Chem hybrid-grid coefficients](https://geos-chem.readthedocs.io/en/14.7.1/supplemental-guides/vertical-grids.html). The percentages describe where NOx is released. Estimating the response at those heights would require additional GEOS-Chem runs.

A separate check in the advanced numerical file keeps each trajectory and fuel burn fixed and compares stepwise BFFM2 with one set of time-averaged conditions per leg, both for cruise and for all airborne phases above 3,000 ft.

## Fuel switch

The SAF scenario doubles the fuel price, removes sulphur, halves nvPM and reduces NOx by 5%. The main health and climate totals keep the course's pre-computed contrail forcing and use the scaled NOx response for air quality. The SAF comparison separately includes literature estimates for sulphate health effects (Kapadia et al., 2016), aerosol climate effects (Lee et al., 2021) and a contrail forcing sensitivity for halved initial ice crystal numbers (Burkhardt et al., 2018).

The fuel price is USD 99 per barrel, the 2024 IATA average. The GBP results use 1.278 USD per GBP. Dividing the environmental benefit by the conventional fuel bill gives the SAF premium that would break even in each run. A negative threshold means SAF would need to sell at a discount. This comparison excludes any additional life-cycle carbon saving.

The numerical files also vary the benefit of avoided NOx-related deaths. The break-even multiple holds climate, sulphate health effects and the fuel bill fixed.

## Source files

    main.py                  runs the two methods and writes the results
    qaei/constants.py        assumptions, rates and units
    qaei/airline.py          aircraft, engine and airport inputs
    qaei/mission.py          atmosphere, distance and basic cruise fuel
    qaei/emissions.py        fixed fuel indices, BFFM2 and MEEM2
    qaei/gridding.py         route geometry and fuel allocation
    qaei/composition.py      response fields and population weighting
    qaei/contrails.py        formation checks and the forcing conversion
    qaei/impact.py           health, climate and monetary calculations
    qaei/assessment.py       BAU and SAF comparisons and output rows
    qaei/performance.py      time-step flight profile using Poll-Schumann
    qaei/advanced.py         advanced emissions, fuel grid and sampling
    qaei/plotting.py         maps, profiles and uncertainty figures
    scripts/                 sensitivity runs used in the report
    tests/                   course examples and model checks
