# airline-impact

Coursework for AERO70042 Quantification of Aerospace Environmental Impact.

The task: take one airline flying one route, one return trip a day for a year, and work out what that does to the climate and to air quality, not just the CO2. Then compare normal jet fuel against SAF.

I went with the legacy airline: A321neo, two PW1100G engines (PW1130G-JM in the databank), Heathrow to Boston, 80% load factor. My advanced method is set 1, emissions.

## Running it

    python3 main.py path/to/data

`path/to/data` is the QAEI input data folder, i.e. the one with `Emissions`, `GC_Output` and `QAEI_Contrails` in it. It isn't in this repo. The script writes `Results_Basic/` and `Results_Advanced/`, each with `numerical.dat`, `Fuelburn.png`, `Ozone.png` and `PM.png`. The advanced folder also gets the flight profile, the Monte Carlo plot and the 3D fuel grid as netCDF.

It takes about a minute. `--samples N` changes the size of the Monte Carlo (default 400).

Needs numpy, scipy, xarray, netCDF4, pandas, matplotlib, cartopy and pycontrails. The conda line from the coursework sheet covers all of it:

    conda create --name qaei -c conda-forge python=3.12 numpy scipy xarray netCDF4 pandas matplotlib cartopy pycontrails tqdm

The first run needs internet because cartopy downloads its coastlines. I've been running it with pycontrails 0.66.

Tests: `python -m pytest`. Most of them check the code against numbers from the lectures, tutorials and problem sets. `tests/test_data.py` needs the input data and is skipped without it (it looks in `./data` or wherever `QAEI_DATA` points).

`scripts/compare_methods.py` reruns the advanced model with bits switched off. That's where the basic vs advanced comparison in the report comes from.

## What it does

Basic (everything as in the tutorials):

- cruise fuel from the great circle distance and Breguet (L/D 20, overall efficiency 0.30, 11 km ISA, no wind)
- NOx with BFFM2, nvPM by the same log-log interpolation of the data card numbers
- fuel burn onto a 1x1 degree grid
- ozone and PM2.5 from the GEOS-Chem runs: (route run - baseline), scaled linearly by our NOx / 28.1 Gg
- population-weighted exposure with the 2015 population on the C48 grid, then deaths with the log-linear functions from tutorial 4
- CO2 + NOx (GWP100 of 34.7 per kg NO2) and contrails from the supplied pyContrails energy forcing
- money: VSL of 17.1M USD and SCC of 226 USD/t, both 2024 dollars

Advanced (set 1):

- Poll-Schumann performance model (the pycontrails implementation and its A321neo coefficients) flown along the great circle in 20 s steps: climb with a 250/290 kt schedule, cruise at M0.78 on semicircular flight levels with step climbs, 3 degree descent. Start mass is iterated so the aircraft carries trip fuel, 5% contingency and 75 min of reserve.
- An along-track wind: 21 m/s tailwind eastbound (Williams 2016) and 10 m/s headwind westbound (my guess; westbound flights route around the jet).
- BFFM2 NOx at every step instead of once for the mean cruise fuel flow.
- nvPM with MEEM2 (Ahrens et al. 2025, the pycontrails version), using the loss-corrected databank values. The data card numbers aren't loss corrected, which turns out to be the biggest change.
- Fuel gridded at 1 x 1 degree x 100 m.
- A Monte Carlo over the emissions inputs and the rest of the impact chain (atmospheric response, health functions, GWP of NOx, contrail forcing, VSL, SCC at three discount rates), so every number comes with a spread. It also splits the variance between the groups.

SAF scenario (both runs): no sulphur, half the nvPM, 5% less NOx, fuel at twice the price. The pre-computed data only respond to NOx, so the rest is handled with numbers from the literature and kept on separate lines: sulphate deaths per kg SO2 from Kapadia et al. (2016), the GWP100 of SO2 and soot from Lee et al. (2021), and a 20% cut in contrail forcing for halved ice crystal numbers from Burkhardt et al. (2018).

## Assumptions worth knowing about

- 730 flights a year (365 each way), all the same.
- Basic OEW isn't on the data card, so it's MTOW minus max payload minus max fuel = 50.1 t. The advanced run uses the PS database OEW (48.5 t).
- 100 kg per passenger with bags, no cargo.
- The emissions file integrates to 28.0 Gg of NOx, not the 28.1 Gg in the brief. I scale by 28.1 as the brief says; the difference is 0.4%.
- In the GEOS-Chem run for ATLANTIC all the NOx sits in model level 28, which is about 8.8 km. Our aircraft spends most of the flight at 10-11 km. The basic scaling can't do anything about that, so it goes into the uncertainty.
- Contrail forcing per km from the supplied runs is applied to both directions, as the brief suggests, even though the return leg flies at a different time of day.
- LTO emissions aren't in the totals (the brief only asks for cruise); the advanced run prints them separately.
- Jet fuel at 99 USD/barrel (IATA 2024 average), 1.278 USD per GBP.

## Layout

    main.py                  runs everything
    qaei/constants.py        constants and fixed assumptions, all in one place
    qaei/airline.py          aircraft, engine and airport data from the tutorial data cards
    qaei/mission.py          ISA, great circle distance, Breguet
    qaei/emissions.py        LTO, fixed emission indices, BFFM2, MEEM
    qaei/gridding.py         waypoints, cell areas, fuel burn onto the grid
    qaei/composition.py      ozone and PM2.5 from the GEOS-Chem output
    qaei/contrails.py        saturation pressures, SAC, contrail forcing to CO2e
    qaei/impact.py           mortality, GWPs, VSL and SCC
    qaei/assessment.py       BAU and SAF scenarios and the output tables
    qaei/performance.py      the Poll-Schumann mission model
    qaei/advanced.py         advanced emissions, 3D grid, Monte Carlo inputs
    qaei/plotting.py         maps and figures
    scripts/                 extra analysis for the report
    tests/
