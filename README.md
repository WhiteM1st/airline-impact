# airline-impact

Coursework for AERO70042 Quantification of Aerospace Environmental Impact.

The task: take one airline flying one route, one return trip a day for a year, and work out what that does to the climate and to air quality, not just the CO2. Then compare normal jet fuel against SAF.

I went with the legacy airline: A321neo, two PW1100G engines, Heathrow to Boston, 80% load factor.

## Where it's at

Not finished. At the moment `main.py` only gets as far as the emissions and the fuel burn map.

- [x] cruise fuel burn (great circle + Breguet)
- [x] NOx and nvPM from the ICAO databank numbers using BFFM2
- [x] fuel burn on a 1x1 degree grid, `Fuelburn.png`
- [ ] ozone and PM2.5 response, mortalities
- [ ] contrails
- [ ] costs
- [ ] advanced method (contrails)

## Running it

    python3 main.py path/to/data

`path/to/data` is the folder with `Emissions` and `GC_Output` in it, i.e. the QAEI input data from the course Drive folder. It isn't included in this repo. Results go to `Results_Basic/`.

Needs numpy, scipy, xarray, netCDF4, matplotlib and cartopy. The conda line from the coursework sheet covers all of it:

    conda create --name qaei -c conda-forge python=3.12 numpy scipy xarray netCDF4 pandas matplotlib cartopy pycontrails tqdm

The first run needs an internet connection because cartopy fetches the coastline file.

## Layout

    main.py             runs the whole thing
    qaei/constants.py   constants and fixed assumptions, all in one place
    qaei/airline.py     aircraft, engine and airport data from the tutorial data cards
    qaei/mission.py     ISA, great circle distance, Breguet fuel
    qaei/emissions.py   LTO, fixed emission indices, BFFM2 for NOx and nvPM
    qaei/gridding.py    waypoints, cell areas, fuel burn onto the grid
    qaei/contrails.py   saturation pressures, mixing line, SAC, EF to CO2e
    qaei/impact.py      mortality functions, NOx GWP, VSL and SCC
    qaei/plotting.py    maps
    tests/              checks against numbers from the lectures, tutorials and problem sets

Run the tests with `python -m pytest`.

## Assumptions worth knowing about

- Cruise only. The whole flight is at 11 km in the ISA (so -56.5 C), no wind.
- Overall efficiency 0.30, LHV 43.2 MJ/kg.
- OEW isn't on the data card, so I estimate it as MTOW minus max payload minus max fuel. That gives 50.1 t, which is about right for an A321neo.
- No reserve fuel.
- 730 flights a year.
- The humidity term in the BFFM2 NOx correction uses q = 0.
- All three airlines are in `airline.py`, switching is one line at the top of `main.py`.
