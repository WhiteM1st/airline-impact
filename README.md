# Heathrow to Boston airline impact

AERO70042 coursework for a daily A321neo return service between Heathrow and Boston. The model compares annual climate and air quality costs for Jet A-1 and SAF. Set 1 uses Poll-Schumann performance, stepwise BFFM2 and MEEM2.

## Run the model

```sh
conda env create -f environment.yml
conda activate qaei
python3 main.py path/to/data
```

Run from the repository root. Use `python` if `python3` is unavailable. The environment pins pycontrails 0.66.1. The model defaults to 2,048 paired Monte Carlo samples. Change this with `--samples N`.

## Course inputs

Use the corrected ATLANTIC files from the [course input archive](https://drive.google.com/drive/folders/1Q4ZbQyN-yj331aDKt85j2ipwMkhzWJmh).

```text
data/
  Emissions/ATLANTIC.nc
  GC_Output/atlantic_data_v2.npz
  GC_Output/base_data_v2.npz
  GC_Output/c48_grid.nc4
  GC_Output/Population_2015_c48.nc
  QAEI_Contrails/ATLANTIC_01.npz through ATLANTIC_12.npz
```

## Results and checks

Advanced impacts cover flight above 3,000 ft. The advanced SAF fuel bill also includes landing and take-off fuel.

- [`Results_Basic/`](Results_Basic/) and [`Results_Advanced/`](Results_Advanced/) hold `numerical.dat` and the fuel burn, ozone and PM2.5 maps. The advanced folder also holds the 3D fuel grid, flight profiles, uncertainty plot and [`validation.dat`](Results_Advanced/validation.dat).
- Run `python -m pytest` for the tests. Set `QAEI_DATA` if the inputs are outside `data/`.
- `python scripts/compare_methods.py` prints the flight and PSFlight reference checks archived in `validation.dat`.
- `python scripts/route_diagnostics.py path/to/data` reproduces the contrail and exposure checks in `route_diagnostics.dat`. It also reads the `EUR` and `LONG` contrail archives.
- `python scripts/report_figures.py path/to/data path/to/report/figures` builds the three report figures from the completed run.
