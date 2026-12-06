"""Build the three report figures from the pinned code and course inputs."""

import argparse
from pathlib import Path
import shutil
import sys

import cartopy.crs as ccrs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.collections import PolyCollection
from matplotlib.ticker import NullFormatter
import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import AIRLINE, fly_mission  # noqa: E402
from qaei import constants as c  # noqa: E402
from qaei.advanced import fly_year  # noqa: E402
from qaei.airline import AIRLINES  # noqa: E402
from qaei.composition import Response, level_28_pressure_edges  # noqa: E402
from qaei.gridding import LAT_EDGES, LON_EDGES, calc_area  # noqa: E402
from qaei.mission import isa  # noqa: E402
from qaei.plotting import cell_polygons  # noqa: E402


def profile_figure(airline, results, output):
    legs, _ = fly_year(airline)
    fig = plt.figure(figsize=(9.0, 2.60), layout='constrained')
    gs = fig.add_gridspec(1, 2)
    profile = fig.add_subplot(gs[0, 0])
    for key, label in [('out', 'LHR–BOS'), ('back', 'BOS–LHR')]:
        leg = legs[key]['leg']
        used = leg['dt'][0] > 0
        profile.plot(leg['s'][0, used]/1000, leg['h'][0, used]/30.48, label=label)
    altitude = np.arange(0.0, 13_001.0, 10.0)
    _, pressure = isa(altitude)
    layer = np.interp(np.mean(level_28_pressure_edges()), pressure[::-1], altitude[::-1])
    profile.axhline(layer/30.48, color='0.45', lw=1, ls='--', label='Reference NOₓ layer')
    profile.set(xlabel='Distance from departure (km)', ylabel='Flight level')
    profile.set_title('(a) Flight profiles', loc='left')
    profile.legend(loc='lower center', fontsize=8, frameon=False)
    with xr.open_dataset(results/'Fuelburn_3d.nc') as dataset:
        density = dataset['fuel_burn'].sum('altitude').values / (calc_area()*1e-6)
    map_ax = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
    density = np.ma.masked_less_equal(density, 0.0)
    mesh = map_ax.pcolormesh(LON_EDGES, LAT_EDGES, density, cmap='viridis',
                             norm=LogNorm(vmin=density.min(), vmax=density.max()))
    map_ax.set_extent((-80, 10, 30, 65))
    map_ax.coastlines(linewidth=0.45)
    map_ax.set_title('(b) Annual fuel burn', loc='left')
    scale_ax = map_ax.inset_axes([0.0, -0.19, 1.0, 0.075])
    ticks = [value for value in (2, 5, 10, 20) if density.min() <= value <= density.max()]
    scale = fig.colorbar(mesh, cax=scale_ax, orientation='horizontal', label='kg km$^{-2}$',
                         ticks=ticks, format='%g')
    scale.ax.xaxis.set_minor_formatter(NullFormatter())
    fig.savefig(output, dpi=240, bbox_inches='tight', pad_inches=0.07)
    plt.close(fig)


def composition_figure(data, airline, output):
    response = Response(data, airline.data_name)
    nox = fly_mission(airline)['NOx'] * c.FLIGHTS_PER_YEAR
    polys = cell_polygons(response.grid['lon_b'], response.grid['lat_b'])
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 2.55), layout='constrained',
                             subplot_kw={'projection': ccrs.PlateCarree()})
    fields = [('(a) Surface ozone', response.surface_ozone(nox)*1e12, 'pptv', 0.20, '%.1f'),
              ('(b) Surface PM₂.₅', response.surface_pm(nox)*1e3, 'ng m$^{-3}$', 0.04, '%.2f')]
    for ax, (title, field, units, vmax, tick_format) in zip(axes, fields):
        values = field.ravel()
        for shift in (-360.0, 0.0, 360.0):
            collection = PolyCollection(polys + np.array([shift, 0.0]), array=values,
                                        cmap='RdBu_r', edgecolors='face', linewidth=0.2)
            collection.set_clim(-vmax, vmax)
            ax.add_collection(collection)
        ax.set_global()
        ax.coastlines(linewidth=0.45)
        ax.set_title(title, loc='left')
        fig.colorbar(collection, ax=ax, orientation='horizontal', label=units,
                     shrink=0.82, ticks=np.linspace(-vmax, vmax, 5), format=tick_format,
                     extend='both' if np.max(np.abs(values)) > vmax else 'neither')
    fig.savefig(output, dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--results', type=Path, default=Path('Results_Advanced'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    airline = AIRLINES[AIRLINE]
    profile_figure(airline, args.results, args.output/'fig1_profile.png')
    shutil.copyfile(args.results/'Uncertainty.png', args.output/'fig2_uncertainty.png')
    composition_figure(args.data, airline, args.output/'fig3_maps.png')


if __name__ == '__main__':
    main()
