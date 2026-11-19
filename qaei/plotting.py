"""Map output."""

import matplotlib
matplotlib.use("Agg")

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from .gridding import LAT_EDGES, LON_EDGES


def plot_fuelburn(burn_density, path, title=None, zoom=(-80.0, 10.0, 30.0, 65.0)):
    """Map of annual fuel burn per unit area (kg km-2) on the 1 degree grid.

    Top panel is the global map; the route is only a few cells wide, so the
    bottom panel repeats it zoomed in on the North Atlantic.
    """
    from matplotlib.ticker import NullFormatter

    data = np.ma.masked_less_equal(burn_density, 0.0)
    norm = LogNorm(vmin=data.min(), vmax=data.max())
    fig = plt.figure(figsize=(9, 8.5))
    ax1 = fig.add_subplot(2, 1, 1, projection=ccrs.PlateCarree())
    ax2 = fig.add_subplot(2, 1, 2, projection=ccrs.PlateCarree())
    for ax in (ax1, ax2):
        im = ax.pcolormesh(LON_EDGES, LAT_EDGES, data, norm=norm, cmap="viridis",
                           transform=ccrs.PlateCarree())
        ax.coastlines(linewidth=0.5)
    ax1.set_global()
    ax2.set_extent(zoom, crs=ccrs.PlateCarree())
    ax2.gridlines(draw_labels=True, linewidth=0.3, color="grey", alpha=0.5)
    cb = fig.colorbar(im, ax=[ax1, ax2], orientation="horizontal", pad=0.06, shrink=0.8)
    cb.ax.xaxis.set_minor_formatter(NullFormatter())
    cb.set_label("Annual fuel burn, kg km$^{-2}$")
    if title:
        ax1.set_title(title)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_profile(legs, path):
    """Altitude and fuel flow against distance for both legs (first sample)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    for key, name, colour in (("out", "LHR-BOS", "tab:blue"), ("back", "BOS-LHR", "tab:red")):
        leg = legs[key]["leg"]
        used = leg["dt"][0] > 0
        s = leg["s"][0][used] * 1e-3
        ax1.plot(s, leg["h"][0][used] / 0.3048 / 100, color=colour, label=name)
        ax2.plot(s, leg["ff"][0][used], color=colour)
    ax1.set_ylabel("Flight level")
    ax1.legend(frameon=False)
    ax2.set_ylabel("Fuel flow, kg s$^{-1}$")
    ax2.set_xlabel("Distance from departure, km")
    ax2.set_ylim(0, None)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_uncertainty(mc, path):
    """Monte Carlo spread of the annual cost and of the SAF net benefit."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    axes[0].hist(mc["cost"] * 1e-6, bins=40, color="tab:grey")
    axes[0].set_xlabel("BAU environmental cost, USD million/yr")
    axes[1].hist(mc["saf_net"] * 1e-6, bins=40, color="tab:green")
    axes[1].axvline(0.0, color="k", lw=0.8)
    axes[1].set_xlabel("SAF net benefit, USD million/yr")
    names = list(mc["shares"])
    axes[2].barh(range(len(names)), [100 * mc["shares"][k] for k in names], color="tab:blue")
    axes[2].set_yticks(range(len(names)), names, fontsize=8)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Share of cost variance, %")
    for ax in axes[:2]:
        ax.set_ylabel("Samples")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def cell_polygons(lon_b, lat_b):
    """Corner coordinates of every cubed-sphere cell, shape (n_cells, 4, 2).

    Each cell's longitudes are made continuous (no 360 degree jump inside a
    cell) and a corner sitting exactly on a pole takes the mean longitude of
    the other three, so polar cells come out as proper quadrilaterals.
    """
    nf, ny, nx = lon_b.shape[0], lon_b.shape[1] - 1, lon_b.shape[2] - 1
    idx = [(0, 0), (0, 1), (1, 1), (1, 0)]
    lon = np.stack([lon_b[:, dj:dj + ny, di:di + nx] for dj, di in idx], axis=-1)
    lat = np.stack([lat_b[:, dj:dj + ny, di:di + nx] for dj, di in idx], axis=-1)
    lon = lon.reshape(-1, 4)
    lat = lat.reshape(-1, 4)

    ref = lon[:, :1]
    lon = ref + (lon - ref + 180.0) % 360.0 - 180.0
    pole = np.abs(lat) > 89.999
    if pole.any():
        others = np.where(pole, np.nan, lon)
        lon = np.where(pole, np.nanmean(others, axis=1, keepdims=True), lon)
    shift = (lon.mean(axis=1, keepdims=True) + 180.0) // 360.0 * 360.0
    return np.stack([lon - shift, lat], axis=-1)


def plot_cubed_sphere(grid, field, path, label, title=None):
    """Global map of a C48 surface field (e.g. a change in surface ozone).

    Every cell is drawn as a polygon from the corner coordinates in
    c48_grid.nc4, plus copies shifted by +/-360 degrees so cells that
    straddle the date line are not lost. The colour scale is symmetric
    about zero, as in the example in the coursework brief.
    """
    from matplotlib.collections import PolyCollection

    polys = cell_polygons(grid["lon_b"], grid["lat_b"])
    values = np.asarray(field).ravel()
    vmax = np.nanmax(np.abs(values))

    fig, ax = plt.subplots(figsize=(9, 5), subplot_kw={"projection": ccrs.PlateCarree()})
    for shift in (-360.0, 0.0, 360.0):
        verts = polys + np.array([shift, 0.0])
        im = PolyCollection(verts, array=values, cmap="RdBu_r", edgecolors="face",
                            linewidths=0.2, transform=ccrs.PlateCarree())
        im.set_clim(-vmax, vmax)
        ax.add_collection(im)
    ax.set_global()
    ax.coastlines(linewidth=0.5)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.05, shrink=0.8)
    cb.set_label(label)
    if title:
        ax.set_title(title)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
