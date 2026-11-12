"""Map output."""

import matplotlib
matplotlib.use("Agg")

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from .gridding import LAT_EDGES, LON_EDGES


def plot_fuelburn(burn_density, path, title=None):
    """Global map of annual fuel burn per unit area (kg km-2) on the 1 degree grid."""
    data = np.ma.masked_less_equal(burn_density, 0.0)
    fig, ax = plt.subplots(figsize=(9, 5), subplot_kw={"projection": ccrs.PlateCarree()})
    im = ax.pcolormesh(LON_EDGES, LAT_EDGES, data, norm=LogNorm(), cmap="viridis",
                       transform=ccrs.PlateCarree())
    ax.set_global()
    ax.coastlines(linewidth=0.5)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.05, shrink=0.8)
    cb.set_label("Annual fuel burn, kg km$^{-2}$")
    if title:
        ax.set_title(title)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
