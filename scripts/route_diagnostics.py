"""Check archived contrail forcing, solar geometry and regional exposure."""

import argparse
from pathlib import Path
import sys

import numpy as np
from pycontrails.physics import geo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import fly_mission  # noqa: E402
from qaei import constants as c  # noqa: E402
from qaei.airline import AIRLINES  # noqa: E402
from qaei.composition import Response  # noqa: E402
from qaei.impact import o3_to_morts, pm25_to_morts  # noqa: E402
from qaei.mission import isa  # noqa: E402


def bootstrap_mean(daily, rng, block=7, samples=10_000):
    """Resample circular week-long blocks to retain short weather persistence."""
    starts = rng.integers(daily.size, size=(samples, int(np.ceil(daily.size / block))))
    indices = (starts[..., None] + np.arange(block)) % daily.size
    draws = daily[indices.reshape(samples, -1)[:, :daily.size]].mean(axis=1)
    return np.percentile(draws, [2.5, 97.5])


def solar_summary(waypoints, departure, speed):
    """Estimate apparent solar time and elevation along a constant-speed track."""
    longitude, latitude = waypoints.T
    lon, lat = np.radians(waypoints.T)
    half_arc = (np.sin(np.diff(lat)/2)**2
                + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(np.diff(lon)/2)**2)
    segment = 2*c.R_EARTH*np.arcsin(np.sqrt(np.clip(half_arc, 0, 1)))
    # Use segment midpoints for daylight fraction without weighting short segments equally.
    distance = np.r_[0.0, np.cumsum(segment)]
    time = departure + (distance/speed).astype('timedelta64[s]')
    theta = geo.orbital_position(time)
    cos_zenith = geo.cosine_solar_zenith_angle(longitude, latitude, time, theta)
    elevation = np.degrees(np.arcsin(np.clip(cos_zenith, -1.0, 1.0)))
    solar_hour = (12.0 + geo.solar_hour_angle(longitude, time, theta)/15.0) % 24.0
    left, right = elevation[:-1], elevation[1:]
    daylight = np.where((left > 0) & (right > 0), 1.0, 0.0)
    crossing = (left > 0) != (right > 0)
    daylight[crossing] = np.maximum(left[crossing], right[crossing]) / np.abs(right[crossing]-left[crossing])
    return solar_hour[0], solar_hour[-1], elevation.min(), elevation.max(), np.average(daylight, weights=segment)


def describe_route(data, airline, rng):
    months = []
    daylight = []
    temperature, _ = isa(11_000.0)
    speed = airline.aircraft.mach * np.sqrt(c.GAMMA*c.R_AIR*temperature)
    for month in range(1, 13):
        with np.load(data/'QAEI_Contrails'/f"{airline.data_name}_{month:02d}.npz") as run:
            months.append(run["ef"] / float(run["distance_in_km"]) / 1e9)
            if month in (1, 4, 7, 10):
                timestamp = run["time"][14]
                utc = timestamp.astype('datetime64[D]') + np.timedelta64(9, 'h')
                daylight.append((timestamp, '09:00 UTC comparison', solar_summary(run['waypoints'], utc, speed)))
                if utc != timestamp:
                    daylight.append((timestamp, 'file clock treated as UTC', solar_summary(run['waypoints'], timestamp, speed)))
    daily = np.concatenate(months)
    lo, hi = bootstrap_mean(daily, rng)
    print(f"\n{airline.data_name}: annual mean {daily.mean():+.3f} GJ/km, 95% block bootstrap [{lo:+.3f}, {hi:+.3f}]")
    print('Monthly:', ' '.join(f'{m.mean():+.2f}' for m in months))
    for stamp, basis, (start, end, lo, hi, light) in daylight:
        print(f"  {stamp} | {basis} | solar time {start:.2f}-{end:.2f} h, "
              f"elevation {lo:+.1f} to {hi:+.1f} deg, daylight {light:.0%}")


def describe_exposure(data):
    legacy = AIRLINES['legacy']
    response = Response(data, legacy.data_name)
    nox = fly_mission(legacy)['NOx'] * c.FLIGHTS_PER_YEAR
    grid = response.grid
    lon = (grid['lon'] + 180) % 360 - 180
    lat = grid['lat']
    weight = response.population / response.population.sum()
    ozone = weight * o3_to_morts(response.surface_ozone(nox)*1e9)
    pm = weight * pm25_to_morts(response.surface_pm(nox))
    print('\nBasic BAU deaths by geographic sector (constant age and baseline risk)')
    sectors = {
        'Asia sector (45-180 E, 5-80 N)': (lon >= 45) & (lat >= 5) & (lat < 80),
        'Europe sector (15 W-45 E, 35-72 N)': (lon >= -15) & (lon < 45) & (lat >= 35) & (lat < 72),
        'N America sector (165-50 W, 15-80 N)': (lon >= -165) & (lon < -50) & (lat >= 15) & (lat < 80),
    }
    sectors['Elsewhere'] = ~np.logical_or.reduce(list(sectors.values()))
    for name, mask in sectors.items():
        print(f'  {name}: ozone {ozone[mask].sum():.3f}, PM2.5 {pm[mask].sum():.3f} deaths/yr')
    for name, field in [('ozone', response.surface_ozone(nox)), ('PM2.5', response.surface_pm(nox))]:
        peak = np.unravel_index(np.argmax(field), field.shape)
        print(f'  {name} concentration peak: {lat[peak]:.1f} N, {lon[peak]:.1f} E')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(2026)
    for airline in AIRLINES.values():
        describe_route(args.data, airline, rng)
    describe_exposure(args.data)


if __name__ == '__main__':
    main()
