"""Physics-based fire spread on a grid (cellular automaton, minimum-travel-time propagation).

Each grid cell holds a fuel model, an elevation and (optionally) a weather time series shared by
the whole area. Fire propagates from burning cells to their 16 neighbours following
Huygens' principle: every burning cell is a source of an elementary elliptical fire whose
rate of spread in each direction is given by

    R(theta) = R0 * [ (1 + phi_w) * g(theta) + phi_s(theta) ]

* R0      : Rothermel no-wind, no-slope rate of spread (fuel type + fuel moisture),
* phi_w   : Rothermel wind factor, distributed around the head direction by the
            Anderson (1983) ellipse g(theta) = (1 - e) / (1 - e cos theta),
* phi_s   : Rothermel slope factor, using the slope along the propagation direction (uphill only).

The arrival time of the fire in every cell is the shortest travel time from the ignition cells
(Dijkstra's algorithm on the grid graph). Weather varies hourly: the rates used to leave a cell
are those of the hour at which the fire reaches the cell.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math

import numpy as np

from .rothermel import (FUEL_MODELS, FT_TO_M, dead_fuel_moisture, eccentricity, length_to_breadth,
                        no_wind_spread, slope_coefficient, wind_10m_to_midflame, wind_factor)

try:  # numba makes the propagation ~100x faster; the pure Python version gives the same result
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

NON_BURNABLE = 0

# 16-neighbourhood: (d_row, d_col). Rows go north -> south, columns west -> east.
OFFSETS = np.array([(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1),
                    (-1, -2), (-1, 2), (1, -2), (1, 2), (-2, -1), (-2, 1), (2, -1), (2, 1)], dtype=np.int64)
OFFSET_DIST = np.hypot(OFFSETS[:, 0], OFFSETS[:, 1]).astype(np.float64)
OFFSET_AZIMUTH = np.arctan2(OFFSETS[:, 1], -OFFSETS[:, 0]).astype(np.float64)  # clockwise from north


@dataclass
class Weather:
    """Hourly weather, uniform over the study area."""
    temp_c: np.ndarray
    rh_pct: np.ndarray
    wind_10m_m_s: np.ndarray
    wind_from_deg: np.ndarray       # meteorological convention: direction the wind blows FROM

    @classmethod
    def constant(cls, hours, temp_c=30.0, rh_pct=25.0, wind_10m_m_s=0.0, wind_from_deg=270.0):
        full = lambda v: np.full(hours, float(v))
        return cls(full(temp_c), full(rh_pct), full(wind_10m_m_s), full(wind_from_deg))

    def __len__(self):
        return len(self.temp_c)


@dataclass
class SpreadTables:
    """Rates per (fuel index, hour): everything the propagation kernel needs."""
    r0: np.ndarray          # (n_fuel, n_hours) no-wind no-slope ROS, m/min
    phi_w: np.ndarray       # (n_fuel, n_hours)
    ecc: np.ndarray         # (n_fuel, n_hours) ellipse eccentricity
    phi_s_coef: np.ndarray  # (n_fuel,)  phi_s = coef * tan(slope)^2
    spread_az: np.ndarray   # (n_hours,) direction the fire is pushed TO (radians, clockwise from north)


def build_tables(fuel_codes, weather: Weather, live_moisture=70.0, wind_factor_mult=1.0,
                 wind_dir_offset_deg=0.0, moisture_offset=0.0, ros_factor=1.0) -> SpreadTables:
    """Pre-compute spread rates for each fuel model and each hour.

    fuel_codes[i] is the Anderson fuel model code of fuel index i (index 0 = non-burnable).
    ``ros_factor`` is the single calibration parameter (multiplies all spread rates); the other
    multipliers/offsets are used by the Monte Carlo ensemble.
    """
    n_fuel, n_h = len(fuel_codes), len(weather)
    r0 = np.zeros((n_fuel, n_h))
    phi_w = np.zeros((n_fuel, n_h))
    ecc = np.zeros((n_fuel, n_h))
    phi_s = np.zeros(n_fuel)
    for i, code in enumerate(fuel_codes):
        if code == NON_BURNABLE:
            continue
        fm = FUEL_MODELS[code]
        for h in range(n_h):
            m1 = max(dead_fuel_moisture(weather.temp_c[h], weather.rh_pct[h]) + moisture_offset, 1.0)
            comp = no_wind_spread(fm, m1, m1 + 1, m1 + 2, live_moisture)
            u_mid = wind_10m_to_midflame(weather.wind_10m_m_s[h] * wind_factor_mult, fm)
            r0[i, h] = comp.r0_ft_min * FT_TO_M * ros_factor
            phi_w[i, h] = wind_factor(comp, u_mid)
            ecc[i, h] = eccentricity(length_to_breadth(u_mid))
        phi_s[i] = slope_coefficient(no_wind_spread(fm, 6, 7, 8, live_moisture))
    spread_az = np.deg2rad((weather.wind_from_deg + 180.0 + wind_dir_offset_deg) % 360.0)
    return SpreadTables(r0, phi_w, ecc, phi_s, spread_az)


@njit(cache=True)
def _directional_ros(r0, phi_w, ecc, phi_s_coef, cos_theta, slope_tan):
    g = (1.0 - ecc) / (1.0 - ecc * cos_theta)
    up = slope_tan * slope_tan if slope_tan > 0.0 else 0.0
    return r0 * ((1.0 + phi_w) * g + phi_s_coef * up)


@njit(cache=True)
def _propagate(fuel_idx, elev, cell_size, r0, phi_w, ecc, phi_s_coef, spread_az, step_min,
               ign_rows, ign_cols, ign_times, t_max, offsets, offset_dist, offset_az):
    ny, nx = fuel_idx.shape
    n_h = r0.shape[1]
    arrival = np.full((ny, nx), np.inf)
    heap = [(0.0, 0, 0)]
    heap.pop()
    for i in range(ign_rows.shape[0]):
        r, c, t = ign_rows[i], ign_cols[i], ign_times[i]
        if 0 <= r < ny and 0 <= c < nx and t < arrival[r, c]:
            arrival[r, c] = t
            heapq.heappush(heap, (t, r, c))

    while len(heap) > 0:
        t, r, c = heapq.heappop(heap)
        if t > arrival[r, c] or t > t_max:
            continue
        k = fuel_idx[r, c]
        h = min(int(t // step_min), n_h - 1)
        if h < 0:
            h = 0
        if r0[k, h] <= 0.0:
            continue
        for o in range(offsets.shape[0]):
            dr, dc = offsets[o, 0], offsets[o, 1]
            rr, cc = r + dr, c + dc
            if rr < 0 or rr >= ny or cc < 0 or cc >= nx:
                continue
            kn = fuel_idx[rr, cc]
            if r0[kn, h] <= 0.0:
                continue
            # do not jump over non-burnable cells (roads, rivers, bare rock...)
            if abs(dr) == 2:
                if r0[fuel_idx[r + dr // 2, c], h] <= 0.0 or r0[fuel_idx[r + dr // 2, cc], h] <= 0.0:
                    continue
            elif abs(dc) == 2:
                if r0[fuel_idx[r, c + dc // 2], h] <= 0.0 or r0[fuel_idx[rr, c + dc // 2], h] <= 0.0:
                    continue
            elif dr != 0 and dc != 0:
                if r0[fuel_idx[rr, c], h] <= 0.0 and r0[fuel_idx[r, cc], h] <= 0.0:
                    continue
            d = offset_dist[o] * cell_size
            cos_t = math.cos(offset_az[o] - spread_az[h])
            slope_tan = (elev[rr, cc] - elev[r, c]) / d
            ros_from = _directional_ros(r0[k, h], phi_w[k, h], ecc[k, h], phi_s_coef[k], cos_t, slope_tan)
            ros_to = _directional_ros(r0[kn, h], phi_w[kn, h], ecc[kn, h], phi_s_coef[kn], cos_t, slope_tan)
            nt = t + 0.5 * d / ros_from + 0.5 * d / ros_to
            if nt < arrival[rr, cc]:
                arrival[rr, cc] = nt
                heapq.heappush(heap, (nt, rr, cc))
    return arrival


def simulate(fuel_idx, elev, cell_size, tables: SpreadTables, ign_rows, ign_cols, ign_times=None,
             t_max_min=24 * 60, step_min=60.0):
    """Fire arrival time (minutes after the start of the weather series) for every cell.

    Cells never reached have arrival = inf. ``ign_times`` (minutes) default to 0.
    """
    ign_rows = np.asarray(ign_rows, dtype=np.int64)
    ign_cols = np.asarray(ign_cols, dtype=np.int64)
    ign_times = np.zeros(len(ign_rows)) if ign_times is None else np.asarray(ign_times, dtype=np.float64)
    return _propagate(np.ascontiguousarray(fuel_idx, dtype=np.int64), np.ascontiguousarray(elev, dtype=np.float64),
                      float(cell_size), tables.r0, tables.phi_w, tables.ecc, tables.phi_s_coef,
                      tables.spread_az, float(step_min), ign_rows, ign_cols, ign_times, float(t_max_min),
                      OFFSETS, OFFSET_DIST, OFFSET_AZIMUTH)


def monte_carlo(fuel_idx, elev, cell_size, fuel_codes, weather: Weather, ignition_sampler, n_runs=50,
                t_max_min=24 * 60, wind_dir_sd_deg=15.0, wind_speed_sd=0.2, moisture_sd=1.5,
                live_moisture=70.0, ros_factor=1.0, wind_factor_mult=1.0, seed=0):
    """Ensemble of simulations with perturbed weather, fuel moisture and ignition.

    ``ignition_sampler(rng)`` returns (rows, cols, times) for one run: this is where the uncertainty of
    the observed fire state (detection confidence, geolocation error) enters the model.
    Returns the arrival times of all runs, shape (n_runs, ny, nx).
    """
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(n_runs):
        tables = build_tables(fuel_codes, weather, live_moisture=live_moisture,
                              wind_factor_mult=wind_factor_mult * max(rng.normal(1.0, wind_speed_sd), 0.3),
                              wind_dir_offset_deg=rng.normal(0.0, wind_dir_sd_deg),
                              moisture_offset=rng.normal(0.0, moisture_sd), ros_factor=ros_factor)
        rows, cols, times = ignition_sampler(rng)
        runs.append(simulate(fuel_idx, elev, cell_size, tables, rows, cols, times, t_max_min))
    return np.stack(runs)


def burn_probability(arrivals, t_min):
    """Fraction of ensemble members in which each cell is reached before t_min."""
    return (arrivals <= t_min).mean(axis=0)
