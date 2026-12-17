"""Coupling between observations (detections) and the spread model.

The spread model never takes a detection as an exact fire front. Each detection becomes an
*uncertain* ignition source:

* it is kept with a probability equal to its confidence (a doubtful detection may be a false alarm),
* its position is drawn inside its location-uncertainty area (satellite pixel, or the ground area
  seen by a camera when the image cannot be georeferenced precisely).

Repeating the simulation with many such draws (Monte Carlo) turns the observation uncertainty into
a burn probability map instead of a single, over-confident fire perimeter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rasterio.warp import transform as warp_transform

from .data import Grid

VIIRS_CONFIDENCE = {"l": 0.5, "n": 0.8, "h": 0.95, "low": 0.5, "nominal": 0.8, "high": 0.95}


def detection_confidence(det: pd.DataFrame) -> np.ndarray:
    """Confidence in [0, 1] of FIRMS detections (VIIRS: l/n/h classes, MODIS: 0-100)."""
    conf = det["confidence"].astype(str).str.lower()
    out = np.empty(len(det))
    for i, c in enumerate(conf):
        out[i] = VIIRS_CONFIDENCE.get(c, None) if c in VIIRS_CONFIDENCE else min(float(c) / 100.0, 1.0)
    return out


def _disc_cells(grid: Grid, x, y, radius):
    """Grid cells whose centre lies within `radius` metres of (x, y)."""
    k = int(np.ceil(radius / grid.cell_size)) + 1
    c0 = int((x - grid.transform.c) / grid.cell_size)
    r0 = int((grid.transform.f - y) / grid.cell_size)
    rr, cc = np.mgrid[r0 - k:r0 + k + 1, c0 - k:c0 + k + 1]
    xc, yc = grid.xy(rr, cc)
    inside = (xc - x) ** 2 + (yc - y) ** 2 <= radius ** 2
    rr, cc = rr[inside], cc[inside]
    ok = (rr >= 0) & (rr < grid.height) & (cc >= 0) & (cc < grid.width)
    return rr[ok], cc[ok]


def satellite_sampler(grid: Grid, det: pd.DataFrame, burnable: np.ndarray, start_min: float,
                      footprint_scale=0.75, jitter_scale=0.25):
    """Ignition sampler from satellite detections (FIRMS) observed before the forecast time.

    Each detection: kept with probability = confidence, centre jittered by N(0, jitter_scale * pixel),
    footprint = disc of radius footprint_scale * pixel.
    """
    x, y = warp_transform("EPSG:4326", grid.crs, det.longitude.values, det.latitude.values)
    x, y = np.asarray(x), np.asarray(y)
    pix = det["pixel_m"].to_numpy(float)
    conf = detection_confidence(det)

    def sample(rng):
        rows, cols = [], []
        keep = rng.random(len(det)) < conf
        for xi, yi, p in zip(x[keep], y[keep], pix[keep]):
            r, c = _disc_cells(grid, xi + rng.normal(0, jitter_scale * p), yi + rng.normal(0, jitter_scale * p),
                               footprint_scale * p)
            rows.append(r); cols.append(c)
        if not rows:
            return np.array([], int), np.array([], int), np.array([])
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        ok = burnable[rows, cols]
        rows, cols = rows[ok], cols[ok]
        return rows, cols, np.full(len(rows), float(start_min))
    return sample


def camera_sampler(grid: Grid, lon: float, lat: float, location_uncertainty_m: float, confidence: float,
                   burnable: np.ndarray, start_min: float, n_points=3):
    """Ignition sampler from one camera detection (e.g. a YOLO smoke/fire box).

    A camera gives a direction, not a precise position: the fire is assumed to be somewhere within
    ``location_uncertainty_m`` of the estimated point. With probability 1 - confidence the detection
    is treated as a false alarm (no fire in that run).
    """
    (x0,), (y0,) = warp_transform("EPSG:4326", grid.crs, [lon], [lat])

    def sample(rng):
        if rng.random() > confidence:
            return np.array([], int), np.array([], int), np.array([])
        rows, cols = [], []
        for _ in range(n_points):
            rad = location_uncertainty_m * np.sqrt(rng.random())
            ang = rng.uniform(0, 2 * np.pi)
            r, c = _disc_cells(grid, x0 + rad * np.sin(ang), y0 + rad * np.cos(ang), grid.cell_size)
            rows.append(r); cols.append(c)
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        ok = burnable[rows, cols]
        return rows[ok], cols[ok], np.full(ok.sum(), float(start_min))
    return sample


def detection_record_to_sampler(record: dict, grid: Grid, burnable: np.ndarray, start_min: float,
                                default_uncertainty_m=2000.0):
    """Turn a detection record of Model 1 into an ignition sampler.

    Records that are not reliably geolocated (``geolocated=False``) get a large location uncertainty.
    """
    unc = record.get("location_uncertainty_m") or (200.0 if record.get("geolocated") else default_uncertainty_m)
    return camera_sampler(grid, record["lon"], record["lat"], unc, float(record["confidence"]), burnable, start_min)
