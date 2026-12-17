"""Download and grid the data of the case study (no API key needed).

Sources (see docs/data_sources.md):
* NASA FIRMS yearly country files – active-fire detections (VIIRS S-NPP 375 m, MODIS 1 km)
* Copernicus DEM GLO-30 (AWS open data) – elevation
* ESA WorldCover 2021 v200 (AWS open data) – land cover -> fuel models
* Open-Meteo historical API (ERA5 reanalysis) – hourly weather
* Sentinel-2 L2A (Earth Search STAC, AWS open data) – burned area (dNBR) for validation

Everything is resampled onto one grid in Lambert-93 (EPSG:2154).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
import pandas as pd
import requests
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as warp_transform

from .simulator import Weather

GRID_CRS = "EPSG:2154"

FIRMS_COUNTRY_URL = "https://firms.modaps.eosdis.nasa.gov/data/country/{product}/{year}/{product}_{year}_{country}.csv"
DEM_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{lat}_00_{lon}_00_DEM/"
           "Copernicus_DSM_COG_10_{lat}_00_{lon}_00_DEM.tif")
WORLDCOVER_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                  "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif")
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
STAC_URL = "https://earth-search.aws.element84.com/v1/search"

# ESA WorldCover class -> Anderson fuel model (0 = non-burnable). Choices for Mediterranean France:
WORLDCOVER_CLASSES = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
                      60: "Bare / sparse vegetation", 70: "Snow and ice", 80: "Permanent water",
                      90: "Herbaceous wetland", 95: "Mangroves", 100: "Moss and lichen"}
WORLDCOVER_TO_FUEL = {
    10: 4,    # Mediterranean pine / holm-oak forest with shrub understory -> crown-prone, modelled as FM4
    20: 4,    # garrigue / maquis (tall dense shrubs) -> FM4 chaparral
    30: 1,    # dry grass in August -> FM1 short grass
    40: 8,    # cropland: mostly vineyards -> sparse grass/litter between rows, slows but does not stop the fire
    50: 0, 60: 0, 70: 0, 80: 0, 90: 0, 95: 0,
    100: 1,
}


@dataclass
class Grid:
    transform: rasterio.Affine
    width: int
    height: int
    cell_size: float
    crs: str = GRID_CRS

    @property
    def shape(self):
        return self.height, self.width

    @property
    def bounds(self):
        left, top = self.transform.c, self.transform.f
        return left, top - self.height * self.cell_size, left + self.width * self.cell_size, top

    def rowcol(self, lon, lat):
        """Grid row/col (may fall outside the grid) of WGS84 points."""
        x, y = warp_transform("EPSG:4326", self.crs, np.atleast_1d(lon), np.atleast_1d(lat))
        x, y = np.asarray(x), np.asarray(y)
        cols = np.floor((x - self.transform.c) / self.cell_size).astype(int)
        rows = np.floor((self.transform.f - y) / self.cell_size).astype(int)
        return rows, cols

    def xy(self, rows, cols):
        x = self.transform.c + (np.asarray(cols) + 0.5) * self.cell_size
        y = self.transform.f - (np.asarray(rows) + 0.5) * self.cell_size
        return x, y

    def lonlat_bounds(self):
        left, bottom, right, top = self.bounds
        lon, lat = warp_transform(self.crs, "EPSG:4326", [left, right, left, right], [bottom, bottom, top, top])
        return min(lon), min(lat), max(lon), max(lat)


def make_grid(lon_min, lat_min, lon_max, lat_max, cell_size=100.0, buffer_m=4000.0) -> Grid:
    x, y = warp_transform("EPSG:4326", GRID_CRS, [lon_min, lon_max, lon_min, lon_max],
                          [lat_min, lat_min, lat_max, lat_max])
    left = math.floor((min(x) - buffer_m) / cell_size) * cell_size
    right = math.ceil((max(x) + buffer_m) / cell_size) * cell_size
    bottom = math.floor((min(y) - buffer_m) / cell_size) * cell_size
    top = math.ceil((max(y) + buffer_m) / cell_size) * cell_size
    return Grid(from_origin(left, top, cell_size, cell_size), int((right - left) / cell_size),
                int((top - bottom) / cell_size), cell_size)


def utc(ts) -> pd.Timestamp:
    """Timestamp in UTC (naive inputs are interpreted as UTC)."""
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _download(url, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


# --------------------------------------------------------------------------- fire observations
def load_firms(cache_dir: Path, year=2025, country="France",
               products=("viirs-snpp", "modis")) -> pd.DataFrame:
    """All active-fire detections of one country and year, with a UTC timestamp."""
    frames = []
    for product in products:
        url = FIRMS_COUNTRY_URL.format(product=product, year=year, country=country)
        df = pd.read_csv(_download(url, Path(cache_dir) / f"{product}_{year}_{country}.csv"))
        df["product"] = product
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    hhmm = df["acq_time"].astype(int).astype(str).str.zfill(4)
    df["time_utc"] = pd.to_datetime(df["acq_date"] + " " + hhmm, format="%Y-%m-%d %H%M", utc=True)
    # nominal pixel size at nadir (m): used as the location uncertainty of a detection
    df["pixel_m"] = np.where(df["product"].str.startswith("viirs"), 375.0, 1000.0)
    return df


def select_fire(df, lon_min, lat_min, lon_max, lat_max, start, end):
    sel = df[(df.longitude.between(lon_min, lon_max)) & (df.latitude.between(lat_min, lat_max))
             & (df.time_utc >= utc(start)) & (df.time_utc <= utc(end))]
    return sel.sort_values("time_utc").reset_index(drop=True)


def rasterize_detections(grid: Grid, det: pd.DataFrame, footprint_scale=0.5):
    """Boolean mask of cells covered by the footprint of the detections (disc of radius scale*pixel)."""
    mask = np.zeros(grid.shape, dtype=bool)
    if len(det) == 0:
        return mask
    x, y = warp_transform("EPSG:4326", grid.crs, det.longitude.values, det.latitude.values)
    xx, yy = grid.xy(*np.indices(grid.shape))
    for xi, yi, p in zip(x, y, det.pixel_m.values):
        r = footprint_scale * p
        c0 = int((xi - grid.transform.c) / grid.cell_size)
        r0 = int((grid.transform.f - yi) / grid.cell_size)
        k = int(math.ceil(r / grid.cell_size)) + 1
        rs, re = max(r0 - k, 0), min(r0 + k + 1, grid.height)
        cs, ce = max(c0 - k, 0), min(c0 + k + 1, grid.width)
        if rs >= re or cs >= ce:
            continue
        sub = (xx[rs:re, cs:ce] - xi) ** 2 + (yy[rs:re, cs:ce] - yi) ** 2 <= r * r
        mask[rs:re, cs:ce] |= sub
    return mask


# --------------------------------------------------------------------------- rasters
def _warp_to_grid(url_or_path, grid: Grid, resampling, dtype="float32", nodata=None):
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES"):
        with rasterio.open(url_or_path) as src:
            with WarpedVRT(src, crs=grid.crs, transform=grid.transform, width=grid.width,
                           height=grid.height, resampling=resampling,
                           src_nodata=nodata if nodata is not None else src.nodata) as vrt:
                return vrt.read(1).astype(dtype)


def load_dem(grid: Grid) -> np.ndarray:
    lon_min, lat_min, lon_max, lat_max = grid.lonlat_bounds()
    dem = np.full(grid.shape, np.nan, dtype="float32")
    for lat in range(math.floor(lat_min), math.floor(lat_max) + 1):
        for lon in range(math.floor(lon_min), math.floor(lon_max) + 1):
            tag_lat = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}"
            tag_lon = f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
            url = "/vsicurl/" + DEM_URL.format(lat=tag_lat, lon=tag_lon)
            part = _warp_to_grid(url, grid, Resampling.bilinear, nodata=-32767.0)
            part[part <= -1000] = np.nan
            dem = np.where(np.isnan(dem), part, dem)
    return np.nan_to_num(dem, nan=float(np.nanmin(dem)))


def load_worldcover(grid: Grid) -> np.ndarray:
    lon_min, lat_min, lon_max, lat_max = grid.lonlat_bounds()
    out = np.zeros(grid.shape, dtype="uint8")
    for lat in range(math.floor(lat_min / 3) * 3, math.floor(lat_max / 3) * 3 + 1, 3):
        for lon in range(math.floor(lon_min / 3) * 3, math.floor(lon_max / 3) * 3 + 1, 3):
            tile = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
            part = _warp_to_grid("/vsicurl/" + WORLDCOVER_URL.format(tile=tile), grid, Resampling.mode,
                                 dtype="uint8", nodata=0)
            out = np.where(out == 0, part, out)
    return out


def fuel_index_from_landcover(landcover, mapping=WORLDCOVER_TO_FUEL):
    """Fuel index grid + list of fuel model codes (index 0 = non-burnable)."""
    codes = [0] + sorted({c for c in mapping.values() if c != 0})
    lut = np.zeros(256, dtype=np.int64)
    for wc, fm in mapping.items():
        lut[wc] = codes.index(fm)
    return lut[landcover], codes


# --------------------------------------------------------------------------- weather
def load_weather(lat, lon, start_date, end_date) -> pd.DataFrame:
    params = dict(latitude=lat, longitude=lon, start_date=start_date, end_date=end_date, timezone="GMT",
                  hourly="temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,"
                         "wind_gusts_10m,precipitation", wind_speed_unit="ms")
    r = requests.get(OPEN_METEO_URL, params=params, timeout=60)
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame(h)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time")


def weather_from(df: pd.DataFrame, start, hours) -> Weather:
    sub = df.loc[utc(start).floor("h"):].iloc[:hours]
    return Weather(sub.temperature_2m.to_numpy(float), sub.relative_humidity_2m.to_numpy(float),
                   sub.wind_speed_10m.to_numpy(float), sub.wind_direction_10m.to_numpy(float))


# --------------------------------------------------------------------------- burned area (Sentinel-2)
def _stac_items(bbox, start, end, max_cloud=20, max_items=4):
    body = {"collections": ["sentinel-2-l2a"], "bbox": list(bbox), "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
            "query": {"eo:cloud_cover": {"lt": max_cloud}}, "limit": 100}
    r = requests.post(STAC_URL, json=body, timeout=60)
    r.raise_for_status()
    items = sorted(r.json()["features"], key=lambda it: it["properties"]["eo:cloud_cover"])
    return items[:max_items]


def _reflectance(item, band, grid):
    asset = item["assets"][band]
    info = (asset.get("raster:bands") or [{}])[0]
    scale, offset = info.get("scale", 0.0001), info.get("offset", 0.0)
    dn = _warp_to_grid("/vsicurl/" + asset["href"], grid, Resampling.average, nodata=0)
    refl = dn * scale + offset
    refl[dn == 0] = np.nan
    return refl


def nbr_composite(grid: Grid, start, end, max_cloud=20, max_items=4):
    """Median Normalised Burn Ratio over the least cloudy Sentinel-2 scenes of a period."""
    items = _stac_items(grid.lonlat_bounds(), start, end, max_cloud, max_items)
    stack = []
    for it in items:
        nir, swir = _reflectance(it, "nir", grid), _reflectance(it, "swir22", grid)
        stack.append((nir - swir) / (nir + swir))
    if not stack:
        raise RuntimeError(f"No Sentinel-2 scene with cloud cover < {max_cloud}% between {start} and {end}")
    with np.errstate(all="ignore"):
        return np.nanmedian(np.stack(stack), axis=0), [it["id"] for it in items]
