# Data sources

All data are open. Model 1 uses two public Kaggle datasets attached as notebook inputs
(`notebooks/01_fire_smoke_detection.ipynb`); Model 2 downloads everything automatically
(`notebooks/02_fire_spread_model.ipynb`). No API key is needed.

## Model 1 – fire and smoke detection

| | D-Fire | Fire and Smoke Detection |
|---|---|---|
| Provider | Gaia Solutions on Demand (de Venâncio et al., 2022) – <https://github.com/gaia-solutions-on-demand/DFireDataset> | Roboflow Universe, Middle East Technical University – <https://universe.roboflow.com/middle-east-tech-university/fire-and-smoke-detection-hiwia> |
| Copy used | Kaggle `sayedgamal99/smoke-fire-detection-yolo` (linked from the official repository) | Kaggle `hussainnasirkhan/fire-and-smoke-detection-dataset` |
| License | CC0 1.0 (public-domain images; public datasets included keep their original terms) | MIT (Kaggle copy) |
| Content | 21,527 images, YOLO labels – 14,122 train / 3,099 val / 4,306 test | YOLO labels; many frames extracted from fire videos |
| Original class order | `0 = smoke`, `1 = fire` | `0 = fire`, `1 = smoke` |
| Time coverage / acquisition | no timestamps nor locations (surveillance cameras and web images) | no timestamps nor locations (video frames, web images) |
| Coordinate reference system | none (image coordinates) | none (image coordinates) |
| Limitations | many urban / indoor fires and web images; no "forest" class | consecutive video frames are very similar (risk of near-duplicates between splits) |

**Merge used for training.** The D-Fire labels are copied and their class ids swapped (0 ↔ 1) so that both datasets
use `0 = fire`, `1 = smoke`. Merged set: 27,545 training images (6,458 backgrounds without fire or smoke) and 4,376
validation images (1,376 backgrounds, 7,863 boxes: 4,297 fire, 3,566 smoke). The merge configuration
(`merged_data.yaml`) and the starting weights are stored in the Kaggle dataset `mbopiu/lamineyaml`.

## Model 2 – fire spread (Corbières wildfire, Aude, 5–7 August 2025)

Study grid: 100-m cells, **Lambert-93 (EPSG:2154)**, 262 × 338 cells (~ 26 × 34 km) around Ribaute.

| Variable | Provider / product | License | Native CRS | Spatial resolution | Time coverage / acquisition | Known limitations |
|---|---|---|---|---|---|---|
| Active-fire detections (fire state, targets) | NASA FIRMS – VIIRS S-NPP 375 m and MODIS (Terra/Aqua) 1 km yearly country files, `firms.modaps.eosdis.nasa.gov/data/country/` | NASA open data (cite FIRMS) | WGS84 (EPSG:4326) | 375 m / 1 km at nadir | 8 passes between 5 Aug 19:47 and 7 Aug 13:05 UTC | coarse pixels; few passes (gaps up to 4.6 h); only fires burning at pass time are seen; NOAA-20/21 not in the country files |
| Elevation → slope | Copernicus DEM GLO-30 (ESA / Airbus), AWS open data `copernicus-dem-30m` | Copernicus DEM licence (free use with attribution) | WGS84 | 30 m | 2011–2015 acquisitions | surface model: includes tree height |
| Land cover → fuel model | ESA WorldCover 2021 v200, AWS open data `esa-worldcover` | CC BY 4.0 | WGS84 | 10 m | 2021 | land cover is not fuel: the mapping to Anderson fuel models is an assumption; no vegetation height or moisture |
| Weather (temperature, humidity, wind speed / direction / gusts, precipitation) | Open-Meteo historical weather API, based on ECMWF ERA5 / ERA5-Land reanalysis | CC BY 4.0 (Open-Meteo), Copernicus licence (ERA5) | WGS84 | ~25 km (ERA5), hourly | 5–8 Aug 2025, hourly | too coarse for local wind channelling and gusts; spatially uniform over the grid; a reanalysis is used as a "perfect forecast" |
| Burned area (validation only) | Sentinel-2 L2A (ESA Copernicus) via the Earth Search STAC API (Element 84, AWS) – dNBR from bands B08 (NIR) and B12 (SWIR) | Copernicus open licence | UTM 31N (EPSG:32631) | 10 / 20 m | before: 18 and 22 Jul 2025; after: 11, 12, 17 and 24 Aug 2025 (tile 31TDH) | only the final scar, not its timing; dNBR threshold (0.27) is a choice |

## Fuel mapping (assumption)

| WorldCover class | Anderson fuel model | Reason |
|---|---|---|
| Tree cover (10) | FM4 – chaparral / tall shrub | Mediterranean pine and holm oak with dense shrub understory, crown-prone in drought |
| Shrubland (20) | FM4 | garrigue and maquis |
| Grassland (30) | FM1 – short grass | cured grass in August |
| Cropland (40) | FM8 – closed timber litter (slow) | vineyards: sparse grass and litter between rows slow the fire without stopping it |
| Built-up, bare, water, wetland (50–95) | non-burnable | |
