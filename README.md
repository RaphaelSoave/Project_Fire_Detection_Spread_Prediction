# Fire Detection and Spread Prediction

**Contributors :** 
Raphael Soave raphael.soave@efrei.net
Matéo Biaut mateo.biaut@efrei.net

**Can we see a wildfire early, and say where it will be in the next hours?**

This project chains two models:

1. **Model 1 – Detection (computer vision).** A YOLO model finds **fire and smoke** in an image or a video frame.
2. **Model 2 – Spread (physics).** A rule-based model, built on the physics of combustion (Rothermel), estimates
   which **100 m cells** may be affected in the next **1, 3 and 6 hours**, from **vegetation, weather and terrain**.

The two are coupled: a detection becomes the (uncertain) starting point of the spread simulation.

Case study: **Corbières Massif wildfire (Ribaute, Aude, France), 5–7 August 2025**, reported as the largest
wildfire in France since 1949.

> **Key principle:** a detection describes what is visible at acquisition time (an *observation*).
> A spread estimate describes a possible future outcome (a *model output*). The two are never mixed:
> an uncertain or non-geolocated detection is never treated as a precise fire front.

## Overview

```mermaid
flowchart LR
    A["Camera image / video frame"] --> B["Model 1: YOLO<br/>fire and smoke boxes"]
    B --> C["Detection record<br/>class, confidence, time,<br/>position, geolocated?"]
    S["Satellite hotspots<br/>(NASA FIRMS)"] --> D
    C --> D["Uncertain ignition<br/>false-alarm risk + position error"]
    V["Vegetation<br/>(ESA WorldCover)"] --> E
    W["Weather<br/>(ERA5, hourly)"] --> E
    T["Terrain<br/>(Copernicus DEM)"] --> E
    D --> E["Model 2: physics<br/>Rothermel + cellular automaton<br/>40 Monte Carlo runs"]
    E --> F["Burn probability map<br/>at +1 h, +3 h, +6 h"]
```

## Results at a glance

| | Result |
|---|---|
| **Model 1** – detection | YOLO11s on 27,545 images from two merged datasets: **mAP@50 = 0.65** on 4,376 validation images; fire and smoke almost never confused (1 %) |
| **Model 2** – physics check | Rothermel spread rates within ±10 % of the reference tables for 7 of 9 fuel types; fire shape under wind matches theory (length/breadth 2.16 vs 2.17) |
| **Model 2** – real fire | While the fire is running, the physics ranks the cells that will burn better than a "distance to the fire" baseline: **AUC 0.94 vs 0.87–0.89** |
| **Coupling** | A single camera detection (not geolocated) 5 h before the first satellite pass gives **AUC 0.81 → 0.96** (baseline 0.67–0.73) |
| **Main limitation** | No fire-fighting in the model: once the fire is contained (night of 6 August) it keeps spreading and the baseline wins |

## Project structure

```
notebooks/01_fire_smoke_detection.ipynb   Model 1 – dataset merge + label fix, YOLO11s training (Kaggle GPU)
notebooks/02_fire_spread_model.ipynb      Model 2 – physics-based spread, Aude case study, coupling (CPU)
src/spread/rothermel.py                   Rothermel spread rate, Anderson fuel models, fuel moisture
src/spread/simulator.py                   Grid cellular automaton (minimum travel time) + Monte Carlo
src/spread/data.py                        Open-data download and 100 m gridding (FIRMS, DEM, WorldCover, ERA5, Sentinel-2)
src/spread/coupling.py                    Detections -> uncertain ignition (observation vs model output)
src/spread/evaluate.py                    IoU, precision/recall, ROC AUC, Brier score
results/model1, results/model2            Metrics and figures
docs/data_sources.md                      Provider, license, CRS, resolution, time coverage, limitations of every source
```

## How to reproduce

Everything runs on **Kaggle** (free) with **open data only – no API key**.

| Notebook | Kaggle settings | Time | Output |
|---|---|---|---|
| `01_fire_smoke_detection.ipynb` | Accelerator **GPU T4**, Internet **on**, inputs: Kaggle datasets `sayedgamal99/smoke-fire-detection-yolo`, `hussainnasirkhan/fire-and-smoke-detection-dataset` and `mbopiu/lamineyaml` (merged data config and starting weights) | ~3.5 h | `runs/fire_smoke_v2` (weights, metrics, figures) |
| `02_fire_spread_model.ipynb` | CPU, Internet **on** | a few minutes | `model2_results.zip` (figures, CSV scores, `metrics.json`) |

1. *Create → New notebook → File → Import notebook* and choose the `.ipynb` file.
2. In the right panel, set the accelerator and turn Internet on.
3. Click **Save Version → Save & Run All (Commit)**: the run continues even if the browser is closed.
4. Download the results from the **Output** tab of the saved version.

Notebook 02 is self-contained: it writes the `src/spread` modules, downloads all the data and saves every figure.

Local installation (optional):

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Model 1 – Fire & smoke detection

Notebook: `notebooks/01_fire_smoke_detection.ipynb` (Kaggle, one Tesla T4, 3.2 h of training).

### Data: two public datasets merged
| Dataset | Kaggle copy | Original class order |
|---|---|---|
| D-Fire (surveillance cameras and web images) | `sayedgamal99/smoke-fire-detection-yolo` | `0 = smoke`, `1 = fire` |
| Fire and Smoke Detection (Roboflow Universe, video frames) | `hussainnasirkhan/fire-and-smoke-detection-dataset` | `0 = fire`, `1 = smoke` |

Merged dataset: **27,545 training images** (6,458 of them without fire or smoke, so that the model also learns what is
*not* a fire) and **4,376 validation images** (1,376 without fire or smoke), with 7,863 validation boxes
(4,297 fire, 3,566 smoke). Final classes: `0 = fire`, `1 = smoke`.

### A data bug we found and fixed
The two datasets number the classes in **opposite order**. In a first training on the merged data, the same class id
meant *smoke* on D-Fire images and *fire* on the others: the model received contradictory labels and detected smoke as
"fire". Renaming the classes after training cannot fix this, because only half of the data was inverted.

The notebook therefore copies the D-Fire labels to `/kaggle/working` and **swaps 0 ↔ 1 before training** (the images
are only linked, not copied). Training and validation batches were checked visually ([example](results/model1/figures/train_batch0.jpg)):
flames are class `0 = fire` and plumes class `1 = smoke` in both sources. Lesson: always check the class order of every dataset before merging.

### Training
YOLO11s (9.4 M parameters) fine-tuned with Ultralytics 8.4, starting from weights previously trained on one of the two
datasets: 30 epochs, 640 px, batch 16, AdamW with a low learning rate (3·10⁻⁴, to keep what was already learned),
weight decay 10⁻³, dropout 0.1. Augmentations: mosaic (turned off for the last 10 epochs), mixup 0.15, colour
(HSV) and scale changes, horizontal flips.

### Results (validation set, best epoch)
| Class | Images | Boxes | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|---|
| fire | 1,823 | 4,297 | 0.680 | 0.613 | 0.654 | 0.299 |
| smoke | 2,530 | 3,566 | 0.696 | 0.591 | 0.639 | 0.340 |
| **all** | **4,376** | **7,863** | **0.688** | **0.602** | **0.647** | **0.320** |

*mAP@50: a detection is correct if its box overlaps the true box by at least 50 %; the average precision is computed
over all confidence thresholds. mAP@50-95 averages stricter overlaps (50 % to 95 %).*

<table><tr>
<td><img src="results/model1/figures/val_batch0_labels.jpg" alt="Validation labels"><br><em>Ground truth</em></td>
<td><img src="results/model1/figures/val_batch0_pred.jpg" alt="Validation predictions"><br><em>Predictions of the model</em></td>
</tr></table>

<table><tr>
<td><img src="results/model1/figures/BoxPR_curve.svg" alt="Precision-recall curve"></td>
<td><img src="results/model1/figures/confusion_matrix_normalized.svg" alt="Normalized confusion matrix"></td>
</tr></table>

**Reading the results**
* **Fire and smoke are almost never confused** (1 % in the confusion matrix): the remaining errors are missed objects
  and false detections on the background (clouds, sunsets, city lights, fog).
* mAP@50-95 is much lower than mAP@50: smoke and flames have **no sharp border**, so the exact extent of a box is
  ambiguous even for the annotators. Smoke scores better at strict overlaps (0.34 vs 0.30) because its boxes are large;
  fire often comes as many small boxes.
* The training curves ([results.svg](results/model1/figures/results.svg)) decrease steadily and the validation mAP
  stops improving after about 25 epochs (0.646 → 0.647): more epochs would bring little.
* The scores are measured on the validation set, which was also used to select the best epoch: they are slightly
  optimistic. The merged validation set mixes very different images (night cameras, drone views, news footage), so the
  scores are not directly comparable with results published on D-Fire alone.

For the coupling, each YOLO box is turned into a **detection record** (`class_name`, `confidence`, `bbox`,
`observed_at`, `lat`/`lon`, `geolocated`), the input of Model 2 (`src/spread/coupling.py`).

## Model 2 – Physics-based fire spread

Notebook: `notebooks/02_fire_spread_model.ipynb`.

### Research question
Given the observed fire state at time *t*, estimate which **100 m cells** of the study area will be affected
during the next **1, 3 or 6 hours**.

### The physical idea
A fire front advances because the flame **heats the vegetation in front of it until it ignites**.
Rothermel (1972) writes this as an energy balance:

$$R = \frac{I_R \, \xi \, (1 + \phi_w + \phi_s)}{\rho_b \, \varepsilon \, Q_{ig}}$$

* **Numerator – heat sent forward.** $I_R$ is the heat released by the burning fuel (reaction intensity) and
  $\xi$ the fraction of it that reaches the unburnt fuel. **Wind** ($\phi_w$) and **slope** ($\phi_s$) tilt the
  flame towards the fuel ahead: more heat reaches it, so the fire goes faster downwind and uphill.
* **Denominator – heat needed to ignite the fuel ahead.** $\rho_b$ is the fuel mass per volume, $\varepsilon$ the
  fraction of each particle that must be heated, and $Q_{ig}$ the energy needed to bring it to ignition.
  **The water in the fuel must be evaporated first**, so $Q_{ig}$ increases with fuel moisture – and moisture also
  reduces $I_R$. Above the *moisture of extinction* the fire stops.

The model is driven only by measurable quantities: what is burning (fuel), how dry it is (temperature and
humidity), the wind and the terrain. **No machine learning and no fitting on the fire.**

### From a spread rate to a map
1. The study area is cut into **100 m cells**; each cell gets a fuel type, a slope and an aspect.
2. Under wind, a fire grows as an **ellipse** (Anderson 1983). From each burning cell, the rate of spread is
   computed in **16 directions**, fastest downwind and uphill.
3. The time for the fire to go from a cell to its neighbour is distance / rate of spread. The **arrival time**
   of the fire in every cell is the fastest path from the ignition (minimum travel time, Dijkstra's algorithm):
   Huygens' principle applied to a fire front. The weather changes every hour.
4. The inputs are uncertain, so the simulation is repeated **40 times** (Monte Carlo) with perturbed wind,
   moisture and ignition. The fraction of runs in which a cell burns before *t + h* is its **burn probability**.

| Component | Physics | Reference |
|---|---|---|
| Rate of spread | Energy balance above, multi-class fuel version | Rothermel (1972), Albini (1976) |
| Fuel | 13 standard fuel models (load, particle surface-to-volume ratio, depth, moisture of extinction) mapped from ESA WorldCover | Anderson (1982) |
| Fuel moisture | Equilibrium moisture of dead fuel from hourly temperature and humidity | Simard (1968) |
| Wind | Rothermel wind factor φ<sub>w</sub>, elliptical fire shape with length/breadth ratio from the midflame wind | Anderson (1983) |
| Slope | Rothermel slope factor φ<sub>s</sub> = 5.275 β<sup>-0.3</sup> tan²θ along the propagation direction | Rothermel (1972) |
| Propagation | Elementary ellipse to the 16 neighbours of each burning cell; arrival time = minimum travel time, hourly weather | Finney (2002) |
| Uncertainty | 40-member Monte Carlo: detections kept with probability = confidence and jittered within their pixel; wind direction ±15°, speed ±20 %, fuel moisture ±1.5 points | |

### Validation of the physics
Before using real data, the model is checked against the literature and against simple situations whose answer is known.

| Test | Simulated | Expected |
|---|---|---|
| Rothermel rate of spread vs Anderson (1982) tables, 9 fuel models | ratio 0.81 – 1.31 (7 of 9 within ±10 %) | 1 |
| Flat ground, no wind | circle (max/min radius = 1.00) | circle |
| Wind 5 m/s: length/breadth ratio of the fire | 2.16 | 2.17 (Anderson 1983) |
| 20° slope | uphill spread 7.6 × downhill | > 1 |
| 60 m firebreak | 0 cells burned beyond | 0 |
| Humid air (70 % RH) vs dry (25 %) | area × 0.01 | < 1 |

![Synthetic scenarios](results/model2/figures/1_synthetic_scenarios.png)

### Case study: Corbières wildfire, 5–7 August 2025
Ignition at Ribaute ≈ 14:20 UTC on 5 August under a north-westerly **Tramontane** wind. Data sources and their
limitations: [docs/data_sources.md](docs/data_sources.md).

![Study area](results/model2/figures/2_study_area.png)

*From left to right: terrain (Copernicus DEM), fuel map derived from ESA WorldCover (mostly shrubland and forest),
burned area measured by Sentinel-2 (dNBR, 11,160 ha) and NASA FIRMS satellite hotspots coloured by time.
The star is the ignition point. The burned area is a 25 km strip elongated along the wind.*

![Weather](results/model2/figures/2_weather.png)

*ERA5 weather. At ignition: wind 8 m/s from 310° (gusts 17 m/s), 32 °C, 22 % relative humidity, dead-fuel
moisture below 5 % – extreme fire conditions. During the night of 5–6 August the wind drops and the humidity rises,
which slows the fire.*

### Run from ignition
![Run from ignition](results/model2/figures/4_run_from_ignition.png)

The deterministic run from Ribaute reproduces the **direction and the extent** of the fire run (north-west →
south-east, ~25 km) but is **slower than reality** during the first hours: with ERA5 winds it covers 46 % of the
area observed at 19:47 UTC.

![Sensitivity](results/model2/figures/4_sensitivity.png)

*Sensitivity analysis (IoU with the observed fire). A 1.5× wind (local channelling and gusts not resolved by the
25 km ERA5 grid) gives the right order of magnitude (simulated / observed area = 1.3 at 19:47 UTC). We keep the
literature values (red box) so that the model is not fitted on the data used to evaluate it.*

### Forecast scores
Scores on the cells **not burning at the forecast time** (does the cell become affected during the horizon?).
Target = FIRMS detections up to *t + h* ∩ Sentinel-2 burned area.
Baseline = distance to the current fire (no physics).
AUC = probability that a cell that burns gets a higher score than a cell that does not (0.5 = random, 1 = perfect).
Brier = mean squared error of the probability (0 = perfect).

| Forecast from | Horizon | Newly affected (ha) | AUC physics | AUC baseline | Brier |
|---|---|---|---|---|---|
| Satellite obs. 5 Aug 19:47 | +1.6 h | 2,188 | **0.937** | 0.872 | 0.076 |
| Satellite obs. 5 Aug 19:47 | +6.2 h | 2,771 | **0.939** | 0.888 | 0.209 |
| Satellite obs. 6 Aug 02:00 | +1.3 h | 267 | 0.899 | **0.943** | 0.064 |
| Satellite obs. 6 Aug 02:00 | +7.3 h | 490 | 0.912 | **0.954** | 0.258 |
| Camera detection 14:30 (not geolocated) | +5.3 h | 6,011 | **0.809** | 0.726 | 0.053 |
| Camera detection 14:30 (not geolocated) | +11.5 h | 8,779 | **0.957** | 0.670 | 0.056 |

The horizons follow the times of the satellite passes, the only observations of the fire.

![Forecast from 19:47](results/model2/figures/5_forecast_05_1947.png)

**Reading the results**
* While the fire is running (afternoon and evening of 5 August) the physics model ranks the cells much
  better than the distance baseline: **wind and slope tell *where* the fire goes**.
* After 02:00 the fire was contained (night, fire-fighting). The model has no suppression, keeps spreading
  and loses against the baseline; it also over-predicts the flanks (low precision of the 50 % area).
* Brier scores grow with the horizon: uncertainty accumulates.

## Coupling detection → spread

Following the subject, **observations and model outputs are kept separate**: a detection is never used as
a precise fire front. A detection record of Model 1 becomes an *uncertain ignition* (`src/spread/coupling.py`):

* with probability 1 − confidence, the detection is a **false alarm** (no fire in that Monte Carlo run);
* the fire is placed at a random point within the **location uncertainty**: 2 km when the image cannot be
  georeferenced (`geolocated=False`), 200 m otherwise; satellite detections are jittered within their pixel.

The maximum burn probability is therefore the detection confidence, and the uncertainty of the position
**spreads** the probability map instead of producing a single over-confident perimeter.

![Coupling](results/model2/figures/6_coupling_geolocated_False.png)

## Limitations and next steps
* No fire-fighting, no spotting (embers), no crown-fire model: the model over-predicts flanks and late spread.
* Weather is a 25 km reanalysis, uniform over the area, used as a perfect forecast; local wind channelling is missed.
* Fuel comes from a land-cover map; vegetation height and live moisture are not measured
  (LiDAR processing, e.g. with Sylva on IGN LiDAR HD point clouds, could improve the fuel description).
* Observations are coarse (375 m – 1 km) and sparse (8 satellite passes); the target is therefore approximate.
* One fire only: the scores are an illustration, not a general validation.
* The camera detection of the case study is illustrative: no public camera footage of this fire gives both position and time.

## References
* Rothermel, R.C. (1972). *A mathematical model for predicting fire spread in wildland fuels*. USDA Forest Service INT-115.
* Albini, F.A. (1976). *Estimating wildfire behavior and effects*. USDA Forest Service INT-30.
* Anderson, H.E. (1982). *Aids to determining fuel models for estimating fire behavior*. USDA Forest Service INT-122.
* Anderson, H.E. (1983). *Predicting wind-driven wild land fire size and shape*. USDA Forest Service INT-305.
* Andrews, P.L. (2018). *The Rothermel surface fire spread model and associated developments*. RMRS-GTR-371.
* Finney, M.A. (2002). Fire growth using minimum travel time methods. *Canadian Journal of Forest Research* 32.
* Simard, A.J. (1968). *The moisture content of forest fuels*. Canadian Forest Service FF-X-14.
* Key, C.H. & Benson, N.C. (2006). Landscape assessment: ground measure of severity (CBI) and remote sensing of severity (NBR). USDA RMRS-GTR-164.
* Ultralytics YOLO documentation – <https://docs.ultralytics.com/modes/train/>, <https://docs.ultralytics.com/guides/model-testing/>
* de Venâncio, P.V.A.B. et al. (2022). An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices. *Neural Computing and Applications* 34 (D-Fire dataset) – <https://github.com/gaia-solutions-on-demand/DFireDataset>
* Fire and Smoke Detection dataset, Roboflow Universe – <https://universe.roboflow.com/middle-east-tech-university/fire-and-smoke-detection-hiwia>
