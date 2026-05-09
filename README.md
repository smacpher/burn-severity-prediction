# Burn severity prediction (baseline) — CZU Lightning Complex (2020)

This repo explores how far a **simple baseline model (Logistic Regression)** can go on a **simplified wildfire burn-severity task**: predict **burned vs. unburned** at 30 m resolution using only **pre-fire** covariates like surface reflectance (i.e. greenness) derived from satellite imagery and topographical data like slope, elevation, and aspect.

This work builds on prior research in burn severity modeling and is **not making novel contributions** (see the [**writeup**](paper/paper.pdf) for references). I was motivated to learn about ways machine learning can be used to improve wildfire management.

See the:
- [**writeup**](paper/paper.pdf);
- and [**notebook**](notebooks/burn_severity.ipynb);

for details.

## Why work on something like this?

Wildfire policy in California is increasingly focused on proactive land stewardship (e.g., prescribed and cultural burning), but deciding **where** to treat is resource-intensive and often guided by coarse heuristics (like the last time an area was burned). Pre-fire satellite imagery and topography might provide a more accurate, scalable way to estimate where fire is more likely to burn, and what areas are at risk for burning more severely, which could help prioritize limited treatment capacity. (See the [**writeup**](paper/paper.pdf) for a longer discussion.)

<img src="paper/figures/readme/fig_severity_maps.png" width="900" alt="MTBS severity and derived burned/unburned labels" />

## What this does

Using the CZU Aug Lightning Complex Fire (Santa Cruz Mountains; ignited Aug 16, 2020) as a single-fire case study, the pipeline:

- **Labels (ground truth)**: MTBS thematic burn severity, collapsed to **binary**  
  - burned \(=\) Low / Moderate / High \(>= 2\)  
  - unburned \(=\) Unburned/Low \(= 1\)  
  - dataset size: **387,943 pixels** with **90.5% burned / 9.5% unburned**
- **Computes pre-fire features (7 total)**: Landsat 8 surface reflectance indices **NDVI, NBR, NDMI** + DEM-derived **elevation, slope, sin(aspect), cos(aspect)**
- **Trains a simple model**: standardized **logistic regression**
- **Evaluates the model**: using **5-fold spatial block cross-validation** (449 disjoint ~960 m × 960 m blocks; `GroupKFold`)

## Metrics

At the default 0.50 threshold:

- **Accuracy**: **91.8%** (high due to class imbalance)
- **Balanced accuracy**: **61.7%**
- **Unburned recall**: **24.4%**

After threshold tuning (selecting **0.77** via a threshold sweep on held-out CV predictions):

- **Balanced accuracy**: **69.9%**
- **Unburned recall**: **45.5%**

This can be improved substantially. This project was more of a sanity-check to show that **pre-fire satellite + topographical features carry some signal** useful for predicting future burn severity.

## Project highlights

- **Spatial cross-validation (not random CV)**: pixels close together are highly correlated, so random splits can look overly optimistic. This project uses **spatial block CV** (449 disjoint ~960 m × 960 m blocks; `GroupKFold`) so each test fold is made of **contiguous regions the model never saw during training**.

  <img src="paper/figures/readme/fig_cv_folds.png" width="900" alt="Spatial block cross-validation folds" />

  <img src="paper/figures/readme/fig_cv_union.png" width="420" alt="Union of CV folds (each block appears in test set once)" />

- **Threshold tuning to squeeze performance from a simple model**: rather than taking the default 0.50 cutoff, the notebook sweeps thresholds and selects **0.77** from held-out CV predictions, improving minority-class (unburned) recall substantially while keeping the model interpretable.

  <img src="paper/figures/readme/fig_threshold_sweep.png" width="700" alt="Threshold sweep showing balanced accuracy and related metrics" />

- **All inputs are pre-fire and widely available**: features come from **Landsat 8 surface reflectance** (NDVI/NBR/NDMI) and a **USGS DEM** (elevation/slope/aspect), so the approach is framed as **proactive risk mapping** rather than post-fire assessment.

  <img src="paper/figures/readme/fig_prefire_indices.png" width="900" alt="Pre-fire spectral indices: NDVI, NBR, NDMI" />

  <img src="paper/figures/readme/fig_dem_slope_aspect.png" width="900" alt="Topographic features: elevation, slope, aspect" />

- **Logistic regression is (somewhat) interpretable**: logistic regression coefficients provide a straightforward view into which covariates are most associated with burned vs. unburned outcomes (as a baseline to compare against more complex models). Standardized coefficients fit on **all data** (see writeup):

  | Feature | Standardized coefficient |
  | --- | ---: |
  | NBR | 4.91 |
  | NDMI | −3.63 |
  | Elevation | 0.98 |
  | NDVI | −0.94 |
  | Slope | 0.48 |
  | cos(aspect) | −0.40 |
  | sin(aspect) | −0.11 |

## How to reproduce

- Open and run `notebooks/burn_severity.ipynb`
- The notebook downloads/loads inputs, constructs the feature matrix, runs spatial CV, and regenerates paper-quality figures in `paper/figures/`.

## Scope / limitations

- **Single-fire study**: trained + evaluated on one event (CZU 2020), so generalization across vegetation types, regions, and weather regimes is untested.
- **Binary framing**: collapses burn severity into burned vs. unburned (useful for a baseline; less informative than multiclass severity).
- **Baseline model**: logistic regression is intentionally simple; future work might include multi-fire training and non-linear models.

## Contact

If you work in this space and have suggestions for improvement or just want to chat, do reach out!
