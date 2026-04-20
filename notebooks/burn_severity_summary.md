# burn_severity.ipynb — Summary

This notebook builds a binary pixel-level classifier that predicts whether a given location burned in the **CZU Aug Lightning Complex fire** (California, August 2020).

---

## Pipeline

### 1. Fire Configuration
Hardcodes the MTBS event ID and ignition date for the CZU fire. Defines `BURNED_THRESHOLD` (minimum MTBS severity class to label as "burned").

### 2. Load MTBS Burn Severity Raster
Reads the fire bundle from `data/mtbs/2020/ca3726212222320200816.zip`. Extracts the fire perimeter shapefile and the **dnbr6 thematic raster** (6-class burn severity at 30 m resolution). Also loads the burn boundary as a vector polygon used to define the spatial extent for all subsequent data fetches.

### 3. Pre-Fire Reflectance (MTBS Fire Bundle)
Locates the MTBS **pre-fire** `*_refl.tif` in the same per-fire download as the severity raster (paired acquisition for dNBR; see [MTBS product descriptions](https://www.mtbs.gov/product-descriptions)). The pre-fire date is taken from the `*_dnbr6*.tif` stem so the correct `*_refl.tif` is chosen when both pre- and post-fire reflectance files are present. Red, NIR, SWIR1, and SWIR2 bands are read using sensor-specific 1-based indices (Landsat OLI vs TM/ETM+ vs Sentinel-2 naming in the filename). Values are treated as fractional reflectance in [0, 1]; if percentiles suggest a DN scale (for example scaled by 10^4), they are rescaled before indices are computed. **NDVI**, **NBR**, and **NDMI** are computed on the reflectance grid, then reprojected to the MTBS severity grid like the other predictors.

### 4. Fetch DEM and Compute Slope + Aspect
Downloads a 30 m **digital elevation model (DEM)** from USGS 3DEP via `py3dep` on first run and caches it locally under `data/cache/.../dem`. Computes **slope in degrees** and **aspect** using `numpy.gradient` with pixel sizes converted to meters. Aspect is encoded as **sin(aspect)** and **cos(aspect)** to handle the circular discontinuity at 0/360 degrees.

> **Digital elevation model:** A DEM is a raster grid where each pixel stores the terrain elevation (in meters) at that location. It is derived from lidar, radar, or stereo imagery surveys. Here it is used to compute surface slope and aspect, which are candidate predictors for burn severity (steeper terrain and certain slope orientations tend to affect fire behavior).

### 5. Align Rasters
Reprojects NDVI, NBR, NDMI, elevation, slope, aspect_sin, and aspect_cos to exactly match the MTBS severity raster's CRS, resolution, and extent using `rasterio.warp.reproject`.

> **CRS (Coordinate Reference System):** A CRS defines how the coordinates in a spatial dataset map to locations on Earth. Different datasets often use different CRSs — for example, MTBS reflectance and severity rasters use Albers Equal Area, while the DEM from 3DEP is in WGS84 geographic coordinates (latitude/longitude). Before pixels from different datasets can be stacked into a feature matrix, they must all refer to the same grid.
>
> **Aligning rasters:** Even when two rasters cover the same area and use the same CRS, their grids may be offset or at different resolutions — pixel (0, 0) of one raster won't correspond to the same ground location as pixel (0, 0) of another. Alignment (here via `rasterio.warp.reproject`) resamples each input raster onto a common grid so that every row/column index refers to the same 30 m ground cell across NDVI, slope, and burn severity. This is a prerequisite for building a flat feature matrix where each row is one pixel.

### 6. Build Feature Matrix
Flattens aligned NDVI, NBR, NDMI, elevation, slope, aspect_sin, and aspect_cos rasters to pixel arrays. Excludes MTBS classes 5 (increased greenness) and 6 (mask). Binary label: severity >= `BURNED_THRESHOLD` -> burned (1), severity < `BURNED_THRESHOLD` -> unburned (0).

### 7. Train and Evaluate Model
Fits a logistic regression (with standardized features) using spatial block cross-validation. Evaluates with precision/recall/F1, Cohen's Kappa, ROC AUC, Brier score, confusion matrices, reliability curves, and predicted burn probability maps.

---

## Data Types

| Data | Source | Format | Resolution | CRS |
|---|---|---|---|---|
| MTBS burn severity | MTBS fire bundle (manual download) | GeoTIFF, int8, 6-class raster | 30 m | Albers Equal Area (EPSG:5070) |
| Fire perimeter | MTBS fire bundle (`*_burn_bndy.shp`) | Shapefile / GeoDataFrame | Vector | Reprojected to WGS84 |
| Pre-fire reflectance | MTBS fire bundle `*_refl.tif` | GeoTIFF, multi-band reflectance | 30 m | Albers Equal Area (EPSG:5070), same as severity |
| Pre-fire NDVI | Derived from red + NIR | Float array in memory | 30 m | Native MTBS reflectance grid, then aligned |
| Pre-fire NBR | Derived from NIR + SWIR2 | Float array in memory | 30 m | Native MTBS reflectance grid, then aligned |
| Pre-fire NDMI | Derived from NIR + SWIR1 | Float array in memory | 30 m | Native MTBS reflectance grid, then aligned |
| DEM | USGS 3DEP via `py3dep` | xarray DataArray -> numpy float | 30 m | WGS84 (EPSG:4326) |
| Elevation | USGS 3DEP DEM values | Float array in memory | 30 m | WGS84 |
| Slope | Derived from DEM via `numpy.gradient` | Float array in memory | 30 m | WGS84 |
| Aspect (sin, cos) | Derived from DEM via `numpy.gradient` + `arctan2` | Float arrays in memory | 30 m | WGS84 |

All inputs are aligned to the MTBS severity raster grid before modeling (Albers Equal Area, 30 m).

---

## Labels
MTBS severity classes are mapped to a binary target using `BURNED_THRESHOLD` (default 2): **burned = {Low, Moderate, High}** (classes >= threshold); **unburned** (classes < threshold). Classes 5 (increased greenness) and 6 (mask) are excluded.
