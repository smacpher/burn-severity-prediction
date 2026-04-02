# burn_severity.ipynb — Summary

This notebook builds a binary pixel-level classifier that predicts whether a given location burned in the **CZU Aug Lightning Complex fire** (California, August 2020).

---

## Pipeline

### 1. Fire Configuration
Hardcodes the MTBS event ID and ignition date for the CZU fire.

### 2. Load MTBS Burn Severity Raster
Reads the fire bundle from `data/mtbs/2020/ca3726212222320200816.zip`. Extracts the fire perimeter shapefile and the **dnbr6 thematic raster** (6-class burn severity at 30 m resolution). Also loads the burn boundary as a vector polygon used to define the spatial extent for all subsequent data fetches.

### 3. Fetch Pre-Fire Landsat (Planetary Computer)
Queries the Microsoft Planetary Computer STAC API for **Landsat Collection 2 Level-2** scenes covering the fire bounding box within 60 days before ignition, filtered to <20% cloud cover. Reads red, NIR, SWIR1, and SWIR2 surface reflectance bands and applies the **C2 L2 scale factors** before computing **pre-fire NDVI, NBR, and NDMI**. Derived Landsat indices are cached locally under `data/cache/.../landsat` to avoid repeated downloads on reruns.

> **C2 L2 scale factor:** Raw Landsat band values are stored as integers to save space. The Collection 2 Level-2 scale factor (multiply by 0.0000275, subtract 0.2) converts them back to physically meaningful **surface reflectance** values in the range [0, 1], representing the fraction of incoming sunlight reflected by the ground. Without this step the raw integers (ranging into the tens of thousands) would produce nonsensical NDVI values.

### 4. Fetch DEM and Compute Slope
Downloads a 30 m **digital elevation model (DEM)** from USGS 3DEP via `py3dep` on first run and caches it locally under `data/cache/.../dem`. Computes **slope in degrees** using `numpy.gradient` with pixel sizes converted to meters.

> **Digital elevation model:** A DEM is a raster grid where each pixel stores the terrain elevation (in meters) at that location. It is derived from lidar, radar, or stereo imagery surveys. Here it is used to compute surface slope, which is a candidate predictor for burn severity (steeper terrain tends to accelerate fire spread).

### 5. Align Rasters
Reprojects NDVI, NBR, NDMI, elevation, and slope to exactly match the MTBS severity raster's CRS, resolution, and extent using `rasterio.warp.reproject`.

> **CRS (Coordinate Reference System):** A CRS defines how the coordinates in a spatial dataset map to locations on Earth. Different datasets often use different CRSs — for example, Landsat scenes use UTM (a projection optimized for local accuracy), the DEM uses WGS84 geographic coordinates (latitude/longitude), and MTBS uses Albers Equal Area (a projection that preserves area). Before pixels from different datasets can be stacked into a feature matrix, they must all refer to the same grid.
>
> **Aligning rasters:** Even when two rasters cover the same area and use the same CRS, their grids may be offset or at different resolutions — pixel (0, 0) of one raster won't correspond to the same ground location as pixel (0, 0) of another. Alignment (here via `rasterio.warp.reproject`) resamples each input raster onto a common grid so that every row/column index refers to the same 30 m ground cell across NDVI, slope, and burn severity. This is a prerequisite for building a flat feature matrix where each row is one pixel.

### 6. Build Feature Matrix
Flattens aligned NDVI, NBR, NDMI, elevation, and slope rasters to pixel arrays. Excludes MTBS classes 5 (increased greenness) and 6 (mask). Binary label: severity ≥ 2 → burned (1), severity = 1 → unburned (0).

### 7. Train and Evaluate Models
Fits both a baseline `sklearn` logistic regression (with standardized features) and a random forest classifier on the same 80/20 train/test split. Evaluates with precision/recall/F1, Cohen's Kappa, ROC AUC, Brier score, confusion matrices, reliability curves, and predicted burn probability maps.

---

## Data Types

| Data | Source | Format | Resolution | CRS |
|---|---|---|---|---|
| MTBS burn severity | MTBS fire bundle (manual download) | GeoTIFF, int8, 6-class raster | 30 m | Albers Equal Area (EPSG:5070) |
| Fire perimeter | MTBS fire bundle (`*_burn_bndy.shp`) | Shapefile / GeoDataFrame | Vector | Reprojected to WGS84 |
| Pre-fire Landsat (red, NIR) | Planetary Computer `landsat-c2-l2` | Cloud-optimized GeoTIFF, surface reflectance | 30 m | UTM (varies by path/row) |
| Pre-fire NDVI | Derived from Landsat red + NIR | Float array in memory | 30 m | Same as Landsat |
| Pre-fire NBR | Derived from Landsat NIR + SWIR2 | Float array in memory | 30 m | Same as Landsat |
| Pre-fire NDMI | Derived from Landsat NIR + SWIR1 | Float array in memory | 30 m | Same as Landsat |
| DEM | USGS 3DEP via `py3dep` | xarray DataArray → numpy float | 30 m | WGS84 (EPSG:4326) |
| Elevation | USGS 3DEP DEM values | Float array in memory | 30 m | WGS84 |
| Slope | Derived from DEM via `numpy.gradient` | Float array in memory | 30 m | WGS84 |

All inputs are aligned to the MTBS severity raster grid before modeling (Albers Equal Area, 30 m).

---

## Labels
MTBS severity classes are mapped to a binary target: **burned = {Low, Moderate, High}** (classes 2–4); **unburned = Unburned/Low** (class 1). This threshold reflects the standard MTBS convention that class 1 represents negligible fire effects.
