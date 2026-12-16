# VAAYU — Patent-Relevant Technical System Integration Evidence

## 1. Notice of Scientific & Objective Purpose

This document provides a factual technical breakdown of the VAAYU system components for future patent-feasibility evaluation and prior-art assessment. **This document does NOT assert patentability or legal claims of novelty.** It records the exact engineering mechanics, algorithms, and data structures implemented in the pipeline.

---

## 2. Technical System Breakdown

### 2.1 Authoritative PM₂.₅ Acquisition
- Ingestion of continuous hourly ground-truth PM₂.₅ data from the Central Pollution Control Board (CPCB) CAAQMS portal.
- Dataset spans 2023–2024 across 22 Indian cities ($N=349,486$ validated hourly records).
- Strict SHA-256 cryptographic verification of raw and joined datasets.

### 2.2 Meteorological Integration
- Synoptic-level retrieval of ECMWF ERA5 reanalysis fields via Open-Meteo Archive API at 0.25° (~28 km) native resolution.
- Extracted features: 2m temperature, relative humidity, dew point, surface pressure, 10m wind speed, wind direction, surface solar radiation, cloud cover, and precipitation.

### 2.3 Feature Engineering
- Construction of a 23-covariate feature vector combining physical meteorology, cyclic trigonometric temporal encodings (`hour_sin`, `hour_cos`, `day_of_year_sin`, `day_of_year_cos`), calendar variables (`is_weekend`, `season`), and geographic coordinates (`latitude`, `longitude`).
- Physics-informed derivation: `dew_point_depression` = `temp_2m_c - dew_point_c`.

### 2.4 Spatial & Temporal Validation Architecture
- **City-Disjoint Spatial Cross-Validation:** 5-fold Spatial GroupKFold CV preventing station-overlap data leakage ($R^2 = 0.4819 \pm 0.1030$).
- **Strict Temporal Separation:** Models trained exclusively on 2023 records; evaluated on an untouched 2024 holdout dataset ($N = 173,346, R^2 = 0.5315, \text{RMSE} = 30.92\ \mu\text{g/m}^3$).

### 2.5 Machine Learning Model & Serialization
- LightGBM Regressor (`LGBMRegressor`, 162 trees, `learning_rate=0.08`, `num_leaves=31`).
- Deserialized in-memory via Joblib. SHA-256 fingerprint: `9fcfe538253eda41626a5153c5fdb84eaaef3e93520d045ea3ce59b08536d2cb`.

### 2.6 Inference API
- FastAPI asynchronous microservice exposing `/predict`, `/map`, `/cities`, `/metrics`.
- Input validation via Pydantic; automatic temporal and dew-point derivation when optional parameters are omitted.

### 2.7 Spatial Prediction Generation
- Regular 0.50° × 0.50° spatial grid (~55 km physical spacing) covering mainland India (8.5°N–35.5°N, 68.5°E–95.5°E).
- 1,095 land-intersected cells predicted using the frozen model and synchronized synoptic ERA5 meteorological fields.

### 2.8 Spatial Domain Support & Extrapolation Detection
- Explicit classification of prediction cells into:
  - `SUPPORTED` (930 cells / 84.9%): Core monitoring domain.
  - `CAUTION` (143 cells / 13.1%): Sub-Himalayan foothills, far northeast, and western fringe.
  - `EXTRAPOLATION` (22 cells / 2.0%): High-altitude Himalayan / Karakoram terrain with sparse monitors.

### 2.9 Geospatial Artifact Serialization
- Conversion of grid predictions into standard GeoJSON `FeatureCollection` format (EPSG:4326), mapping points to cell bounding polygons for clean GIS visualization.

### 2.10 Frontend Interactive Visualization
- React 18 Leaflet implementation rendering dynamic, zoom-aware cell polygons colored according to CPCB NAQI standard categories.
- Real-time tooltips displaying numerical PM₂.₅, category, coordinates, and support classification status.

### 2.11 Reproducible Data Lineage
- Complete cryptographic hash chain from raw CPCB hourly files → D3 authoritative dataset → D4 baseline → D4.1 experiment → D4.2 final model freeze → D5 spatial inference.

---

## 3. Categorization: Standard Elements vs. Potential Technical Contributions

| Component | Classification | Description |
|:---|:---|:---|
| LightGBM Gradient Boosting | **Standard Component** | Standard open-source decision tree ensemble algorithm. |
| FastAPI REST Framework | **Standard Component** | Conventional Python web microservice framework. |
| Leaflet Web Map | **Standard Component** | Standard open-source slippy map library. |
| CPCB NAQI AQI Formula | **Standard Component** | Public Indian national regulatory standard. |
| **City-Disjoint Spatial GroupKFold CV on CPCB Grid** | **Potential Technical Contribution** | Rigorous leakage-prevention validation framework tailored to clustered Indian air quality monitoring stations. |
| **Pure Meteorological-Temporal Estimation without Satellite AOD** | **Potential Technical Contribution** | Demonstration of viable PM₂.₅ estimation ($R^2=0.5315$ on annual holdout) relying exclusively on reanalysis meteorology and calendar cycles, bypassing satellite cloud-cover data voids. |
| **Spatial Extrapolation Domain Flagging Engine** | **Potential Technical Contribution** | Integrated GIS-ML mechanism flagging out-of-domain high-altitude terrain cells in spatial prediction surfaces. |
