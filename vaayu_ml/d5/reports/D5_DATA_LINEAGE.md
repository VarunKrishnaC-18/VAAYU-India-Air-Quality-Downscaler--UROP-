# VAAYU D5 — Data Lineage

## 1. Full Data Provenance Chain

```
CPCB CAAQMS Regulatory Stations
  → OpenAQ API (VAAYU D3 CPCB pipeline: backend/training/data_pipeline/)
    → cpcb_pm25_station_hourly.csv
      → cpcb_pm25_city_hourly.csv (city-level hourly aggregation)

ECMWF ERA5 via Open-Meteo API
  → authoritative_meteorology_hourly.csv (22 city locations, 2023-2024)

JOIN: cpcb_pm25_city_hourly.csv ⋈ authoritative_meteorology_hourly.csv
  → vaayu_authoritative_joined_dataset.csv (D3 authoritative)
    SHA-256: 98fb8d606b7695c52e713c54493523182596bee81f1271ace1fc6389654281d1

D4.2 TRAINING (2023 only, from D3 dataset)
  → D4.2 Feature Engineering (build_features(), 23 features)
    → Spatial GroupKFold CV (5 folds, city-disjoint) → LightGBM (162 estimators)
      → final_model.pkl
          SHA-256: 9fcfe538253eda41626a5153c5fdb84eaaef3e93520d045ea3ce59b08536d2cb

D5 SPATIAL INFERENCE (2024-11-15 synoptic)
  → India land grid (0.50°, 1,095 cells, Natural Earth TopoJSON)
  → ERA5 archive meteorology (Open-Meteo, batch fetch, 2024-11-15 06:00 UTC)
    → era5_grid_meteo_20241115_0630.csv (cached; reproducible)
  → build_features(grid_df) → X_grid (23 features)
  → model.predict(X_grid) → predicted_pm25 (1,095 values)
    → pm25_spatial_predictions.csv
    → pm25_spatial_predictions.geojson

D5 CITY DIAGNOSTICS (2024 full-year)
  → D3 2024 test split (173,346 samples, 20 cities)
  → model.predict(X_2024) → y_pred
    → observed_vs_predicted_city.csv (per-city RMSE, MAE, R²)
    → city_validation.geojson

D5 IDW BASELINE (independent, not blended)
  → Observed CPCB PM2.5 at synoptic timestamp (20 cities)
  → IDW interpolation (p=2.0) to India grid
    → idw_baseline.geojson (unblended baseline only)
```

---

## 2. Third-Party Data Sources Used in D5

| Source | Usage | Terms |
|:---|:---|:---|
| CPCB CAAQMS (via OpenAQ) | Ground truth PM₂.₅ (evaluation only) | Government of India open data |
| ECMWF ERA5 (via Open-Meteo) | Meteorological predictors for grid inference | Open-Meteo free-tier non-commercial; ERA5 CC BY 4.0 |
| Natural Earth 110m | India land polygon for grid masking | Public domain |

---

## 3. Artifacts NOT Used in D5

| Artifact | Reason Not Used |
|:---|:---|
| Satellite AOD (Sentinel-5P, MODIS) | No satellite data in D4.2 feature set |
| Legacy experimental models | Isolated under `legacy/`; not accessible from D5 |
| D4.1 BLH (boundary layer height) | D4.2 selected feature set = 23 features without BLH |
| D4 (baseline) model | Preserved for reference; D4.2 is final frozen model |

---

## 4. Backward Reference

| Stage | Artifact | Hash / Status |
|:---|:---|:---|
| D3 | `vaayu_authoritative_joined_dataset.csv` | `98fb8d606b7695...` (VERIFIED) |
| D4 | `vaayu_ml/d4/models/final_model.pkl` | `af071b8bc090be9...` (PRESERVED) |
| D4.1 | `vaayu_ml/d4_1/models/final_model_d4_1.pkl` | EXISTS (UNTOUCHED) |
| D4.2 | `vaayu_ml/d4_2/models/final_model.pkl` | `9fcfe538253eda4...` (ACTIVE, FROZEN) |
| D5 | Spatial inference outputs | Generated (no model hash change) |

---

*Generated: VAAYU D5 pipeline completion — 2024-11-15 synoptic run.*
