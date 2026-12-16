# VAAYU — Repository Architecture Audit

## 1. Executive Summary

This document details the complete end-to-end software and data architecture of the **VAAYU** system:
> **VAAYU – AI-Powered High-Resolution PM₂.₅ Estimation and Air Quality Mapping Using Ensemble Machine Learning**

The architecture connects user-facing geospatial visualizations to a FastAPI backend serving a frozen, scientifically validated gradient-boosted decision tree pipeline (D4.2 LightGBM) and high-resolution spatial prediction surfaces (D5 spatial inference).

---

## 2. Component Taxonomy

```
+--------------------------------------------------------------------------------------------------+
|                                        USER INTERFACE LAYER                                      |
|                                                                                                  |
|   React 18 + Vite + TypeScript                                                                   |
|   ├── Leaflet Map (SpatialLeafletMap.tsx): 0.50° continuous polygon grid, support classification |
|   ├── Dashboard (App.tsx): City monitoring, NAQI metrics, synoptic summaries                     |
|   ├── Chatbot (App.tsx): Environmental contextual advisor                                        |
|   └── API Client (src/lib/api-client.ts): Unified interface to FastAPI / Static fallback        |
+--------------------------------------------------------------------------------------------------+
                                                 │
                                                 ▼ HTTP (REST / JSON)
+--------------------------------------------------------------------------------------------------+
|                                         API / BACKEND LAYER                                      |
|                                                                                                  |
|   FastAPI (backend/main.py)                                                                      |
|   ├── GET  /              -> Service health, model SHA-256, active feature count                  |
|   ├── GET  /cities        -> 22 CPCB canonical cities with synoptic PM2.5 predictions           |
|   ├── GET  /map           -> 1,095 cell D5 continuous spatial prediction GeoJSON                 |
|   ├── GET  /metrics       -> Frozen D4.2 Spatial CV (0.4819) & 2024 Holdout (0.5315) metrics     |
|   ├── POST /predict       -> Live 23-feature LightGBM inference                                  |
|   ├── GET  /api/health    -> Deep system health and artifact readiness audit                     |
|   └── GET  /api/health-advisory -> CPCB NAQI standard health classification & warnings           |
+--------------------------------------------------------------------------------------------------+
                                                 │
                                                 ▼ In-Memory Execution / Deserialization
+--------------------------------------------------------------------------------------------------+
|                                     FROZEN SCIENTIFIC ML LAYER                                   |
|                                                                                                  |
|   vaayu_ml/d4_2/models/final_model.pkl                                                           |
|   ├── Model Type: LightGBM (LGBMRegressor, 162 trees)                                            |
|   ├── SHA-256: 9fcfe538253eda41626a5153c5fdb84eaaef3e93520d045ea3ce59b08536d2cb                 |
|   ├── Features (23): Meteorology (ERA5) + Spatial Coordinates + Cyclic Temporal Components      |
|   ├── Spatial GroupKFold CV: R² = 0.4819 ± 0.1030, RMSE = 31.20 µg/m³, MAE = 21.87 µg/m³         |
|   └── 2024 Temporal Holdout: R² = 0.5315, RMSE = 30.92 µg/m³, MAE = 18.70 µg/m³, N = 173,346     |
+--------------------------------------------------------------------------------------------------+
                                                 │
                                                 ▼ Geospatial Prediction Artifacts
+--------------------------------------------------------------------------------------------------+
|                                    SPATIAL INFERENCE LAYER (D5)                                  |
|                                                                                                  |
|   vaayu_ml/d5/spatial_outputs/pm25_spatial_predictions.geojson                                  |
|   ├── Grid: 0.50° × 0.50° (~55 km physical spacing), EPSG:4326                                   |
|   ├── Extent: 8.5°N - 35.5°N, 68.5°E - 95.5°E (Mainland India Landmask)                          |
|   ├── Cells: 1,095 active land cells                                                             |
|   ├── Support: 930 SUPPORTED (84.9%), 143 CAUTION (13.1%), 22 EXTRAPOLATION (2.0%)              |
|   └── Predictors: ECMWF ERA5 0.25° Reanalysis via Open-Meteo Archive                             |
+--------------------------------------------------------------------------------------------------+
```

---

## 3. Directory Layout & Roles

| Path | Role | Status |
|:---|:---|:---|
| `src/` | Frontend React components, Leaflet map, TypeScript services | Active / Verified |
| `backend/` | FastAPI server (`backend/main.py`), training pipelines | Active / Verified |
| `vaayu_ml/authoritative_data/` | Frozen D3 ground truth dataset & ERA5 inputs | FROZEN (SHA-256 verified) |
| `vaayu_ml/d4/` | D4 Baseline modeling experiment | Historical Archive |
| `vaayu_ml/d4_1/` | D4.1 Controlled hyperparameter experiment | Historical Archive |
| `vaayu_ml/d4_2/` | Final selected model (`final_model.pkl`), SHAP | FROZEN Production Model |
| `vaayu_ml/d5/` | Continuous spatial inference, GeoJSON, figures | FROZEN Production Artifacts |
| `public/vaayu_ml/` | Synced static assets for zero-dependency client fallback | Synchronized with D5/D4.2 |
| `legacy/` | Pre-D3 historical models, Kaggle experiments, old scripts | ISOLATED (Not Connected) |

---

## 4. Verification of Legacy Isolation
- `legacy/` is completely excluded from imports and build targets.
- Old models (`model_best.pkl`, `model_best_advanced.pkl`, `xgboost_advanced.pkl`) are disconnected.
- The active model loaded by FastAPI is explicitly `vaayu_ml/d4_2/models/final_model.pkl`.
