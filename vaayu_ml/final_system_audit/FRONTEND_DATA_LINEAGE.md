# VAAYU — Frontend Data Lineage Audit

## 1. Executive Summary

This document traces every scientific data point, metric, spatial layer, and prediction surfaced on the VAAYU user interface back to its authoritative source, ensuring that no UI element uses simulated, heuristic, or legacy data.

---

## 2. Comprehensive Data Lineage Matrix

| UI Element | Frontend Component | Service / Client Method | Backend Endpoint or Static Artifact | Source File | Scientific Source | Final Value / Definition |
|:---|:---|:---|:---|:---|:---|:---|
| **Continuous Spatial PM₂.₅ Map** | `SpatialLeafletMap.tsx` | `getMapData()` (`api-client.ts`) | `GET /map` or `/vaayu_ml/spatial_map.geojson` | `vaayu_ml/d5/spatial_outputs/pm25_spatial_predictions.geojson` | D5 spatial inference driven by ECMWF ERA5 | 1,095 cells, 0.50° resolution, Mean: 66.20 µg/m³, Range: 0.65–244.00 µg/m³ |
| **Grid Cell PM₂.₅ Tooltip** | `SpatialLeafletMap.tsx` | `GeoJSON.onEachFeature` | Properties in GeoJSON | `vaayu_ml/d5/spatial_outputs/pm25_spatial_predictions.geojson` | D4.2 LightGBM model prediction | Point PM₂.₅ in µg/m³, category, coordinates |
| **Support / Extrapolation Flag** | `SpatialLeafletMap.tsx` | `GeoJSON.onEachFeature` | `properties.support_flag` | `vaayu_ml/d5/spatial_outputs/prediction_support.geojson` | D5 spatial domain boundary rule | `SUPPORTED` (930), `CAUTION` (143), `EXTRAPOLATION` (22) |
| **City PM₂.₅ Predicted / Observed** | `App.tsx` (Dashboard) | `getCitiesData()` (`api-client.ts`) | `GET /cities` or `/vaayu_ml/city_predictions.json` | `vaayu_ml/d5/city_predictions/city_predictions.json` | D5 synoptic evaluation (2024-11-15 12:00 IST) | 22 cities (e.g., Delhi: 98.90 pred, 104.48 obs) |
| **Spatial CV R² Score** | `App.tsx` (Model Comparison) | `getMetricsData()` (`api-client.ts`) | `GET /metrics` or `/vaayu_ml/model_metrics.json` | `vaayu_ml/d4_2/metrics/spatial_cv_metrics.json` | D4.2 5-Fold Spatial GroupKFold CV (2023) | **0.4819 ± 0.1030** |
| **Spatial CV RMSE** | `App.tsx` (Model Comparison) | `getMetricsData()` (`api-client.ts`) | `GET /metrics` or `/vaayu_ml/model_metrics.json` | `vaayu_ml/d4_2/metrics/spatial_cv_metrics.json` | D4.2 5-Fold Spatial GroupKFold CV (2023) | **31.20 µg/m³** |
| **Spatial CV MAE** | `App.tsx` (Model Comparison) | `getMetricsData()` (`api-client.ts`) | `GET /metrics` or `/vaayu_ml/model_metrics.json` | `vaayu_ml/d4_2/metrics/spatial_cv_metrics.json` | D4.2 5-Fold Spatial GroupKFold CV (2023) | **21.87 µg/m³** |
| **Temporal Holdout R²** | `App.tsx` (Model Comparison) | `getMetricsData()` (`api-client.ts`) | `GET /metrics` or `/vaayu_ml/model_metrics.json` | `vaayu_ml/d4_2/metrics/final_test_metrics.json` | Untouched 2024 CPCB Holdout ($N=173,346$) | **0.5315** |
| **Temporal Holdout RMSE** | `App.tsx` (Model Comparison) | `getMetricsData()` (`api-client.ts`) | `GET /metrics` or `/vaayu_ml/model_metrics.json` | `vaayu_ml/d4_2/metrics/final_test_metrics.json` | Untouched 2024 CPCB Holdout ($N=173,346$) | **30.92 µg/m³** |
| **Temporal Holdout MAE** | `App.tsx` (Model Comparison) | `getMetricsData()` (`api-client.ts`) | `GET /metrics` or `/vaayu_ml/model_metrics.json` | `vaayu_ml/d4_2/metrics/final_test_metrics.json` | **18.70 µg/m³** |
| **Active Model Identity** | `App.tsx` (Cards & Badges) | `apiMetrics.best_model` | `GET /metrics` or `/vaayu_ml/model_metrics.json` | `vaayu_ml/d4_2/configs/reproducibility_config.json` | Model Selection Criterion (Spatial CV) | `LightGBM (D4.2 Frozen)` |
| **Feature Count** | `App.tsx` (System Health) | `apiMetrics.features_count` | `GET /metrics` or `/vaayu_ml/features.json` | `vaayu_ml/d4_2/models/final_model.pkl` | Frozen Model Input Signature | **23 features** |
| **SHAP Feature Ranking** | `App.tsx` & Research tabs | `fetchStaticJson` | `GET /api/model/feature-importance` | `vaayu_ml/d4_2/shap/shap_summary.json` | D4.2 TreeSHAP computation ($N=5000$) | Rank 1: `day_of_year_cos` (10.74), Rank 2: `latitude` (7.62), Rank 3: `surface_pressure_hpa` (6.27) |
| **Air Quality Index (AQI)** | `App.tsx` (City & Map Cards) | `pm25_to_aqi` | Backend computation / Precomputed | CPCB NAQI Standard Formula | Indian National AQI formula | Breakpoint-interpolated 0-500 scale |
| **Health Advisory** | `App.tsx` (Advisory Card) | `GET /api/health-advisory` | `GET /api/health-advisory` | `backend/main.py` | Indian CPCB NAQI health guidelines | Good / Satisfactory / Moderate / Poor / Very Poor / Severe |

---

## 3. Absence of Fallback Simulation
1. Heuristic fallbacks in `src/lib/api-client.ts` have been removed. If the backend is unreachable during live prediction, an explicit error state (`VAAYU prediction data unavailable`) is returned.
2. In the spatial visualization, every displayed grid cell maps directly to an index and coordinate in `pm25_spatial_predictions.geojson`. Zero synthetic wave or IDW blending perturbations are injected.
3. Chatbot queries for accuracy and model performance read directly from `apiMetrics` (R² = 0.5315, RMSE = 30.92, MAE = 18.70).
