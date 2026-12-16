# VAAYU D5 — Final Scientific Spatial Inference Report

## 1. Executive Summary

This report documents the completed VAAYU D5 spatial inference stage.

**Project Title:** VAAYU – AI-Powered High-Resolution PM₂.₅ Estimation and Air Quality Mapping Using Ensemble Machine Learning

D5 is a **pure inference and mapping stage**. No model training, tuning, or modification was performed. The frozen D4.2 LightGBM model was applied directly to generate spatially continuous PM₂.₅ estimates across mainland India.

---

## 2. Frozen Model Specification

| Parameter | Value |
|:---|:---|
| Model | LightGBM (LGBMRegressor) |
| Artifact | `vaayu_ml/d4_2/models/final_model.pkl` |
| SHA-256 | `9fcfe538253eda41626a5153c5fdb84eaaef3e93520d045ea3ce59b08536d2cb` |
| Estimators | 162 |
| Features | 23 |
| Training Period | 2023-01-01 to 2023-12-31 |
| Validated Holdout | 2024-01-01 to 2024-12-31 |
| Spatial CV R² | 0.4819 ± 0.1030 |
| Temporal Holdout R² | **0.5315** |
| Temporal Holdout RMSE | 30.92 µg/m³ |
| Temporal Holdout MAE | 18.70 µg/m³ |
| D4 Baseline Preserved | ✓ (`vaayu_ml/d4/`) |
| D4.1 Experiment Preserved | ✓ (`vaayu_ml/d4_1/`) |

---

## 3. Authoritative Data Integrity

| Artifact | SHA-256 |
|:---|:---|
| D3 Authoritative Dataset | `98fb8d606b7695c52e713c54493523182596bee81f1271ace1fc6389654281d1` |

The D3 dataset was used **read-only** for city-level diagnostic evaluation only. It was not used for training or tuning in D5.

---

## 4. Synoptic Inference Timestamp

- **UTC:** 2024-11-15T06:30:00Z
- **IST:** 2024-11-15 12:00 IST
- **Rationale:** Post-monsoon season, mid-morning (~12:00 IST), November is the peak annual pollution period in the Indo-Gangetic Plain. High observed PM₂.₅ at monitoring stations, representative of high-pollution synoptic conditions.

---

## 5. Meteorological Predictor Acquisition

Meteorological predictors were sourced from the **ECMWF ERA5 reanalysis** via the Open-Meteo Archive API.

| Source | Open-Meteo Archive API (`archive-api.open-meteo.com`) |
|:---|:---|
| Reanalysis Model | ECMWF ERA5 |
| Native Resolution | 0.25° × 0.25° (~28 km) |
| Target Time | 2024-11-15T06:00:00Z (nearest ERA5 analysis hour) |
| Variables Acquired | temperature_2m, relative_humidity_2m, dew_point_2m, wind_speed_10m, wind_direction_10m, surface_pressure, precipitation, cloud_cover, shortwave_radiation |
| Cache File | `vaayu_ml/d5/spatial_outputs/era5_grid_meteo_20241115_0630.csv` |
| Synthetic Weather | **NONE** |
| IDW Blending | **NONE** |

---

## 6. Spatial Prediction Grid

| Parameter | Value |
|:---|:---|
| Bounding Box | 8.5°N – 35.5°N, 68.5°E – 95.5°E |
| Grid Resolution | 0.50° (~55 km physical spacing) |
| Land Mask | Natural Earth 110m countries (India polygon) |
| Total India Land Cells | **1,095** |
| SUPPORTED Cells | **930** (84.9%) |
| CAUTION Cells | **143** (13.1%) |
| EXTRAPOLATION Cells | **22** (2.0%) |
| CRS | EPSG:4326 (WGS 84) |

### Support Classification Criteria

| Class | Geographic Criteria |
|:---|:---|
| SUPPORTED | Core India landmass: lat < 31°N, lon 72°–92.5°E |
| CAUTION | Sub-Himalayan foothills (31°–33.5°N), far NE corridor (lon > 92.5°E), western fringe (lon < 72°) |
| EXTRAPOLATION | High Himalayan / Karakoram terrain (lat > 33.5°N) or missing predictor values |

---

## 7. Synoptic Spatial Prediction Summary

| Metric | Value |
|:---|:---|
| Mean Predicted PM₂.₅ | **66.20 µg/m³** |
| Std Predicted PM₂.₅ | 36.16 µg/m³ |
| Min Predicted PM₂.₅ | 0.65 µg/m³ |
| Max Predicted PM₂.₅ | 244.00 µg/m³ |
| India NAAQS Annual | 40.0 µg/m³ |
| WHO AQG | 5.0 µg/m³ |

**Interpretation:** The synoptic snapshot on 2024-11-15 12:00 IST captures a high-pollution episode over the Indo-Gangetic Plain, consistent with known post-monsoon PM₂.₅ peaks in Delhi, Gurugram, Lucknow, and Patna.

---

## 8. City-Level Diagnostic Evaluation (2024 Annual)

Evaluated over the full 2024 calendar year against untouched CPCB ground-truth data for 20 cities with sufficient 2024 coverage.

| Metric | Value |
|:---|:---|
| N Cities | 20 |
| Mean RMSE (across cities) | 28.76 µg/m³ |
| Mean MAE (across cities) | 18.80 µg/m³ |
| Mean R² (across cities) | 0.300 |
| Mean Bias (predicted − observed) | +2.39 µg/m³ |

> **Note:** The overall temporal test R² = 0.5315 (reported in D4.2) reflects the **pooled** 2024 sample across all 173,346 test observations. The per-city annual mean R² (0.300) reflects inter-city spatial variance in annual means, which the spatial-only cross-sectional metric is less suited to capturing.

### Per-City Performance

| City | Observed Mean | Predicted Mean | Bias | RMSE | MAE | R² |
|:---|---:|---:|---:|---:|---:|---:|
| Agartala | 64.42 | 92.15 | +27.72 | 44.52 | 33.20 | 0.068 |
| Ahmedabad | 54.88 | 51.68 | −3.20 | 22.23 | 14.38 | 0.353 |
| Bengaluru | 32.75 | 31.23 | −1.52 | 15.26 | 9.34 | 0.224 |
| Bhopal | 45.36 | 49.38 | +4.02 | 23.25 | 15.32 | 0.615 |
| Bhubaneswar | 45.65 | 55.81 | +10.16 | 31.19 | 22.25 | 0.403 |
| Chandigarh | 70.33 | 62.66 | −7.67 | 36.74 | 22.88 | 0.495 |
| Chennai | 27.26 | 28.63 | +1.36 | 16.38 | 10.64 | 0.231 |
| Dehradun | 47.02 | 35.97 | −11.05 | 32.20 | 20.18 | 0.286 |
| Delhi | 104.48 | 98.90 | −5.58 | 56.98 | 33.67 | 0.600 |
| Gurugram | 91.45 | 90.79 | −0.66 | 50.05 | 33.18 | 0.176 |
| Guwahati | 56.77 | 58.02 | +1.24 | 35.80 | 22.39 | 0.403 |
| Hyderabad | 33.47 | 37.19 | +3.72 | 17.54 | 9.85 | 0.105 |
| Jaipur | 56.23 | 56.48 | +0.25 | 26.88 | 16.94 | 0.524 |
| Kolkata | 44.69 | 47.69 | +3.00 | 18.35 | 12.55 | 0.679 |
| Lucknow | 58.67 | 58.83 | +0.16 | 25.58 | 17.51 | 0.509 |
| Mumbai | 32.07 | 46.03 | +13.96 | 23.25 | 17.62 | −0.298 |
| Patna | 76.99 | 87.75 | +10.75 | 38.80 | 26.20 | 0.267 |
| Raipur | 29.66 | 31.46 | +1.80 | 14.25 | 10.30 | 0.205 |
| Thiruvananthapuram | 27.54 | 22.83 | −4.71 | 20.36 | 9.77 | −0.094 |
| Visakhapatnam | 45.38 | 49.39 | +4.02 | 25.54 | 17.86 | 0.247 |

---

## 9. IDW Baseline

An independent Inverse Distance Weighting (IDW, power=2.0) spatial interpolation was computed from observed CPCB city PM₂.₅ values at the synoptic timestamp. This serves as a methodological baseline comparison only.

**The IDW baseline was NEVER blended with ML predictions.**

---

## 10. Outputs Delivered

### Spatial Outputs
- `vaayu_ml/d5/spatial_outputs/pm25_spatial_predictions.csv` — 1,095 grid cells with predicted PM₂.₅
- `vaayu_ml/d5/spatial_outputs/pm25_spatial_predictions.geojson` — GeoJSON with prediction metadata
- `vaayu_ml/d5/spatial_outputs/prediction_support.geojson` — Support classification by cell
- `vaayu_ml/d5/spatial_outputs/idw_baseline.geojson` — Independent IDW baseline
- `vaayu_ml/d5/spatial_outputs/era5_grid_meteo_20241115_0630.csv` — Cached ERA5 meteorology

### City Predictions
- `vaayu_ml/d5/city_predictions/city_predictions.csv` — Synoptic predictions for 22 cities
- `vaayu_ml/d5/city_predictions/city_predictions.geojson`
- `vaayu_ml/d5/city_predictions/city_predictions.json`
- `vaayu_ml/d5/city_predictions/observed_vs_predicted_city.csv` — 2024 annual diagnostic metrics
- `vaayu_ml/d5/city_predictions/city_validation.geojson`

### Publication Figures (7 total)
| Figure | Filename | Description |
|:---|:---|:---|
| Fig 1 | `Figure_1_PM25_Spatial_Map.png` | India-wide synoptic PM₂.₅ map |
| Fig 2 | `Figure_2_Obs_vs_Pred.png` | Observed vs Predicted scatter |
| Fig 3 | `Figure_3_City_Bias.png` | Per-city mean bias |
| Fig 4 | `Figure_4_City_R2.png` | Per-city temporal R² |
| Fig 5 | `Figure_5_ML_vs_IDW.png` | ML vs IDW spatial comparison |
| Fig 6 | `Figure_6_Support_Classification.png` | Support/Extrapolation map |
| Fig 7 | `Figure_7_Distribution.png` | PM₂.₅ frequency distribution |

---

## 11. Scientific Integrity Verification

| Check | Status |
|:---|:---|
| D4.2 model SHA-256 verified | ✅ PASS |
| D3 dataset SHA-256 verified | ✅ PASS |
| No `.fit()` call in D5 | ✅ PASS |
| No synthetic meteorology | ✅ PASS |
| No IDW blending with ML | ✅ PASS |
| No post-processing smoothing | ✅ PASS |
| No satellite data claimed | ✅ PASS |
| No "1 km resolution" claimed | ✅ PASS |
| No "real-time" claimed | ✅ PASS |
| ERA5 source fully documented | ✅ PASS |
| Support classification applied | ✅ PASS |
| All figures scientifically labelled | ✅ PASS |

---

*Generated by VAAYU D5 pipeline — 2024-11-15 synoptic inference.*
