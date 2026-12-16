# VAAYU — ML Pipeline Methodology

## 1. Data Sources

### CPCB CAAQMS (Ground Truth)

VAAYU uses hourly PM₂.₅ measurements from the Central Pollution Control Board's Continuous Ambient Air Quality Monitoring Stations (CAAQMS). Data was sourced directly from the CPCB Data Portal for all available stations in India for 2023 and 2024.

- **Coverage:** 22 usable cities after quality control
- **Temporal resolution:** 1 hour
- **Total validated observations:** 349,486 city-hour rows

**What is not used:** satellite AOD, co-pollutants (NOₓ, SO₂, CO, O₃), PM₂.₅ lag or rolling averages, emissions inventories.

### ERA5 Meteorological Reanalysis

Meteorological variables are sourced from ECMWF ERA5 reanalysis via the Open-Meteo Archive API. No authentication is required.

- **API:** `archive-api.open-meteo.com`
- **Native resolution:** 0.25° × 0.25° (~28 km)
- **Variables:** temperature_2m, relative_humidity_2m, dew_point_2m, wind_speed_10m, wind_direction_10m, surface_pressure, precipitation, cloud_cover, shortwave_radiation

---

## 2. Data Quality Control

City selection criteria (applied to both 2023 and 2024):
- A city must have ≥ 75% valid hourly readings in the year.
- Multiple CPCB stations per city are averaged to a single hourly city value.
- Physical range filter: PM₂.₅ values outside [0, 1000] µg/m³ are discarded.
- No imputation. Rows with missing PM₂.₅ or meteorological data are dropped.

After filtering, 22 cities and 349,486 city-hour rows remain.

---

## 3. Training / Test Split

| Split | Period | Rows | Cities |
|:--|:--|:--|:--|
| Training | 2023-01-01 to 2023-12-31 | 176,140 | 22 |
| Temporal holdout | 2024-01-01 to 2024-12-31 | 173,346 | 20 |

The 2024 holdout was completely withheld from all training, search, and hyperparameter decisions. It was evaluated once after model freeze.

---

## 4. Feature Engineering

23 features derived from ERA5 meteorology, geographic coordinates, and timestamp decomposition.

| Category | Features |
|:--|:--|
| Meteorological (direct) | `temp_2m_c`, `humidity_pct`, `dew_point_c`, `wind_speed_kmh`, `surface_pressure_hpa`, `precipitation_mm`, `cloud_cover_pct`, `solar_radiation_wm2` |
| Meteorological (derived) | `wind_dir_sin`, `wind_dir_cos`, `dew_point_depression` |
| Spatial | `latitude`, `longitude` |
| Temporal (raw) | `hour`, `day_of_week`, `month`, `day_of_year`, `season`, `is_weekend` |
| Temporal (cyclic) | `hour_sin`, `hour_cos`, `day_of_year_sin`, `day_of_year_cos` |

**Season encoding:** 1 = Winter (Dec–Feb), 2 = Summer (Mar–May), 3 = Monsoon (Jun–Sep), 4 = Post-Monsoon (Oct–Nov).

**Cyclic encoding:** Features with circular periodicity (hour, day-of-year, wind direction) are encoded as sine/cosine pairs to preserve adjacency at boundaries (e.g. hour 23 and hour 0 are neighbours).

---

## 5. Model Selection and Validation

### Spatial GroupKFold Cross-Validation

The 22 training cities are split into 5 folds by city identity (`GroupKFold`). Within each fold, every city appears exclusively in either the training set or the validation set. This tests generalisation to geographically unobserved locations.

| Model | CV R² (mean ± std) | CV RMSE (µg/m³) | CV MAE (µg/m³) |
|:--|:--|:--|:--|
| **LightGBM** | **0.4819 ± 0.1030** | **31.20** | **21.87** |
| XGBoost | 0.4557 ± 0.1322 | 31.69 | 21.86 |
| Random Forest | 0.3592 ± 0.2588 | 33.82 | 23.49 |

LightGBM was selected for highest mean R² and lowest fold-to-fold variance.

### Final LightGBM Configuration (D4.2 Frozen)

```
learning_rate:      0.08
num_leaves:         95
max_depth:          -1 (unlimited)
min_child_samples:  50
subsample:          0.90
colsample_bytree:   0.70
reg_alpha:          0.05
reg_lambda:         3.0
n_estimators:       162 (median best_iteration across 5 folds with early stopping)
random_seed:        42
```

Estimator count was fixed at the median best_iteration from the 5-fold search rather than the maximum, preventing overfit to any single fold.

---

## 6. SHAP Feature Importance

TreeSHAP was applied to a 5,000-sample subset to rank features by mean absolute SHAP value.

| Rank | Feature | Mean |SHAP| (µg/m³) |
|:--|:--|:--|
| 1 | day_of_year_cos | 10.74 |
| 2 | latitude | 7.62 |
| 3 | surface_pressure_hpa | 6.27 |
| 4 | dew_point_c | 5.82 |
| 5 | longitude | 5.49 |
| 6 | day_of_year | 3.20 |
| 7 | wind_speed_kmh | 2.96 |

Seasonality (day_of_year_cos), geographic position (latitude, longitude), and hygrothermal conditions (dew_point_c, surface_pressure_hpa) are the dominant predictors.

**Causality note:** SHAP values quantify statistical attribution within this model, not physical causal mechanisms.

---

## 7. 2024 Temporal Holdout Evaluation

| Metric | Value |
|:--|:--|
| R² | 0.5315 |
| RMSE | 30.92 µg/m³ |
| MAE | 18.70 µg/m³ |
| Median Absolute Error | 11.65 µg/m³ |
| Mean Bias Error | +2.25 µg/m³ |
| Pearson r | 0.7453 |
| Spearman ρ | 0.7766 |
| N samples | 173,346 |

### Extreme Event Behaviour

| Threshold | N | Observed mean | Predicted mean | % Underpredicted |
|:--|:--|:--|:--|:--|
| > 100 µg/m³ | 20,153 | 147.69 | 122.51 | 69.8% |
| > 150 µg/m³ | 6,314 | 207.53 | 149.51 | 78.0% |
| > 250 µg/m³ | 1,030 | 332.48 | 185.66 | 91.0% |

---

## 8. Spatial Inference (D5)

**Snapshot:** 15 November 2024, 12:00 IST (UTC 06:30). Post-monsoon, peak annual pollution season in the Indo-Gangetic Plain.

**Grid:** 0.50° × 0.50°, bounding box 8.5°–35.5°N, 68.5°–95.5°E, India land mask (Natural Earth 110m).

**Procedure:**
1. Fetch ERA5 meteorology from Open-Meteo Archive API for each grid cell centroid at the target timestamp.
2. Construct 23-feature input vectors.
3. Apply frozen D4.2 LightGBM model (no retraining).
4. Assign support classification.
5. Output: `vaayu_ml/d5/spatial_outputs/pm25_spatial_predictions.geojson`

**Grid statistics:**

| Metric | Value |
|:--|:--|
| Total cells | 1,095 |
| Mean PM₂.₅ | 66.20 µg/m³ |
| Std PM₂.₅ | 36.16 µg/m³ |
| Supported | 930 (84.9%) |
| Caution | 143 (13.1%) |
| Extrapolation | 22 (2.0%) |

---

## 9. Limitations

- The model generalises to unmonitored locations, not unmonitored meteorological regimes. Areas with no analogous training city (Extrapolation class) may have poor accuracy.
- Severe pollution episodes are systematically underpredicted.
- The spatial snapshot represents a single synoptic moment; it does not support time-series or forecast queries.
- ERA5 native resolution (0.25°) constrains the effective spatial information content, regardless of the grid output resolution.
