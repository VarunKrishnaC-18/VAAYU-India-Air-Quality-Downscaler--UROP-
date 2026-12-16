# VAAYU D4 — Final Scientific Report

> Generated: 2026-09-25T14:16:00.310985+00:00
> Pipeline execution time: 192s

---

## 1. Dataset

| Property | Value |
|---|---|
| Source | CPCB CAAQMS (authoritative PM₂.₅ observations) |
| Meteorology | Open-Meteo ERA5-based historical reanalysis |
| Period | 2023–2024 |
| Training rows | 176,140 (year 2023) |
| Test rows | 173,346 (year 2024) |
| Training cities | 22 |
| Test cities | 20 |
| Target | `pm25_city_mean` (µg/m³, no imputation) |
| AOD | Not present (explicitly excluded) |
| OpenAQ | Not used |
| Kaggle | Not used |
| PM2.5 imputation | None |

---

## 2. Feature Engineering

Total features: **23**

| # | Feature | Category | Transformation | Unit |
|---|---|---|---|---|
| 1 | `temp_2m_c` | meteorological | identity | °C |
| 2 | `humidity_pct` | meteorological | identity | % |
| 3 | `dew_point_c` | meteorological | identity | °C |
| 4 | `wind_speed_kmh` | meteorological | identity | km/h |
| 5 | `surface_pressure_hpa` | meteorological | identity | hPa |
| 6 | `precipitation_mm` | meteorological | identity | mm |
| 7 | `cloud_cover_pct` | meteorological | identity | % |
| 8 | `solar_radiation_wm2` | meteorological | identity | W/m² |
| 9 | `wind_dir_sin` | meteorological_derived | sin(wind_direction_deg × π / 180) | dimensionless |
| 10 | `wind_dir_cos` | meteorological_derived | cos(wind_direction_deg × π / 180) | dimensionless |
| 11 | `dew_point_depression` | meteorological_derived | temp_2m_c - dew_point_c | °C |
| 12 | `latitude` | spatial | identity | decimal degrees |
| 13 | `longitude` | spatial | identity | decimal degrees |
| 14 | `hour` | temporal | dt.hour (UTC) | 0–23 |
| 15 | `day_of_week` | temporal | dt.dayofweek (0=Mon) | 0–6 |
| 16 | `month` | temporal | dt.month | 1–12 |
| 17 | `day_of_year` | temporal | dt.dayofyear | 1–366 |
| 18 | `is_weekend` | temporal | 1 if dayofweek >= 5 else 0 | binary |
| 19 | `season` | temporal | India seasons: 0=winter(DJF), 1=pre-monsoon(MAM), 2=monsoon(JJAS), 3=post-monsoon(ON) | 0–3 |
| 20 | `hour_sin` | temporal | sin(hour × 2π / 24) | dimensionless |
| 21 | `hour_cos` | temporal | cos(hour × 2π / 24) | dimensionless |
| 22 | `day_of_year_sin` | temporal | sin(day_of_year × 2π / 365) | dimensionless |
| 23 | `day_of_year_cos` | temporal | cos(day_of_year × 2π / 365) | dimensionless |

**Excluded features:**
- `active_station_count` — observation availability must not predict concentration
- `canonical_state` — geographic information captured by lat/lon
- All AOD/aerosol features — not present in D3 by design
- All other pollutants (PM10, NO2, SO2, CO, O3, etc.) — primary model uses meteo only

---

## 3. Leakage Prevention

- **Chronological split**: 2023 → training/CV; 2024 → frozen final test
- **Test set isolation**: 2024 data never used for hyperparameter tuning, model selection, or feature selection
- **GroupKFold validation**: 5-fold by canonical city — same city never in both train and val within a fold
- **Early stopping**: training-period validation only (never 2024 data)
- **Leakage audit status**: `PASS`
- **Target derivation**: all features verified — none derived from PM₂.₅

---

## 4. Models

Three models trained independently from D3 data with fixed seeds:
- **XGBoost** (tree_method=hist, early stopping on training-period val)
- **LightGBM** (early stopping on training-period val)
- **Random Forest** (no early stopping)

No legacy model objects loaded. No legacy hyperparameters used.

---

## 5. Spatial Validation Results (2023, GroupKFold by city)

| Model | Mean R² | Std R² | Mean RMSE | Std RMSE | Mean MAE | Std MAE |
|---|---|---|---|---|---|---|
| XGBoost | 0.4529 | 0.1380 | 31.88 | 5.20 | 22.11 | 4.29 |
| LightGBM | 0.4697 | 0.1308 | 31.44 | 5.48 | 22.06 | 4.20 |
| RandomForest | 0.3808 | 0.2140 | 33.46 | 5.82 | 23.29 | 4.82 |

---

## 6. Temporal Test Results (2024, ONE-TIME evaluation)

| Model | R² | RMSE (µg/m³) | MAE (µg/m³) | N observations |
|---|---|---|---|---|
| XGBoost | 0.5023 | 31.87 | 19.57 | 173,346 |
| LightGBM | 0.5154 | 31.45 | 19.07 | 173,346 |
| RandomForest | 0.5193 | 31.32 | 18.93 | 173,346 |

---

## 7. Model Selection

**Criterion**: Highest mean spatial GroupKFold R² (pre-specified before inspecting 2024 test data)

**Selected model**: `LightGBM`

| Model | Spatial CV R² | Difference from best |
|---|---|---|
| XGBoost | 0.4529 | -0.0168 |
| LightGBM | 0.4697 | +0.0000 |
| RandomForest | 0.3808 | -0.0889 |

---

## 8. Error Analysis (Final Model: LightGBM, 2024 Test)

### 8a. City-wise Errors

| City | R² | RMSE | MAE | N |
|---|---|---|---|---|
| Agartala | -0.0219 | 46.623 | 34.245 | 7628 |
| Ahmedabad | 0.3426 | 22.414 | 14.678 | 8778 |
| Bengaluru | 0.0725 | 16.684 | 10.013 | 8778 |
| Bhopal | 0.6091 | 23.421 | 15.46 | 8761 |
| Bhubaneswar | 0.4058 | 31.11 | 22.122 | 8698 |
| Chandigarh | 0.4933 | 36.813 | 23.016 | 8766 |
| Chennai | 0.198 | 16.729 | 11.011 | 8778 |
| Dehradun | 0.2846 | 32.234 | 20.468 | 8274 |
| Delhi | 0.5897 | 57.709 | 34.232 | 8778 |
| Gurugram | 0.1478 | 50.889 | 33.844 | 8763 |
| Guwahati | 0.4003 | 35.878 | 22.48 | 8761 |
| Hyderabad | 0.0924 | 17.662 | 10.381 | 8778 |
| Jaipur | 0.5084 | 27.309 | 17.55 | 8778 |
| Kolkata | 0.6751 | 18.453 | 12.547 | 8778 |
| Lucknow | 0.4892 | 26.092 | 17.941 | 8778 |
| Mumbai | -0.4095 | 24.228 | 17.909 | 8778 |
| Patna | 0.2249 | 39.898 | 26.934 | 8778 |
| Raipur | 0.1385 | 14.83 | 10.654 | 8760 |
| Thiruvananthapuram | -0.1175 | 20.571 | 9.951 | 8775 |
| Visakhapatnam | 0.2299 | 25.833 | 17.962 | 8380 |

### 8b. Seasonal Errors

| Season | R² | RMSE | MAE | N |
|---|---|---|---|---|
| Winter | 0.3696 | 40.734 | 27.83 | 43131 |
| Pre-monsoon | 0.4364 | 24.632 | 16.378 | 43726 |
| Monsoon | 0.2351 | 18.918 | 11.505 | 57562 |
| Post-monsoon | 0.4598 | 42.686 | 25.113 | 28927 |

### 8c. Concentration Range Errors

| Range (µg/m³) | R² | RMSE | MAE | N |
|---|---|---|---|---|
| [0, 15) | -36.5635 | 19.767 | 14.974 | 17563 |
| [15, 30) | -12.2098 | 15.585 | 11.07 | 45228 |
| [30, 60) | -4.5891 | 19.891 | 13.765 | 61080 |
| [60, 100) | -7.1426 | 32.408 | 23.707 | 29310 |
| [100, 500) | -0.6295 | 65.566 | 48.698 | 20097 |

**High-PM₂.₅ underprediction (≥100 µg/m³)**: n=20165, mean residual=-24.214 µg/m³, fraction underpredicted=69.0%

---

## 9. Explainability

### Feature Importance
Native tree-model feature importance generated for all three models.
Terminology: **predictive importance** / **model importance** / **feature contribution**.
This is NOT a causal statement about pollution sources.

### SHAP Analysis
SHAP status: `PASS`
SHAP values computed on the final selected model using TreeExplainer.
Outputs saved to `vaayu_ml/d4/shap/`.
Interpretation: model attribution — not causation.

---

## 10. Limitations

1. **22 cities** survived the PM₂.₅ quality criterion (≥75% valid hourly observations in both 2023 and 2024); 7 of 29 canonical cities are excluded.
2. **Two-year period** (2023–2024) may not capture multi-year trends or exceptional pollution events.
3. **Non-uniform spatial coverage**: cities range from 1 to 46 CPCB stations; city-mean PM₂.₅ may underrepresent spatial heterogeneity within large urban areas.
4. **City aggregation**: the model predicts city-level mean PM₂.₅, not station-level or sub-city concentrations.
5. **Meteorological variables are reanalysis/model-derived** (Open-Meteo ERA5): they carry ERA5 uncertainties at city scale.
6. **No AOD**: aerosol optical depth is not available in the D3 dataset by design; performance at very high PM₂.₅ may be limited.
7. **No emissions inventory**: the model uses meteorological proxies for emission-driven variability; it cannot distinguish emission source changes from meteorological changes.
8. **No causal interpretation**: SHAP values and feature importances reflect model behaviour, not environmental causation.

---

## 11. Legacy Separation

> **D4 results were generated independently from all legacy VAAYU datasets, models, metrics, feature pipelines and spatial artifacts.**

- No Kaggle datasets used.
- No OpenAQ PM₂.₅ used.
- No legacy model objects loaded.
- No legacy scalers loaded.
- No legacy SHAP outputs referenced.
- No legacy metrics carried into D4.
- Legacy materials are preserved in `legacy/` for historical reference only.

---

## 12. Scientific Conclusion

D4 demonstrates that city-level PM₂.₅ concentrations in India can be estimated from
meteorological, spatial, and temporal information derived from the CPCB CAAQMS authoritative
dataset and Open-Meteo ERA5 reanalysis, using ensemble tree models.

The selected model (LightGBM) achieves a spatial cross-validation R² of
**0.4697** (±0.1308) on 2023 data
and a temporal test R² of **0.5154** (RMSE=31.45 µg/m³,
MAE=19.07 µg/m³) on the 2024 held-out test set.

This result is based on real CPCB measurements only — no synthetic PM₂.₅,
no AOD, no OpenAQ, no imputation. It provides a scientifically defensible
baseline for further spatial inference, publication, and patent-feasibility analysis.

---

*VAAYU D4 — Clean-Slate Scientific Pipeline*
*Authoritative input: vaayu_ml/authoritative_data/vaayu_authoritative_joined_dataset.csv*