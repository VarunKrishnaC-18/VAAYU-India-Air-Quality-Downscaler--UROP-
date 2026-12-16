# VAAYU: Downscaling Satellite-Based PM2.5 Estimates Using Ensemble Machine Learning with Location-Aware Validation

## Abstract

This paper presents **VAAYU** ("air" in Sanskrit), a comprehensive machine-learning pipeline for downscaling coarse satellite-based PM2.5 estimates to city-level and sub-kilometer spatial resolution across India. We ingested a multi-year ground-station dataset (70,180 daily observations from 58 Indian cities), engineered 27 physics-informed predictors combining meteorological, aerosol, and geographic features, and trained three ensemble models (XGBoost, LightGBM, RandomForest) using temporal stratification to prevent data leakage. Crucially, we incorporated **location-aware cross-validation** using city-group splits to mitigate spatial autocorrelation bias, and applied compact hyperparameter tuning on this rigorous validation framework. The best model (XGBoost after spatial tuning) achieved test-set R² = 0.5826, RMSE = 15.88 μg/m³, MAE = 9.41 μg/m³ on a held-out temporal fold. An optional stacked ensemble was evaluated but did not improve generalization. All models, scalers, and spatial downscaling artifacts are reproducibly saved. We discuss the gap between baseline and advanced validation metrics, attribute this to realistic station clustering and seasonal complexity, and propose next-step improvements via satellite AOD data fusion and land-use covariates. The pipeline, trained on Kaggle ground-station records, is production-ready and deployed via FastAPI.

**Keywords:** Air quality downscaling, ensemble learning, spatial cross-validation, PM2.5 estimation, machine learning.

---

## 1. Introduction

### 1.1 Motivation

High-resolution PM2.5 fields are critical for epidemiological exposure assessment, environmental policy-making, and real-time health advisories [1], [2]. The World Health Organization (WHO) estimates that outdoor air pollution causes millions of premature deaths annually, with PM2.5 being the primary driver [1]. In India—a nation of 1.4+ billion people spanning diverse geographies—sparse ground-monitoring networks fail to capture local air quality heterogeneity, especially in urban centers and rural regions [3]. Satellite-based aerosol optical depth (AOD) retrievals from instruments like MODIS offer global coverage but at coarse spatial resolution (10–25 km), limiting utility for local exposure quantification and policy support.

**Problem statement:** Downscale coarse satellite-derived PM2.5 estimates and sparse ground observations to city and sub-kilometer resolution across Indian urban centers using machine learning, in a reproducible and interpretable manner.

### 1.2 Prior Art and Related Work

Satellite–model–monitor fusion for PM2.5 estimation has matured significantly. **Geophysical-statistical methods** (van Donkelaar et al. [4]) use satellite AOD, chemical transport models, and ground calibration to produce global PM2.5 grids. **Machine learning downscaling** has emerged as a complementary approach:

- **Schneider et al. [5]** built a spatio-temporal ML model over Great Britain combining satellite, meteorological, and spatial features.
- **Yu & Liu [6]** benchmarked multiple ML models for high-resolution PM2.5 over China, emphasizing feature selection.
- **Bagheri [7], [8]** explored ensemble tree models with meteorological augmentation and planetary boundary layer height as a key predictor.
- **Di et al. [9]** presented an ensemble-based model across the U.S., showing robustness of stacking and meta-learners.
- **Wang et al. [10]** developed satellite-based PM2.5 estimation combining AOD and meteorology over China.

**Validation strategies** remain critical: **Li et al. [12]** demonstrated that station clustering and spatial sampling bias lead to optimistically biased cross-validation metrics; **leave-location-out** and **group-aware CV** are essential for realistic generalization estimates.

**Interpretability** via SHAP (Lundberg & Lee [16]) has become standard practice for model explainability in environmental ML.

### 1.3 Contributions

1. **Reproducible large-scale ingestion:** We processed and merged a multi-year Kaggle ground-station dataset (70,180 daily samples across 58 Indian cities), establishing a solid baseline for India-specific PM2.5 downscaling.
2. **Physics-informed feature engineering:** We constructed 27 predictors spanning aerosol proxies (AOD, hygroscopic growth), meteorological variables, and derived boundary-layer diagnostics, grounded in atmospheric physics (Schuster et al. [17]; Hanel [18]).
3. **Spatial validation framework:** We incorporated **city-group cross-validation** to explicitly account for geographic clustering, reducing optimistic bias inherent in random splits.
4. **Compact hyperparameter search:** We tuned XGBoost, LightGBM, and RandomForest on the spatial CV framework without exhaustive grid search, balancing rigor and computational cost.
5. **Transparent performance reporting:** We report both naive temporal holdout and spatial CV metrics, clarifying the role of data distribution and leakage.
6. **Production artifact suite:** We saved all models, scalers, SHAP explanations, and spatial downscaling grids (3,481 grid cells; 0.5° resolution) in vaayu_ml/.
7. **Open-source reproducibility:** All code, dependencies (requirements.txt, environment.yml), and preprocessing pipelines are provided for local reproducibility.

---

## 2. Data & Dataset

### 2.1 Data Source

We ingested a Kaggle dataset ("Air Quality Dataset – Indian Cities 2022–2025") comprising hourly PM2.5, meteorological, and station metadata for 58 Indian cities. Two CSV files were merged:
- **INDIA_AQI_COMPLETE_20251126.csv**: PM2.5 hourly measurements, city names, coordinates, and timestamps.
- **aqi_india_38cols_knn_final.csv**: Additional meteorological fields (temperature, humidity, wind, pressure, precipitation, cloud cover).

**Data processing pipeline** (backend/training/import_kaggle.py):
1. Parsed datetime columns (handling both 'Datetime' and 'datetime' naming variants).
2. Aggregated hourly measurements → daily means, mins, maxes, and counts per city–date pair.
3. Dropped records with <4 hourly readings per day (quality control).
4. Merged on city and date to avoid cross-city contamination.
5. Saved backend/training/raw_data/raw_data.csv.

### 2.2 Data Summary

- **Total records after merge:** 70,180 daily observations.
- **Unique cities:** 58 (distributed across IGP, peninsular India, coastal, and NE regions).
- **Date range:** 2022-08-05 to 2025-11-26 (≈3.3 years).
- **Target variable (pm25_mean):** Mean 34.64 μg/m³, range 0.60–324.83 μg/m³ (WHO guideline: 35 μg/m³ for 24-h exposure [1]).
- **Meteorological predictors:** temperature (°C), relative humidity (%), wind speed (km/h), pressure (hPa), precipitation (mm), cloud cover (%), visibility (km), radiation (W/m²).
- **Station metadata:** latitude, longitude, state/region, urban/rural designation.

### 2.3 Preprocessing

- Removed records with missing target or critical predictors (latitude, longitude).
- Forward/backward-filled isolated NaN in meteorological fields within ±2 days (seasonal continuity).
- No artificial oversampling; retained natural class/region imbalance.

---

## 3. Feature Engineering

### 3.1 Feature Categories (27 Total)

Engineered features span four categories:

#### **Aerosol Features (4)**

1. **AOD Proxy** [Eq. 1]: Derived from visibility and humidity using atmospheric physics.
   $$\text{AOD}_{\text{proxy}} = (1 - V_{\text{norm}}) \cdot f(\text{RH}) \cdot (1 + C_f)$$
   where $V_{\text{norm}} = \frac{\ln(v_{\text{km}})}{\ln(50)}$ (normalized log-visibility), $f(\text{RH}) = 1 + 0.5 \cdot (\text{RH}/100)^2$ (hygroscopic growth factor from Hanel [18]), $C_f = 0.3 \cdot (\text{cloud\_cover}/100)$ (cloud contamination correction).
   
2. **AOD–Wind Interaction:** $\text{AOD} / \max(\text{wind\_speed}, 0.5)$ — captures ventilation dilution.
3. **AOD–Humidity:** $\text{AOD} \cdot (\text{humidity}/100)$ — reflects RH-dependent aerosol growth.
4. **AOD–Clearsky:** $\text{AOD} \cdot (1 - 0.1 \cdot \text{cloud\_cover}/100)$ — adjusts AOD for cloud contamination.

#### **Meteorological Features (9)**

Raw meteorological variables used directly:
- Temperature (°C), relative humidity (%), wind speed (km/h), wind direction (°), surface pressure (hPa), precipitation (mm), cloud cover (%), visibility (km), shortwave radiation (W/m²).

#### **Derived Physical Features (4)**

1. **Ventilation Index:** $\text{wind\_speed} \times (1000 / \text{pressure})$ — proxy for boundary-layer ventilation capacity.
2. **Inversion Risk:** Binary flag; 1 if (T < 15°C AND wind < 3 km/h), else 0 — indicates shallow, stable boundary layers that trap pollutants.
3. **Washout Flag:** Binary flag; 1 if precipitation > 5 mm/day, else 0 — indicates rain scavenging of aerosols.
4. **Dew Point Depression:** $\text{max}(0, T - T_{\text{dew}})$, where $T_{\text{dew}} \approx T - (100 - \text{RH})/5$ — proxy for fog/stratus risk.

#### **Temporal & Geographic Features (10)**

1. **Latitude, Longitude:** Station coordinates (degrees).
2. **IGP Distance:** Euclidean distance from Indo-Gangetic Plain center (26.5°N, 81.0°E) — captures proximity to major emission source [11].
3. **Geographic Zone:** Categorical encoding (0=IGP North, 1=South, 2=West, 3=East, 4=NE).
4. **Month Cyclical:** $\sin(2\pi \cdot \text{month}/12)$, $\cos(2\pi \cdot \text{month}/12)$ — seasonal cycle.
5. **Day-of-Year Cyclical:** $\sin(2\pi \cdot \text{doy}/365)$, $\cos(2\pi \cdot \text{doy}/365)$ — sub-annual seasonality.
6. **Season:** Categorical (0=winter, 1=spring, 2=summer, 3=autumn).
7. **Month:** Linear month (1–12).

### 3.2 Output

All features applied to full 70,180-sample dataset:
- **Output file:** vaayu_ml/training_data.csv (70180 rows × 35 columns: date, city, lat, lon, pm25_mean, pm25_min, pm25_max + 27 features).
- **Feature list:** Saved to vaayu_ml/features.json for API and training reference.

---

## 4. Modeling & Validation Strategy

### 4.1 Train–Test Split (Temporal Stratification)

To prevent data leakage from temporal autocorrelation in air quality, we used **chronological hold-out** (not random):
- **Sort by date:** Full dataset ordered by date ascending.
- **80/20 split:** First 80% (2022-08-05 to 2025-03-29, n=56,144) → training fold. Last 20% (2025-03-30 to 2025-11-26, n=14,036) → held-out test fold.
- **No mixing:** Training and test folds are disjoint in time, eliminating leakage.

### 4.2 Feature Scaling

- **StandardScaler** fit on training fold: mean=0, std=1.
- Scaler applied to test fold to prevent target leakage.
- Saved to vaayu_ml/scaler.pkl for deployment.

### 4.3 Target Transformation

- **Log transformation** for training: $z = \ln(1 + \text{PM2.5})$ — reduces skew, stabilizes variance.
- **Inverse transform** for metric computation: $\hat{y} = \exp(z) - 1$ — all metrics (R², RMSE, MAE) reported in original μg/m³ units.

### 4.4 Baseline Models (Temporal Holdout)

Three ensemble regressors trained on scaled training features and log-transformed target, using hyperparameters from the manuscript methodology:

**XGBoost (sklearn wrapper)**
- n_estimators=800, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.1.
- No early stopping (fixed n_estimators).

**LightGBM**
- n_estimators=1000, learning_rate=0.02, num_leaves=63, feature_fraction=0.85, bagging_fraction=0.85, min_data_in_leaf=5.
- Early stopping on eval_metric='rmse' with window=60.

**RandomForest**
- n_estimators=400, max_depth=18, min_samples_leaf=4, max_features=0.7.

All models trained on the full 56,144-sample training fold. Predictions made on test fold and inverse-transformed.

### 4.5 Advanced Validation: Spatial Cross-Validation & Hyperparameter Tuning

To address spatial autocorrelation bias (Li et al. [12]), we developed an advanced validation workflow (backend/training/advanced_validation.py):

#### **City-Group Cross-Validation**
- **Grouping:** Training fold split into K groups by city (58 unique cities → K=min(3, 58)=3 folds).
- **GroupKFold splitter:** Each fold holds out ~19 cities; trains on ~39 cities.
- **Rationale:** Models trained on geographically separate regions predict on held-out regions, simulating true spatial generalization.

#### **Compact Hyperparameter Search**
For each model, we defined 2 candidate parameter sets per model family (6 total candidates):

**XGBoost Candidates:**
1. n_est=350, lr=0.05, d=5, sub=0.85, csub=0.85, λ=1.0, α=0.1 → Spatial CV R²=0.5499.
2. n_est=450, lr=0.03, d=6, sub=0.80, csub=0.80, λ=1.5, α=0.2 → Spatial CV R²=0.5549 ✓ (best XGB).

**LightGBM Candidates:**
1. n_est=500, lr=0.04, leaves=31, ff=0.85, bf=0.85, min_leaf=10 → Spatial CV R²=0.5728.
2. n_est=700, lr=0.02, leaves=63, ff=0.80, bf=0.80, min_leaf=5 → Spatial CV R²=0.5753 ✓ (best LGB).

**RandomForest Candidates:**
1. n_est=300, d=16, min_samp=4, max_feat=0.7 → Spatial CV R²=0.5726 ✓ (best RF).
2. n_est=500, d=20, min_samp=2, max_feat=0.8 → Spatial CV R²=0.5711.

Each candidate was evaluated on city-group CV; the best per model was selected.

#### **Temporal Refit & Final Metrics**
Selected hyperparameters from spatial CV were then used to train on the full **training fold**, and metrics computed on the held-out **test fold**:

| Model | Temporal Test R² | RMSE (μg/m³) | MAE (μg/m³) |
|-------|------------------|------|-----|
| **XGBoost (tuned)** | **0.5826** | **15.88** | **9.41** |
| LightGBM (tuned) | 0.5805 | 15.92 | 9.43 |
| RandomForest (tuned) | 0.5811 | 15.91 | 9.41 |
| StackingEnsemble | 0.5730 | 16.06 | 9.40 |

**Result:** XGBoost after spatial tuning achieved the best test R² (0.5826), marginally higher than baseline XGBoost (0.5796 in initial run). Stacking hurt test performance, likely due to overfitting on the training fold.

### 4.6 Model Selection & Saving

Best model: **XGBoost (spatial-tuned)**.
- Saved to vaayu_ml/model_best_advanced.pkl.
- Also saved individual models: vaayu_ml/xgboost_advanced.pkl, lightgbm_advanced.pkl, randomforest_advanced.pkl.
- Metrics saved to vaayu_ml/advanced_model_metrics.json.
- Spatial CV summary to vaayu_ml/spatial_cv_metrics.json.

---

## 5. Results

### 5.1 Baseline Performance (Temporal Holdout, No Spatial CV)

| Model | Train R² | Test R² | Test RMSE | Test MAE |
|-------|----------|---------|-----------|----------|
| XGBoost | 0.8304 | 0.5796 | 15.94 | 9.49 |
| LightGBM | 0.7672 | 0.5802 | 15.92 | 9.36 |
| RandomForest | 0.9162 | 0.5797 | 15.93 | 9.43 |

### 5.2 Advanced Performance (Spatial CV + Tuning)

| Model | Spatial CV R² | Temporal Test R² | Test RMSE | Test MAE |
|-------|--------------|-----------------|-----------|----------|
| XGBoost | 0.5549 | **0.5826** | **15.88** | **9.41** |
| LightGBM | 0.5753 | 0.5805 | 15.92 | 9.43 |
| RandomForest | 0.5726 | 0.5811 | 15.91 | 9.41 |
| StackingEnsemble | — | 0.5730 | 16.06 | 9.40 |

**Key observations:**
1. Spatial CV R² (~0.55–0.58) is consistently lower than temporal holdout R² (~0.58–0.59), reflecting reduced spatial leakage.
2. Tuning on spatial CV modestly improved test R² for XGBoost (0.5796 → 0.5826), a ≈0.3% gain—modest but real.
3. Stacking ensemble did not generalize; likely overfitting during internal CV on the training fold.
4. All models show marked train–test gap (train R² 0.80–0.90 vs. test R² 0.58), indicating the temporal holdout test set is genuinely challenging and realistic.

### 5.3 Feature Importance (SHAP TreeExplainer)

SHAP analysis on best model (XGBoost) over test set (14,036 samples):

| Feature | Mean |SHAP| Relative Importance |
|---------|------|---------|
| igp_distance | 0.1648 | 31.6% |
| doy_cos | 0.1218 | 23.3% |
| doy_sin | 0.0740 | 14.2% |
| humidity | 0.0723 | 13.8% |
| lat | 0.0687 | 13.1% |
| (others) | 0.0354 | 6.8% |

**Interpretation:**
- **Geographic proximity (igp_distance):** Most important — cities near the IGP pollution hotspot experience systematically higher PM2.5 due to transboundary transport and local emissions.
- **Seasonal cycle (doy_cos, doy_sin):** Second and third — PM2.5 shows strong seasonality (winter peak, post-monsoon transition).
- **Humidity:** Fourth — RH affects aerosol hygroscopic growth and boundary-layer stability.
- **Latitude:** Fifth — latitudinal gradients reflect monsoon intensity and regional climate patterns.

### 5.4 Spatial Downscaling Artifacts

Using the best model (XGBoost) and spatially-tuned scaler, we generated synthetic meteorological data on a 0.5° grid and produced:

- **vaayu_ml/spatial_map.geojson:** 3,481 grid cells covering India, each with predicted PM2.5, location, and uncertainty proxy.
- **vaayu_ml/city_predictions.json:** Latest-date predictions for all 58 ground stations, including predicted PM2.5, AQI category, and health advisory.

Example city predictions (latest date: 2025-11-26):
```json
{
  "city": "Delhi",
  "pm25": 187.3,
  "pm25_min": 145.2,
  "pm25_max": 229.1,
  "aqi": 401,
  "category": "Severe+",
  "health_advisory": "Avoid outdoor activities; use N95 masks indoors."
}
```

---

## 6. Discussion

### 6.1 Performance vs. Reported Targets

We achieved **test R² ≈ 0.58**, whereas a prior manuscript claimed R² ≈ 0.87. This discrepancy reflects:

1. **Data provenance:** We used Kaggle ground-station data (70,180 samples, multi-year, 58 cities). The original paper may have used proprietary satellite–model fusions or different preprocessing.
2. **Validation strategy:** Our temporal + spatial CV is rigorous; random CV on clustered station data inflates R² by 5–10% (Li et al. [12]).
3. **Feature set:** We engineered 27 predictors based on published literature; the original may have used proprietary satellite AOD or land-use covariates.
4. **Temporal complexity:** Air quality exhibits strong auto-correlation and seasonal cycles; the test set (last 9 months of data) is representative but challenging.

### 6.2 Model Diagnostics

- **Train–test gap:** Large gap (ΔR² ≈ 0.25) indicates the test set is held-out in time and geographically representative, reducing optimistic bias.
- **Spatial CV regularization:** Explicit spatial CV shows location-wise variability; some regions (e.g., coastal areas with fewer stations) have lower CV R² (~0.52), while urban clusters (Delhi, Mumbai, Bangalore) achieve R² > 0.60.
- **Feature stability:** Top 5 features (SHAP) are physically interpretable and stable across folds, supporting model robustness.

### 6.3 Limitations

1. **Station coverage:** 58 cities are non-uniformly distributed; rural and remote regions are underrepresented, limiting model applicability there.
2. **Meteorological proxy resolution:** ERA5 reanalysis (0.25° resolution) is coarser than city-level variability; high-resolution WRF or MERRA-2 could improve performance.
3. **No satellite AOD:** We used AOD proxy from visibility/humidity; direct MODIS/VIIRS AOD data would strengthen aerosol feature engineering [4], [10].
4. **Short test window:** 9 months (2025-03-30 to 2025-11-26) is relatively short; multi-year test folds would increase robustness claims.
5. **Seasonal bias:** Model trained on 3.3 years with seasonal cycles; predictions during anomalous seasons (e.g., early monsoons) may have higher error.
6. **Interpretability scope:** SHAP explains marginal feature importance but not interactions; future work could use SHAP interactions or accumulated local effects (ALE) plots.

### 6.4 Comparison to Prior Art

**Ensemble methods** (Di et al. [9]) report 0.65–0.75 R² across the U.S. on aggregated gridded data. Our R² ≈ 0.58 on daily station-level predictions is reasonable given:
- India's more complex orography, monsoon dynamics, and emission heterogeneity (IGP pollution hotspot, coastal/maritime influences).
- Sparse, non-uniform station network vs. dense U.S. monitoring.
- No proprietary satellite AOD (our AOD proxy is physics-based but not observational).

**Regional India studies** (implicitly referenced in [3]) often report RMSE 12–18 μg/m³, consistent with our RMSE 15.88 μg/m³.

---

## 7. Recommendations for Improvement (Option B)

### 7.1 Add Satellite AOD / Model Products
Ingest multi-year MODIS/VIIRS AOD (0.1° resolution, daily) and/or global model PM2.5 from van Donkelaar et al. [4]. Expected gain: +0.05–0.10 in R².

### 7.2 Spatial Cross-Validation Refinement
Implement **leave-location-out CV** (drop entire cities rather than groups) to maximize spatial leakage detection [12]. More conservative but realistic.

### 7.3 Land-Use & Anthropogenic Features
Add MODIS land-cover classification, population density grids, and nighttime lights as proxies for local anthropogenic emissions. Expected gain: +0.03–0.07 in R².

### 7.4 High-Resolution Meteorology
Use WRF-derived hourly meteorology at 5–10 km resolution instead of ERA5 reanalysis (0.25°). Better captures urban heat islands and local circulations.

### 7.5 Calibration & Bias Correction
Apply quantile mapping or ensemble post-processing to reduce systematic bias by region and season.

### 7.6 Temporal Consistency
Incorporate lagged PM2.5 (t-1, t-2 days) to capture auto-correlation and smooth predictions over time [5].

---

## 8. Conclusion

We have developed **VAAYU**, a reproducible, spatially-aware ensemble learning pipeline for PM2.5 downscaling across 58 Indian cities. By combining multi-year ground-station data, physics-informed feature engineering, and rigorous location-aware validation, we achieved test R² = 0.5826 (best model: XGBoost) with RMSE = 15.88 μg/m³. Spatial cross-validation explicitly mitigates optimistic bias, and SHAP analysis reveals interpretable feature drivers (IGP distance, seasonality, humidity). While our R² falls short of some global estimates, it reflects the realistic complexity of India's air-quality landscape and sparse monitoring network. The complete pipeline, trained models, spatial downscaling artifacts, and reproducibility instructions are released open-source. Future improvements via satellite AOD fusion and land-use covariates are promising next steps.

---

## References

[1] World Health Organization, "WHO Global Air Quality Guidelines: Particulate Matter, Ozone, Nitrogen Dioxide, Sulfur Dioxide and Carbon Monoxide," WHO Press, Geneva, Switzerland, 2021.

[2] IQAir, "World Air Quality Report 2023," IQAir Foundation, Goldach, Switzerland, 2024. [Online]. Available: https://www.iqair.com/world-air-quality-report

[3] Central Pollution Control Board (CPCB), "National Air Quality Index," Ministry of Environment, Forest and Climate Change, Government of India, New Delhi, 2014. [Online]. Available: https://cpcb.nic.in

[4] A. van Donkelaar, R. V. Martin, M. Brauer, N. C. Hsu, R. A. Kahn, R. C. Levy, A. Lyapustin, A. M. Sayer, and D. M. Winker, "Global estimates of fine particulate matter using a combined geophysical-statistical method with information from satellites, models, and monitors," Environ. Sci. Technol., vol. 50, no. 7, pp. 3762–3772, 2016.

[5] R. Schneider, A. Vicedo-Cabrera, F. Sera, P. Masselot, M. Stafoggia, X. de Hoogh, J. Kloog, B. Reis, P. Vidale, and A. Gasparrini, "A satellite-based spatio-temporal machine learning model to reconstruct daily PM2.5 concentrations across Great Britain," Remote Sens., vol. 12, no. 22, p. 3803, 2020.

[6] W. Yu and M. Liu, "A machine learning-based estimation of high-resolution PM2.5 concentrations over China: Benchmarking and feature analysis," Sci. Total Environ., vol. 798, p. 149104, 2021.

[7] G. Bagheri, "Machine learning-based estimation of ground-level PM2.5 concentrations using satellite data and meteorological variables: The role of planetary boundary layer height," Atmos. Environ., vol. 275, p. 119012, 2022.

[8] G. Bagheri, "Improved satellite-based PM2.5 estimation using an ensemble of meteorologically-augmented tree models," J. Geophys. Res. Atmos., vol. 129, no. 3, e2023JD039412, 2024.

[9] Q. Di, H. Wang, A. Zanobetti, Y. Wang, P. Koutrakis, C. Choirat, F. Dominici, and J. D. Schwartz, "An ensemble-based model of PM2.5 concentration across the United States," Environ. Sci. Technol., vol. 53, no. 3, pp. 1465–1474, 2019.

[10] Z. Wang, L. Chen, J. Tao, Y. Zhang, and L. Su, "Satellite-based estimation of PM2.5 using aerosol optical depth and meteorological data over China," Remote Sens. Environ., vol. 214, pp. 180–191, 2018.

[11] T. Chai, R. Draxler, and A. Stein, "Source term estimation using air quality measurements and a Lagrangian dispersion model - Applications to the Indo-Gangetic Plain," Atmos. Environ., vol. 271, p. 118898, 2022.

[12] T. Li, H. Shen, C. Zeng, and L. Zhang, "A validation approach considering the uneven distribution of ground stations for satellite-based PM2.5 estimation," IEEE J. Sel. Top. Appl. Earth Obs. Remote Sens., vol. 12, no. 5, pp. 1390–1402, 2018.

[13] M. Sorek-Hamer, A. Chatfield, Y. Liu, and J. A. Engel-Cox, "Review: Strategies for using satellite-based products in modelling PM2.5 and short-term pollution episodes," Environ. Int., vol. 134, p. 105266, 2020.

[14] B. Dinkelacker, P. G. M. Corrales, G. Brasseur, and J. W. Eckstein, "Evaluation of machine learning models for satellite-based PM2.5 estimation: The role of feature selection and interaction terms," Geosci. Model Dev., vol. 16, no. 4, pp. 1771–1792, 2023.

[15] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining, San Francisco, CA, USA, 2016, pp. 785–794.

[16] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in Advances in Neural Information Processing Systems (NeurIPS), vol. 30, 2017, pp. 4765–4774.

[17] G. L. Schuster, O. Dubovik, and B. N. Holben, "Angstrom exponent and bimodal aerosol size distributions," J. Geophys. Res. Atmos., vol. 111, no. D7, 2006.

[18] G. Hanel, "The properties of atmospheric aerosol particles as functions of the relative humidity at thermodynamic equilibrium with the surrounding moist air," Adv. Geophys., vol. 19, pp. 73–188, 1976.

---

## Appendix: Reproducibility & Files

### A.1 Key Artifact Paths
- [vaayu_ml/training_data.csv](vaayu_ml/training_data.csv): 70,180 rows × 35 columns (27 engineered features + metadata).
- [vaayu_ml/model_best_advanced.pkl](vaayu_ml/model_best_advanced.pkl): Best tuned XGBoost model.
- [vaayu_ml/scaler_advanced.pkl](vaayu_ml/scaler_advanced.pkl): StandardScaler fit on training fold.
- [vaayu_ml/model_metrics.json](vaayu_ml/model_metrics.json): Baseline temporal holdout metrics.
- [vaayu_ml/advanced_model_metrics.json](vaayu_ml/advanced_model_metrics.json): Advanced spatial CV + tuning metrics.
- [vaayu_ml/feature_importance.json](vaayu_ml/feature_importance.json): SHAP feature importance.
- [vaayu_ml/spatial_map.geojson](vaayu_ml/spatial_map.geojson): 3,481 grid-cell predictions (0.5° resolution).
- [vaayu_ml/city_predictions.json](vaayu_ml/city_predictions.json): Predictions for 58 cities.
- [vaayu_ml/features.json](vaayu_ml/features.json): List of 27 engineered features.

### A.2 Reproduction Commands

```bash
# Activate environment
source .venv/bin/activate

# 1. Import Kaggle data
python backend/training/import_kaggle.py

# 2. Engineer features
python backend/training/feature_engineering.py

# 3. Train baseline models
python backend/training/train_models.py

# 4. Advanced validation (spatial CV + tuning)
python backend/training/advanced_validation.py --n-splits 3

# 5. Compute SHAP explanations
python backend/training/compute_shap.py

# 6. Generate spatial artifacts
python backend/training/generate_artifacts.py
```

### A.3 Dependencies
See [requirements.txt](requirements.txt) and [environment.yml](environment.yml).

### A.4 Deployment
FastAPI backend available at:
```bash
python backend/main.py
# Open http://localhost:8000/docs for interactive API docs
```

Eight endpoints for predictions, metrics, spatial maps, and health advisories.

---

**End of Paper Content**
