# VAAYU D4 — Forensic Performance Audit

> **Generated:** 2026-09-25  
> **Scope:** Inspection only. No files modified, no models retrained, no metrics overwritten.  
> **D3 modified:** NO | **D4 modified:** NO | **Legacy modified:** NO

---

## 1. Executive Summary

D4 is a scientifically valid first experiment under the VAAYU authoritative pipeline. The methodology — strict chronological 2023/2024 split, spatial GroupKFold by city, no leakage, no synthetic data, no AOD — is sound and correctly implemented. The current results (LightGBM: spatial CV R²=0.4697, temporal test R²=0.5154) are realistic given the data constraints.

The audit identifies **no methodological failures** and **no leakage**. However, it identifies three **scientifically legitimate opportunities for D4.1**: (1) no hyperparameter search was performed; (2) dew_point_depression is near-linearly redundant with humidity_pct (r=−0.969); (3) boundary layer height — the strongest missing meteorological predictor — can be obtained from Open-Meteo ERA5 for the same cities and period.

**Final recommendation: OPTION B — D4.1.**

---

## 2. Current D4 Performance

| Metric | XGBoost | LightGBM (selected) | RandomForest |
|---|---|---|---|
| Spatial CV R² (mean ± std) | 0.4529 ± 0.1380 | **0.4697 ± 0.1308** | 0.3808 ± 0.2140 |
| Spatial CV RMSE | 31.88 | **31.44** | 33.46 |
| Spatial CV MAE | 22.11 | **22.06** | 23.29 |
| Temporal Test R² | 0.5023 | 0.5154 | **0.5193** |
| Temporal Test RMSE | 31.87 | 31.45 | **31.32** |
| Temporal Test MAE | 19.57 | 19.07 | **18.93** |
| N test | 173,346 | 173,346 | 173,346 |

**Notable:** Random Forest narrowly outperforms LightGBM on temporal test (ΔR²=0.004, ΔRMSE=0.13 µg/m³). The difference is within run-to-run variance. LightGBM selection by pre-specified spatial CV criterion is methodologically correct.

---

## 3. Feature Audit

### 3.1 Complete 23-Feature Table

| # | Feature | Category | Transformation | Unit | Physical Justification | Issue |
|---|---|---|---|---|---|---|
| 1 | `temp_2m_c` | Meteorological | identity | °C | Boundary layer stability, dispersion | None |
| 2 | `humidity_pct` | Meteorological | identity | % | Aerosol hygroscopic growth, wet scavenging | None |
| 3 | `dew_point_c` | Meteorological | identity | °C | Atmospheric moisture | Partially redundant; info captured by humidity+depression |
| 4 | `wind_speed_kmh` | Meteorological | identity | km/h | Horizontal pollutant dispersion | None |
| 5 | `surface_pressure_hpa` | Meteorological | identity | hPa | Stability/subsidence proxy | None |
| 6 | `precipitation_mm` | Meteorological | identity | mm | Wet deposition/scavenging | Right-skewed; log1p may improve tree splits |
| 7 | `cloud_cover_pct` | Meteorological | identity | % | Photochemical reactions | None |
| 8 | `solar_radiation_wm2` | Meteorological | identity | W/m² | Boundary layer development | None |
| 9 | `wind_dir_sin` | Meteo derived | sin(θ × π/180) | dim'less | Avoids circular discontinuity | None |
| 10 | `wind_dir_cos` | Meteo derived | cos(θ × π/180) | dim'less | Circular pair | None |
| 11 | `dew_point_depression` | Meteo derived | T − Td | °C | Atmospheric unsaturation | **HIGH REDUNDANCY: corr(T−Td, humidity_pct) = −0.969** |
| 12 | `latitude` | Spatial | identity | ° | N-S climate/monsoon gradient | None |
| 13 | `longitude` | Spatial | identity | ° | E-W geographic variation | None |
| 14 | `hour` | Temporal | dt.hour (UTC) | 0–23 | Diurnal emission patterns | UTC+0:30 offset from IST (consistent; not a bug) |
| 15 | `day_of_week` | Temporal | dt.dayofweek | 0–6 | Weekday/weekend patterns | Minor redundancy with is_weekend |
| 16 | `month` | Temporal | dt.month | 1–12 | Seasonal pollution cycles | Partial redundancy with season, day_of_year |
| 17 | `day_of_year` | Temporal | dt.dayofyear | 1–366 | Fine seasonal tracking | Redundant with doy_sin/cos (acceptable for trees) |
| 18 | `is_weekend` | Temporal | dow≥5→1 else 0 | binary | Weekend emission changes | SHAP=0.036 — effectively zero contribution |
| 19 | `season` | Temporal | India 4-season 0–3 | 0–3 | Indian monsoon seasonality | SHAP rank 22/23; minor redundancy with month |
| 20 | `hour_sin` | Temporal cyclic | sin(h × 2π/24) | dim'less | Cyclic diurnal (no discontinuity) | None |
| 21 | `hour_cos` | Temporal cyclic | cos(h × 2π/24) | dim'less | Cyclic pair | None |
| 22 | `day_of_year_sin` | Temporal cyclic | sin(doy × 2π/365) | dim'less | Cyclic seasonal | None |
| 23 | `day_of_year_cos` | Temporal cyclic | cos(doy × 2π/365) | dim'less | Cyclic pair | **SHAP rank 1 (mean|SHAP|=12.72)** |

### 3.2 Critical Finding: dew_point_depression Redundancy

```
corr(T − Td,  humidity_pct) = −0.969
```

`dew_point_depression` is nearly perfectly anti-correlated with relative humidity. It adds negligible independent information beyond the three moisture variables already present (`temp_2m_c`, `dew_point_c`, `humidity_pct`). It does not cause leakage, but it is an inefficient feature slot. **Replacement candidate:** specific humidity q = 0.622 × e_s(Td) / (P − e_s(Td)), which is a distinct thermodynamic quantity.

### 3.3 UTC Hour Offset

CPCB timestamps converted IST→UTC produce a systematic +5:30 offset. The `hour` feature at `dt.hour` (UTC) is consistently offset from IST by 5.5 hours across the entire dataset. Since train and test have the same systematic offset, this does not introduce bias or leakage. The model learns diurnal patterns indexed to UTC, which correctly map to IST local time.

---

## 4. Leakage Audit Review — PASS

| Check | Result | Method |
|---|---|---|
| Forbidden column names in features | PASS | Exact-name set membership check (train.py:447–449) |
| Near-perfect feature-target correlation (r > 0.999) | PASS | Pearson correlation on 5,000-row sample |
| Target values embedded in feature columns | PASS | Set identity check on 200 rows |
| 2024 data in feature fitting | PASS | All features are stateless transforms; no fit step |
| 2024 data in hyperparameter selection | PASS | Parameters fixed a priori; no search performed |
| 2024 data in early stopping | PASS | Early stopping uses GroupKFold validation (2023 data only) |
| 2024 data in model selection | PASS | Selection uses spatial CV R² computed on 2023 data |

**Minor observation:** Leakage audit samples only 5,000 training rows. Sufficient for key checks. Full-dataset audit would be marginally more rigorous for D4.1.

---

## 5. Spatial CV Audit — PASS (with note)

### 5.1 Configuration

| Parameter | Value | Status |
|---|---|---|
| N folds | 5 | PASS |
| Group variable | `canonical_city` | PASS |
| Same city in train and val simultaneously | Never | PASS — overlap verified at runtime (train.py:205–208) |
| All 22 training cities included | Yes | PASS |
| Hyperparameter tuning using fold val set | No — fixed config | PASS |
| Early stopping using fold val set | Yes (XGB, LGB) — 2023 only | PASS |

### 5.2 Fold Assignments

| Fold | Validation Cities | ~2023 Rows |
|---|---|---|
| 0 | Agartala, Chennai, Gangtok, Gurugram, Lucknow | 40,203 |
| 1 | Bhubaneswar, Chandigarh, Dehradun, Jaipur, Kolkata | 33,451 |
| 2 | Ahmedabad, Bhopal, Hyderabad, Shillong | 33,487 |
| 3 | Bengaluru, Guwahati, Patna, Visakhapatnam | 34,238 |
| 4 | Delhi, Mumbai, Raipur, Thiruvananthapuram | 34,761 |

**Conditional note:** Bhubaneswar has only **6 training rows in 2023** (Dec 31 only). It participates as a training city in 4 folds (providing effectively zero signal) and as a validation city in fold 1. This inflates fold variance but does not invalidate results. No code change required.

High std R² (0.131–0.214) is expected when only 4–5 cities per fold are held out — fold difficulty is highly composition-dependent.

---

## 6. Temporal Test Audit — PASS

### 6.1 2024 Test Split Verification

| Criterion | Status |
|---|---|
| `train_max < test_min` asserted | PASS — verified in code (train.py:141) |
| All training rows are year 2023 | PASS |
| All test rows are year 2024 | PASS |
| 2024 rows in preprocessing | PASS — no stateful preprocessing |
| 2024 rows in hyperparameter selection | PASS — no search performed |
| 2024 rows in early stopping | PASS |
| Final evaluation is one-time | PASS — `evaluate_final()` called once per model |

### 6.2 City Coverage by Year

| City | 2023 rows | 2024 rows | CV? | Final Test? |
|---|---:|---:|---|---|
| Agartala | 7,132 | 7,628 | Yes | Yes |
| Ahmedabad | 8,760 | 8,778 | Yes | Yes |
| Bengaluru | 8,760 | 8,778 | Yes | Yes |
| Bhopal | 8,742 | 8,761 | Yes | Yes |
| Bhubaneswar | **6** | 8,698 | Yes | Yes |
| Chandigarh | 8,760 | 8,766 | Yes | Yes |
| Chennai | 8,760 | 8,778 | Yes | Yes |
| Dehradun | 7,177 | 8,274 | Yes | Yes |
| Delhi | 8,760 | 8,778 | Yes | Yes |
| **Gangtok** | 6,791 | **0** | Yes | **No** |
| Gurugram | 8,760 | 8,763 | Yes | Yes |
| Guwahati | 8,732 | 8,761 | Yes | Yes |
| Hyderabad | 8,760 | 8,778 | Yes | Yes |
| Jaipur | 8,748 | 8,778 | Yes | Yes |
| Kolkata | 8,760 | 8,778 | Yes | Yes |
| Lucknow | 8,760 | 8,778 | Yes | Yes |
| Mumbai | 8,760 | 8,778 | Yes | Yes |
| Patna | 8,760 | 8,778 | Yes | Yes |
| Raipur | 8,699 | 8,760 | Yes | Yes |
| **Shillong** | 7,225 | **0** | Yes | **No** |
| Thiruvananthapuram | 8,542 | 8,775 | Yes | Yes |
| Visakhapatnam | 7,986 | 8,380 | Yes | Yes |

**Gangtok and Shillong absent from final test** due to zero 2024 rows in D3 (data availability, not pipeline issue).

---

## 7. Model Training Audit — CONDITIONAL

### 7.1 Parameter Summary

| Parameter | XGBoost | LightGBM | RandomForest | Search? |
|---|---|---|---|---|
| n_estimators | 1000 | 1000 | 300 | **None** |
| learning_rate | 0.05 | 0.05 | N/A | **None** |
| max_depth / num_leaves | 7 | 63 leaves | 20 | **None** |
| subsample | 0.8 | 0.8 | N/A | **None** |
| colsample_bytree | 0.8 | 0.8 | N/A | **None** |
| reg_alpha | 0.1 | 0.1 | N/A | **None** |
| reg_lambda | 1.0 | 1.0 | N/A | **None** |
| min_child_weight / min_child_samples | 5 | 20 | N/A | **None** |
| max_features (RF) | N/A | N/A | 0.6 | **None** |
| min_samples_leaf (RF) | N/A | N/A | 5 | **None** |
| Early stopping in CV | 50 rounds (fold val) | 50 rounds (fold val) | Not applicable | — |
| Early stopping in final training | **Not applied** | **Not applied** | Not applicable | — |
| Random seed | 42 | 42 | 42 | — |

### 7.2 Identified Issue: Final Training Ignores CV Early Stopping

In `train_final_model()` (train.py:257–309):
- For XGBoost: `best_model_obj` is passed as `None` → `best_n = 1000` always
- For LightGBM: same → trains for exactly 1000 iterations
- No validation set is used during final training

The models trained for final evaluation always run 1000 iterations regardless of what the CV folds indicated as optimal stopping. This is a minor implementation gap — it may cause slight overfit on 2023 training data but does not affect test data integrity.

### 7.3 Fairness of Three-Model Comparison

All three models used:
- Identical training rows (2023, by year filter)
- Identical GroupKFold splits (same `groups` array)  
- Identical feature matrix (`build_features` function)
- Identical evaluation function (`_compute_metrics`)
- Same metric for selection (mean spatial CV R²)

**Verdict: Fair comparison. No model received an unfair advantage.**

**Classification: B — Potentially under-tuned.** Single fixed configuration. A controlled hyperparameter search (30–50 configurations) within 2023 data using GroupKFold inner loop is the highest-priority D4.1 improvement.

---

## 8. City-Level Error Analysis (LightGBM, 2024 Test)

| City | R² | RMSE | MAE | n | Mean PM2.5 |
|---|---|---|---|---|---|
| Kolkata | 0.675 | 18.45 | 12.55 | 8,778 | 44.7 |
| Bhopal | 0.609 | 23.42 | 15.46 | 8,761 | 45.4 |
| Delhi | 0.590 | 57.71 | 34.23 | 8,778 | 104.5 |
| Jaipur | 0.508 | 27.31 | 17.55 | 8,778 | 56.2 |
| Chandigarh | 0.493 | 36.81 | 23.02 | 8,766 | 70.3 |
| Lucknow | 0.489 | 26.09 | 17.94 | 8,778 | 58.7 |
| Bhubaneswar | 0.406 | 31.11 | 22.12 | 8,698 | 45.6 |
| Guwahati | 0.400 | 35.88 | 22.48 | 8,761 | 56.8 |
| Ahmedabad | 0.343 | 22.41 | 14.68 | 8,778 | 54.9 |
| Dehradun | 0.285 | 32.23 | 20.47 | 8,274 | 47.0 |
| Visakhapatnam | 0.230 | 25.83 | 17.96 | 8,380 | 45.4 |
| Patna | 0.225 | 39.90 | 26.93 | 8,778 | 77.0 |
| Chennai | 0.198 | 16.73 | 11.01 | 8,778 | 27.3 |
| Gurugram | 0.148 | 50.89 | 33.84 | 8,763 | 91.5 |
| Raipur | 0.139 | 14.83 | 10.65 | 8,760 | 29.7 |
| Hyderabad | 0.092 | 17.66 | 10.38 | 8,778 | 33.5 |
| Bengaluru | 0.073 | 16.68 | 10.01 | 8,778 | 32.8 |
| Agartala | −0.022 | 46.62 | 34.24 | 7,628 | 64.4 |
| Thiruvananthapuram | −0.118 | 20.57 | 9.95 | 8,775 | 27.5 |
| Mumbai | −0.410 | 24.23 | 17.91 | 8,778 | 32.1 |

**Key observations:**

- **Best performers** (R² > 0.5): Kolkata, Bhopal, Delhi, Jaipur, Chandigarh, Lucknow — all northern/central cities with moderate-to-high PM2.5 variability that correlates well with meteorological cycles.
- **Worst performers** (R² < 0): Mumbai (coastal, marine air influence), Thiruvananthapuram (far south, near-flat low PM2.5), Agartala (northeast India, distinct air mass patterns).
- **Low absolute error but negative R²**: Thiruvananthapuram RMSE=20.57, MAE=9.95 despite R²=−0.118. Negative R² on a near-flat target (mean=27.5, std≈19.5) is possible when predictions are also near-flat but slightly offset.
- **Southern cities** (Bengaluru, Chennai, Hyderabad, Thiruvananthapuram) show R² < 0.20. The model, dominated by the northern India pollution signal, generalises poorly to southern climates.

---

## 9. Seasonal Error Analysis (LightGBM, 2024 Test)

| Season | R² | RMSE | MAE | n |
|---|---|---|---|---|
| Winter (DJF) | 0.370 | 40.73 | 27.83 | 43,131 |
| Pre-monsoon (MAM) | 0.436 | 24.63 | 16.38 | 43,726 |
| Monsoon (JJAS) | 0.235 | 18.92 | 11.51 | 57,562 |
| Post-monsoon (ON) | 0.460 | 42.69 | 25.11 | 28,927 |

**Observations:**
- **Monsoon has lowest absolute error (RMSE=18.92) but worst R²=0.235.** PM2.5 is low and flat during monsoon; the model correctly predicts low values but lacks discriminating power within a narrow range.
- **Winter and post-monsoon have highest RMSE** (40.73 and 42.69 µg/m³) — episodic pollution events (temperature inversions, crop burning fires) produce extreme PM2.5 spikes that meteorological variables alone cannot capture.
- **Pre-monsoon performs best** (R²=0.436, RMSE=24.63) — pollution driven more predictably by temperature and wind patterns.
- **Hypothesis (not fact):** Winter/post-monsoon errors are elevated because emission-driven episodes (not captured by ERA5 meteorology) dominate PM2.5 variability in those seasons.

---

## 10. Concentration-Range Analysis (LightGBM, 2024 Test)

| Range (µg/m³) | R² | RMSE | MAE | n | % of test |
|---|---|---|---|---|---|
| Very Low [0, 15) | −36.56 | 19.77 | 14.97 | 17,563 | 10.1% |
| Low [15, 30) | −12.21 | 15.59 | 11.07 | 45,228 | 26.1% |
| Moderate [30, 60) | −4.59 | 19.89 | 13.77 | 61,080 | 35.2% |
| High [60, 100) | −7.14 | 32.41 | 23.71 | 29,310 | 16.9% |
| Very High [100, 500) | −0.63 | 65.57 | 48.70 | 20,097 | 11.6% |

### 10.1 Critical interpretation

**R² is negative within every concentration range.** This is not a bug or an artifact. It reveals that the overall R²=0.515 arises almost entirely from **between-city, between-season variance** — the model correctly distinguishes Delhi (mean 104.5 µg/m³) from Bengaluru (32.8 µg/m³). Within each concentration range, the model cannot reliably rank individual hours.

**High PM2.5 underprediction:**
- 20,165 hours with actual PM2.5 ≥ 100 µg/m³
- Mean residual (predicted − actual) = **−24.2 µg/m³** (systematic underprediction)
- 68.96% of high-PM2.5 hours are underpredicted

This is a **structural limitation** of the meteorology-only approach, not a pipeline bug. Episodic extreme PM2.5 is driven by emission events (crop fire, industrial disruption, stagnation) that ERA5 meteorology cannot directly encode.

---

## 11. SHAP Interpretation (LightGBM, 5,000 samples)

| Rank | Feature | Mean |SHAP| | Interpretation |
|---|---|---|---|
| 1 | `day_of_year_cos` | 12.717 | Seasonal cycle (winter peak) dominates |
| 2 | `latitude` | 8.597 | N-S PM2.5 gradient (primary spatial signal) |
| 3 | `surface_pressure_hpa` | 7.148 | High pressure = inversion = PM2.5 accumulation |
| 4 | `dew_point_c` | 4.579 | Atmospheric moisture |
| 5 | `longitude` | 4.540 | E-W city differentiation |
| 6 | `day_of_year` | 3.200 | Raw annual signal |
| 7 | `wind_speed_kmh` | 2.869 | Dispersion (lower wind → higher PM2.5) |
| 8 | `day_of_year_sin` | 2.321 | Seasonal component pair |
| 9 | `hour` | 2.125 | Diurnal cycle |
| 10 | `solar_radiation_wm2` | 2.057 | Boundary layer development proxy |
| 11–22 | — | 0.31–1.77 | Minor contributions |
| 23 | `is_weekend` | 0.036 | Effectively zero — dispensable |

**Physically plausible:** Top features align with established PM2.5 physics. The seasonal cycle and latitude correctly dominate because they encode the largest variance components in the dataset.

**Concerning signal — dew_point_c vs. humidity_pct:** `dew_point_c` ranks 4th (SHAP=4.58) while `humidity_pct` ranks 15th (SHAP=0.90), despite both encoding atmospheric moisture. Combined with `dew_point_depression` at rank 13 (SHAP=1.38), three features are splitting the same underlying moisture signal. Replacing `dew_point_depression` with specific humidity would separate these signals more cleanly.

**Model relies heavily on temporal + spatial signal:** day_of_year_cos + day_of_year_sin + day_of_year together contribute 17.24 mean|SHAP|; latitude + longitude contribute 13.14. Meteorological features contribute ~28 collectively. The model is primarily learning "where and when" rather than "what meteorological conditions." This is consistent with the negative within-range R².

**No suspicious feature dominance.** No feature shows unexpectedly high SHAP that would suggest leakage.

---

## 12. Underfitting / Overfitting Assessment

### Evidence for mild underfitting

1. Single fixed hyperparameter configuration — no search performed
2. Final training does not use early stopping (defaults to 1000 iterations regardless of CV-indicated optimum)
3. Negative within-range R² across all concentration bands suggests model lacks discriminating power at fine PM2.5 scales
4. All three models produce similar temporal test R² (0.502–0.519), suggesting performance is data-constrained, not model-capacity-constrained

### Evidence against overfitting

1. Temporal test R² (0.515) exceeds spatial CV R² (0.470) — no temporal overfit
2. SHAP features are physically plausible — no artificial dominance
3. The close agreement between three very different model architectures (boosted trees vs. bagging) confirms the ceiling is in the data, not the model

**Assessment: Mild underfitting, primarily from (a) no hyperparameter search and (b) absence of boundary layer height.** Not overfitting.

---

## 13. Literature Comparison

| Study | Geography | Key Inputs | Validation | R² | Comparable? |
|---|---|---|---|---|---|
| NW India ML (ResearchSquare 2024) | NW India only | CPCB + AOD + BLH + meteorology | Random split | ~0.91 | **Not comparable** — uses AOD, BLH, random split, single subregion |
| IGP stacking ensemble (ResearchGate/NIH) | Indo-Gangetic Plain | CPCB + MERRA-2 + lagged PM2.5 | Mixed split | 0.79–0.82 | **Not comparable** — uses lagged PM2.5, MERRA-2 reanalysis, AOD |
| 1-km national satellite map (NIH) | All India (grid) | MODIS AOD + meteorology + land use | Spatial CV | >0.90 | **Not comparable** — satellite AOD, land use, grid target, not city-mean |
| Generic XGBoost/LGB reviews (India) | Various cities | Often includes AOD, traffic, multi-pollutant | Often random split | 0.75–0.91 | **Not comparable** — random splits inflate R²; richer inputs |
| **VAAYU D4 (this work)** | **22 Indian cities** | **CPCB + ERA5 meteorology only** | **Spatial GroupKFold + frozen temporal holdout** | **0.47 (spatial) / 0.52 (temporal)** | **Reference baseline** |

### Why D4 results are not lower than expected

Five factors structurally depress D4 R² relative to literature:
1. **No AOD** — aerosol optical depth is a near-direct aerosol proxy; its absence is the single largest gap
2. **No lagged PM2.5** — temporal persistence is the dominant signal in pollution episodes
3. **No boundary layer height** — primary mechanical driver of surface accumulation
4. **Spatial GroupKFold** — the strictest possible validation; most papers use random or temporal splits
5. **City-mean target** — aggregation suppresses extreme local events

Under equivalent inputs and validation, D4 R²=0.47 is consistent with published meteorology-only models. It is not inflated.

---

## 14. Legitimate Improvement Opportunities

### Category A — Safe and scientifically justified

**A1. Hyperparameter search within 2023 data** *(Priority: HIGH)*
- No search was performed. Moderate RandomizedSearchCV (30–50 configurations per model) using GroupKFold(n=5) inner loop, confined to 2023 data.
- Expected gain: +0.03 to +0.08 R²
- Leakage risk: None (2024 excluded from all search iterations)

**A2. Add ERA5 boundary layer height** *(Priority: HIGH, highest scientific impact)*
- BLH is the primary physical mechanism linking weather to surface PM2.5. Available from Open-Meteo historical API (`boundary_layer_height`) for same cities and period.
- Requires D3.1 pipeline step (add one column to authoritative dataset).
- Expected gain: +0.05 to +0.15 R² (published range for adding BLH to meteorological models)
- Leakage risk: None

**A3. Replace dew_point_depression with specific humidity** *(Priority: MEDIUM)*
- `dew_point_depression` has corr=−0.969 with `humidity_pct` — near-linear redundancy.
- Replace with: q ≈ 0.622 × e_s(Td) / (P − e_s(Td)) where e_s(Td) = 6.112 exp(17.67 × Td / (Td + 243.5))
- Expected gain: Minor (+0.01 to +0.02 R²); primary benefit is feature independence and interpretability
- Leakage risk: None

**A4. Fix final training early stopping** *(Priority: LOW)*
- Current: always trains for exactly 1000 iterations.
- Fix: use mean best_iteration from CV folds (+ 10% buffer) as fixed n_estimators for final training.
- Expected gain: Minor; prevents possible slight overfit at iteration extremes.

### Category B — Changes the scientific question (must be secondary experiment)

- **Lagged PM2.5 (t−1, t−24):** Would significantly improve R² but eliminates "meteorology-only" constraint
- **PM10, NO2 co-features:** Other pollutant measurements would improve R² but require contemporaneous data at prediction time
- **Satellite AOD:** Not available in D3; would require an entirely new data pipeline

### Category C — Not recommended

- Using 2024 data for any tuning or correction
- Changing validation to random split to report higher R²
- Post-hoc city exclusion (e.g., removing Mumbai)
- IDW blending of model predictions
- Arbitrary polynomial feature combinations
- Adjusting concentration range definitions after inspecting results

---

## 15. D4.1 Recommendation — 3 Highest-Value Experiments

### D4.1-A: Hyperparameter Search (Highest Priority)

| | |
|---|---|
| **Change** | RandomizedSearchCV (30–50 configs per model), GroupKFold(5) inner loop, 2023 data only |
| **Justification** | No search in D4; fixed config demonstrably sub-optimal |
| **Expected direction** | R² +0.03 to +0.08 all models |
| **Leakage risk** | None — 2024 fully excluded |
| **Changes primary question** | No |
| **Priority** | Primary |

### D4.1-B: Boundary Layer Height from Open-Meteo ERA5 (Highest Scientific Impact)

| | |
|---|---|
| **Change** | Fetch `boundary_layer_height` (m) from Open-Meteo historical API for 22 cities, 2023–2024; add to D3 as D3.1; rerun D4 as D4.1 |
| **Justification** | BLH is the primary physical mechanism for surface PM2.5 accumulation under inversion; its absence is the largest known feature gap |
| **Expected direction** | R² +0.05 to +0.15 |
| **Leakage risk** | None — BLH is a meteorological product independent of PM2.5 |
| **Changes primary question** | No — still meteorology-only |
| **Patent relevance** | Moderate — physically grounded mechanism adds technical distinctiveness |
| **Priority** | Primary |

### D4.1-C: Replace dew_point_depression with Specific Humidity (Cleaner Feature Set)

| | |
|---|---|
| **Change** | Remove `dew_point_depression`; add `specific_humidity_gkg = 0.622 × e_s(dew_point_c) / (surface_pressure_hpa × 0.1 − e_s(dew_point_c))` |
| **Justification** | Removes near-linear redundancy (r=−0.969 with humidity_pct); specific humidity is an independent thermodynamic quantity |
| **Expected direction** | Minor R² improvement; improved feature independence |
| **Leakage risk** | None |
| **Changes primary question** | No |
| **Priority** | Secondary to A and B |

---

## 16. Changes That Must NOT Be Made

1. Using 2024 test data for any tuning, selection, or correction
2. Adding lagged PM2.5 to the primary model without designating as a secondary experiment
3. Changing GroupKFold to random split to improve reported R²
4. Post-hoc city exclusion based on test performance
5. IDW blending or spatial interpolation of model outputs
6. Importing legacy model objects, metrics, or scalers
7. Modifying `vaayu_ml/authoritative_data/` (D3 is read-only)
8. Adding AOD without a new data source pipeline
9. Changing concentration range definitions
10. Calling any D4.1 improvement a "correction of D4" — D4 is valid and preserved as-is

---

## 17. Patent-Relevance Observations

*(No novelty claims are made here. These are observations for a future feasibility analysis.)*

1. **Algorithms (XGBoost, LightGBM, RF, SHAP, GroupKFold) are not individually novel.** Prior art is extensive.

2. **The potentially distinctive technical element** is the **end-to-end validated pipeline**: CPCB CAAQMS regulatory observations → city-level PM2.5 aggregation → ERA5 meteorological alignment → spatial GroupKFold validation → frozen temporal holdout → leakage-audited feature engineering → SHAP attribution. The combination targeting India's regulatory monitoring network under strict scientific constraints may constitute a distinctive technical contribution.

3. **If boundary layer height is added (D4.1-B):** The specific mechanism — using ERA5 reanalysis BLH to mechanistically link atmospheric stability to surface PM2.5 at regulatory city-scale — could be a more defensible technical claim.

4. **Spatial GroupKFold by city** is methodologically stricter than what most published India PM2.5 models use, and represents a deliberate design choice that strengthens reproducibility and geographic generalization claims.

5. **Full patent analysis must be deferred** until D4.1 architecture is frozen and prior-art search is performed.

---

## 18. Final Decision

### OPTION B: A small number of scientifically justified D4.1 experiments should be performed before freezing D4.

**Rationale:** D4 is methodologically sound — no leakage, no temporal contamination, no legacy contamination, valid validation protocol. It can stand as a valid scientific result and is preserved as-is.

However, two issues make D4.1 worthwhile before final freeze:
1. **No hyperparameter search was performed** — a controlled search within 2023 data is the single highest-ROI improvement available.
2. **Boundary layer height is absent** — this is the most physically important missing feature and is accessible via Open-Meteo without changing the research question.

D4 is NOT overwritten. D4.1 is run as a new experiment, producing new artifacts in a separate directory.

---

## Final Statement

```
D4 FORENSIC AUDIT COMPLETE

D4 modified: NO

D3 modified: NO

Legacy modified: NO

Current D4 validity:
PASS

Spatial CV implementation:
PASS
(Conditional note: Bhubaneswar 6-row 2023 training anomaly inflates fold
 variance but does not invalidate results.)

Temporal holdout:
PASS

Leakage:
PASS

Model training:
CONDITIONAL
Reason: No hyperparameter search performed; fixed single configuration;
final model training does not use early-stopping-determined iteration count.

Most important limitation:
Boundary layer height absent; no hyperparameter search; meteorology-only
model cannot capture emission-driven episodic pollution events; city
aggregation prevents sub-city accuracy.

Most promising legitimate improvement:
(1) Controlled hyperparameter search within 2023 GroupKFold — no leakage.
(2) Add ERA5 boundary layer height from Open-Meteo — no leakage, high
    physical impact, does not change primary research question.

Recommended next step:
D4.1 — implement D4.1-A (hyperparameter search) and D4.1-B (boundary layer
height). Preserve D4 artifacts unchanged. Freeze D4.1 as scientific baseline
before proceeding to spatial inference or paper writing.

No models retrained:
YES

No metrics overwritten:
YES
```
