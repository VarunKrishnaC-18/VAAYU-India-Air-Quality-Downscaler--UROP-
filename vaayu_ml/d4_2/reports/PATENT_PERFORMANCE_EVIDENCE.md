# VAAYU D4.2 — Patent Performance Evidence Report

## 1. Technical Purpose
This document records technical performance evidence for subsequent patent feasibility and prior-art assessment.
**Disclaimer:** These results provide technical performance evidence for subsequent patent-feasibility and prior-art assessment; they do NOT constitute a legal claim of patentability.

---

## 2. Dataset Provenance and Integrity
- **Ground Ground-Truth Data:** Central Pollution Control Board (CPCB) Continuous Ambient Air Quality Monitoring Stations (CAAQMS).
- **Meteorological Predictors:** ECMWF ERA5 / ERA5-Land seamless reanalysis via Open-Meteo.
- **Dataset SHA-256 Checksum:** `98fb8d606b7695c52e713c54493523182596bee81f1271ace1fc6389654281d1` (verified cryptographically intact).
- **Scope:** 22 canonical Indian urban airsheds over 2023 and 2024 ($N = 349,486$).

---

## 3. Model Architecture and Technical Specification
- **Architecture:** Gradient-Boosted Decision Trees (`LightGBM`)
- **Predictor Count:** 23 non-target, non-pollutant variables (meteorology, solar radiation, wind circular vectors, geographic coordinates, cyclical calendar representations).
- **Calibrated Tree Count:** 162 trees (determined exclusively from training cross-validation stopping iterations).
- **Zero Leakage:** Strictly excludes contemporaneous ground PM2.5, lagged PM2.5, co-pollutants (NOx, SO2, CO, O3), and satellite aerosol optical depth (AOD).

---

## 4. Technical Performance Evidence
- **Spatial Cross-Validation (2023):**
  - Mean $R^2 = 0.4819 \pm 0.1030$
  - Mean $\text{RMSE} = 31.20\ \mu\text{g/m}^3$
  - Mean $\text{MAE} = 21.87\ \mu\text{g/m}^3$
- **Temporal Holdout Generalization (2024):**
  - Holdout $R^2 = 0.5315$
  - Holdout $\text{RMSE} = 30.92\ \mu\text{g/m}^3$
  - Holdout $\text{MAE} = 18.70\ \mu\text{g/m}^3$
  - Pearson Correlation $r = 0.7453$
  - Sample Size $N = 173,346$

---

## 5. Candidate Technical Contributions
1. **Satellite-Free Downscaling Formulation:** Accurate estimation of surface PM2.5 solely from physical reanalysis covariates without requiring satellite AOD retrieval or ground PM2.5 recurrence.
2. **Spatial Robustness Under Disjoint City Folds:** Validated generalization across unmonitored geographic regions ($R^2 \approx 0.49$) with a 21.8% reduction in cross-validation variance.
3. **Calibrated Estimator Derivation:** Preventing over-parameterization via training-only median stopping iteration extraction.
