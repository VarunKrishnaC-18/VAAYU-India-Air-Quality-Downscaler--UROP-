# VAAYU D5 — D4.2 Freeze Verification Report

## 1. Executive Summary
This document verifies the absolute freeze of all prior modeling and data stages (D3, D4, D4.1, D4.2) prior to commencing spatial inference and mapping in VAAYU D5.

Under no circumstances will D5 modify, retrain, re-tune, or recalibrate the D4.2 final model.

---

## 2. Checksum and Integrity Audit

| Artifact | Location | Expected Status / Hash | Verified Status |
| :--- | :--- | :--- | :---: |
| **D3 Authoritative Dataset** | `vaayu_ml/authoritative_data/vaayu_authoritative_joined_dataset.csv` | `98fb8d606b7695c52e713c54493523182596bee81f1271ace1fc6389654281d1` | **MATCH (VERIFIED)** |
| **D4 Final Model** | `vaayu_ml/d4/models/final_model.pkl` | `af071b8bc090be90847ed4d116cc8512811a15a66c0709811f533c137f50009b` | **MATCH (VERIFIED)** |
| **D4.1 Final Model** | `vaayu_ml/d4_1/models/final_model_d4_1.pkl` | Preserved in `vaayu_ml/d4_1/` | **EXISTS (UNTOUCHED)** |
| **D4.2 Final Model** | `vaayu_ml/d4_2/models/final_model.pkl` | `9fcfe538253eda41626a5153c5fdb84eaaef3e93520d045ea3ce59b08536d2cb` | **MATCH (VERIFIED)** |

---

## 3. D4.2 Model Specification
- **Model Architecture:** `lightgbm.sklearn.LGBMRegressor`
- **Predictor Count:** 23 features
- **Feature Ordering:**
  1. `temp_2m_c`
  2. `humidity_pct`
  3. `dew_point_c`
  4. `wind_speed_kmh`
  5. `surface_pressure_hpa`
  6. `precipitation_mm`
  7. `cloud_cover_pct`
  8. `solar_radiation_wm2`
  9. `wind_dir_sin`
  10. `wind_dir_cos`
  11. `dew_point_depression`
  12. `latitude`
  13. `longitude`
  14. `hour`
  15. `day_of_week`
  16. `month`
  17. `day_of_year`
  18. `is_weekend`
  19. `season`
  20. `hour_sin`
  21. `hour_cos`
  22. `day_of_year_sin`
  23. `day_of_year_cos`
- **Validated Performance:**
  - Spatial GroupKFold CV (2023): $R^2 = 0.4819 \pm 0.1030$, $\text{RMSE} = 31.20\ \mu\text{g/m}^3$
  - Untouched Temporal Holdout (2024): $R^2 = 0.5315$, $\text{RMSE} = 30.92\ \mu\text{g/m}^3$, $\text{MAE} = 18.70\ \mu\text{g/m}^3$ ($N = 173,346$)
- **Leakage Status:** 12/12 automated checks passed.
- **Pipeline Test Suite:** 51/51 tests passing.

---

## 4. Verification Conclusion
All prior stages are verified, frozen, and cryptographically authenticated.
Spatial inference in D5 will proceed exclusively via `.predict()` on the loaded model `final_model.pkl`.
Zero retraining, zero parameter adjustments, and zero IDW blending will be executed.
