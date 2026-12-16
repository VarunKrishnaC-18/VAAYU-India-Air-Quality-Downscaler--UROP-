# VAAYU — Active ML Connection Audit Report

## 1. Explicit Model Connection Status

| Stage / Artifact | Status | File Path | Cryptographic Hash (SHA-256) |
|:---|:---|:---|:---|
| **ACTIVE MODEL** | **CONNECTED (PRODUCTION)** | `vaayu_ml/d4_2/models/final_model.pkl` | `9fcfe538253eda41626a5153c5fdb84eaaef3e93520d045ea3ce59b08536d2cb` |
| **ACTIVE SPATIAL OUTPUT** | **CONNECTED (PRODUCTION)** | `vaayu_ml/d5/spatial_outputs/pm25_spatial_predictions.geojson` | `9a7596adba530263fcae125aee30f08967926b488661605f6b2f4f2c9b908ca1` |
| **ACTIVE CITY PREDICTIONS** | **CONNECTED (PRODUCTION)** | `vaayu_ml/d5/city_predictions/city_predictions.json` | Verified against CPCB 2024 holdout |
| **D4 BASELINE** | **HISTORICAL ARCHIVE (NOT ACTIVE)** | `vaayu_ml/d4/` | Read-only benchmark ($R^2=0.4697$ CV) |
| **D4.1 EXPERIMENT** | **HISTORICAL ARCHIVE (NOT ACTIVE)** | `vaayu_ml/d4_1/` | Read-only benchmark ($R^2=0.4872$ CV) |
| **LEGACY MODELS** | **ISOLATED ARCHIVE (DISCONNECTED)** | `legacy/` & root `.pkl` | Completely bypassed by FastAPI & Frontend |

---

## 2. Active Model Specifications

- **Algorithm:** LightGBM (`LGBMRegressor`)
- **Number of Estimators:** 162
- **Feature Count:** 23 features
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
- **Scaler Requirement:** None (raw feature representations fed directly into gradient boosted trees).

---

## 3. Disconnection of Legacy Artifacts

1. `model_best.pkl` (Legacy XGBoost): Not referenced by `backend/main.py` or frontend.
2. `model_best_advanced.pkl` (Legacy tuned model): Bypassed; previous loading logic replaced with D4.2 final model.
3. `scaler_advanced.pkl`: Removed from inference pipeline; LightGBM trees operate on native feature units.
4. `synthetic wave / IDW blending`: Completely purged from `backend/main.py`.

---

## 4. Verification Check
- Model loads with `predict()`: **PASS**
- Feature count matches: **PASS (23/23)**
- Model hash matches freeze manifest: **PASS**
