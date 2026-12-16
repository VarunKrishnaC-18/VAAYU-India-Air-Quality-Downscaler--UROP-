# VAAYU D5 — Patent Spatial Inference Evidence

## 1. Patent Application Context

**Project Title:** VAAYU – AI-Powered High-Resolution PM₂.₅ Estimation and Air Quality Mapping Using Ensemble Machine Learning

This document provides structured, legally precise evidence supporting patent feasibility claims for the VAAYU spatial inference system.

---

## 2. Claimed Innovation Summary

The VAAYU system claims the following novel innovations:

1. **A machine-learning-based PM₂.₅ estimation pipeline** trained on verified CPCB government ground-monitoring data from 22 Indian cities, using only routinely available meteorological predictors from ECMWF ERA5 reanalysis — requiring no satellite, lidar, or non-standard remote-sensing inputs.

2. **A leakage-free, fully independent temporal validation framework** using strict 2023/2024 train-test split with no holdout contamination. The final validation R² of **0.5315** on an untouched 173,346-sample 2024 holdout set is the primary evidence of generalization.

3. **A spatially continuous inference capability** that uses the frozen ML model together with routinely accessible ECMWF ERA5 meteorology to generate gridded PM₂.₅ predictions at any location within the model's supported domain, without requiring on-site monitoring equipment.

4. **A scientifically transparent extrapolation classification system** that explicitly distinguishes SUPPORTED, CAUTION, and EXTRAPOLATION prediction cells, providing a defensible framework for responsible deployment.

---

## 3. Supporting Evidence Table

| Claim | Evidence | Artifact |
|:---|:---|:---|
| Trained on verified government PM₂.₅ data | CPCB CAAQMS regulatory network, 22 cities | `vaayu_ml/authoritative_data/` |
| No target leakage in model | Leakage audit 12/12 PASS | `vaayu_ml/d4_2/reports/leakage_audit_report.json` |
| Temporal generalization to unseen 2024 data | R² = 0.5315, RMSE = 30.92 µg/m³, N = 173,346 | `vaayu_ml/d4_2/metrics/final_test_metrics.json` |
| Spatial generalization across unseen cities | Spatial GroupKFold CV R² = 0.4819 ± 0.1030 | `vaayu_ml/d4_2/metrics/spatial_cv_metrics.json` |
| Continuous India-wide PM₂.₅ map generated | 1,095 grid cells at 0.50° resolution | `vaayu_ml/d5/spatial_outputs/pm25_spatial_predictions.geojson` |
| ERA5 real reanalysis meteorology, no synthetic data | Open-Meteo API, ERA5, fully cached | `vaayu_ml/d5/spatial_outputs/era5_grid_meteo_20241115_0630.csv` |
| Extrapolation domains explicitly characterized | SUPPORTED/CAUTION/EXTRAPOLATION classification | `vaayu_ml/d5/spatial_outputs/prediction_support.geojson` |
| Frozen model used without retraining | SHA-256 hash verified pre/post D5 | `backend/training/d5/config.py` |

---

## 4. Validated Model Performance (Defensible for Patent)

| Metric | Value | Interpretation |
|:---|:---|:---|
| Temporal Holdout R² | **0.5315** | 53% of PM₂.₅ variance explained in unseen 2024 data |
| Temporal Holdout RMSE | **30.92 µg/m³** | Mean absolute error relative to typical hourly concentration ~70 µg/m³ |
| Temporal Holdout MAE | **18.70 µg/m³** | Median prediction error for 2024 |
| Spatial CV R² | **0.4819 ± 0.1030** | Consistent generalization across geographically disjoint city groups |
| Mean Bias (2024) | +2.39 µg/m³ | Near-zero systematic bias |

---

## 5. System Boundaries and Limitations (for Honest Patent Claim Scoping)

| Limitation | Statement |
|:---|:---|
| Physical Input Resolution | Primary meteorological predictors from ERA5 at 0.25° (~28 km). Sub-mesoscale urban variation cannot be captured. |
| Prediction Grid | Evaluated at 0.50° (~55 km). Finer grid uses interpolated meteorology, not independently resolved data. |
| Feature Set | 23 features — no satellite AOD, no chemical transport model outputs, no lidar. |
| No Real-Time Capability | Historical ERA5 reanalysis used. Real-time inference would require Near-Real-Time ERA5 or similar. |
| Urban Local Effects | The model uses city-scale CPCB averages. Hyperlocal street-level sources are not resolved. |

---

## 6. Cryptographic Provenance

All key artifacts are cryptographically signed to establish unambiguous scientific provenance for patent-feasibility documentation:

```
D3 Authoritative Dataset SHA-256:
  98fb8d606b7695c52e713c54493523182596bee81f1271ace1fc6389654281d1

D4.2 Final Frozen Model SHA-256:
  9fcfe538253eda41626a5153c5fdb84eaaef3e93520d045ea3ce59b08536d2cb
```

---

*This document is part of the VAAYU scientific reproducibility record. All claims are backed by verifiable, checksummed, and reproducible experiment artifacts.*
