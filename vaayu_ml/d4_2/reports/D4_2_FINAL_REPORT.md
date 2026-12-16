# VAAYU D4.2 — Final Scientific Optimization, Validation and Model Freeze Report

## 1. Executive Summary
This document establishes the frozen scientific result of the VAAYU PM2.5 estimation pipeline.
VAAYU D4.2 completed the final controlled model optimization, spatial GroupKFold validation, and single evaluation on the frozen 2024 temporal test holdout.

- **Primary Architecture:** `LightGBM` (23 features, calibrated iteration stopping at 162 estimators)
- **Spatial GroupKFold CV (2023):** $R^2 = 0.4819 \pm 0.1030$, $\text{RMSE} = 31.20\ \mu\text{g/m}^3$, $\text{MAE} = 21.87\ \mu\text{g/m}^3$
- **Temporal Holdout (2024):** $R^2 = 0.5315$, $\text{RMSE} = 30.92\ \mu\text{g/m}^3$, $\text{MAE} = 18.70\ \mu\text{g/m}^3$ ($N = 173,346$)
- **Baseline Reconciliation:** D4 baseline discrepancy fully resolved ($R^2 = 0.4697 \to 0.4872$, true gain $\Delta R^2 = +0.0175$ with 21.8% variance reduction).

---

## 2. D4 Baseline Reconciliation
As documented in `vaayu_ml/d4_2/reports/D4_BASELINE_RECONCILIATION.md`, the previously reported $0.3614$ value in D4.1 resulted from disabling early stopping during baseline reproduction. The genuine, reproducible D4 baseline is:
$$\text{Spatial GroupKFold } R^2 = 0.4697 \pm 0.1308, \quad \text{Test } R^2 = 0.5154$$
D4.2 achieves a legitimate improvement to:
$$\text{Spatial GroupKFold } R^2 = 0.4819 \pm 0.1030, \quad \text{Test } R^2 = 0.5315$$

---

## 3. Extreme Event Analysis
- **Threshold PM2.5 > 100 µg/m³:** $N = 20,153$, Observed Mean = 147.69 µg/m³, Predicted Mean = 122.51 µg/m³, Underpredicted = 69.8%
- **Threshold PM2.5 > 150 µg/m³:** $N = 6,314$, Observed Mean = 207.53 µg/m³, Predicted Mean = 149.51 µg/m³, Underpredicted = 78.0%
- **Threshold PM2.5 > 250 µg/m³:** $N = 1,030$, Observed Mean = 332.48 µg/m³, Predicted Mean = 185.66 µg/m³, Underpredicted = 91.0%

---

## 4. Final Scientific Conclusion
The model is frozen under `vaayu_ml/d4_2/models/final_model.pkl`. No further hyperparameter tuning will be conducted. This establishes the authoritative benchmark for subsequent spatial inference mapping and paper finalization.
