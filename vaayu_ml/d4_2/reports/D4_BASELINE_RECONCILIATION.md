# VAAYU D4 Baseline Reconciliation Report

## 1. Executive Summary
This audit reconciles the reported discrepancy between the original VAAYU D4 Spatial Cross-Validation performance and the baseline reproduction in the D4.1 experiment.

- **Historical D4 Forensic Audit Reported Result:**
  $$\text{Spatial GroupKFold } R^2 = 0.4697 \pm 0.1308 \quad (\text{LightGBM})$$
- **D4.1 Baseline Reproduction Listed Result:**
  $$\text{Spatial GroupKFold } R^2 = 0.3614 \pm 0.3117 \quad (\text{LightGBM})$$
- **Frozen 2024 Temporal Test Holdout (Consistent Across Both):**
  $$R^2 = 0.5154, \quad \text{RMSE} = 31.45\ \mu\text{g/m}^3, \quad \text{MAE} = 19.07\ \mu\text{g/m}^3 \quad (N = 173,346)$$

---

## 2. Root Cause of Discrepancy
The discrepancy stems from an asymmetry in how early stopping was applied between cross-validation and final model training in D4, and how D4.1 attempted to reproduce it:

1. **Original D4 Implementation (`backend/training/d4/train.py`, Line 171):**
   In the original D4 `spatial_cv` function, LightGBM was fitted with an active early stopping callback:
   ```python
   callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)]
   model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=callbacks)
   ```
   On each of the 5 spatial folds, early stopping terminated tree building when validation loss stopped improving (typically between 150 and 320 trees). This prevented over-parameterization and yielded:
   $$\text{Mean } R^2 = 0.4697 \pm 0.1308, \quad \text{RMSE} = 31.44\ \mu\text{g/m}^3, \quad \text{MAE} = 22.06\ \mu\text{g/m}^3$$
   However, for the *final model* evaluated on the 2024 holdout, D4 `train_final_model` did not have an early stopping set and blindly trained all 1,000 estimators on all 2023 data.

2. **D4.1 Baseline Reproduction (`backend/training/d4_1/run_d4_1.py`, Line 167):**
   In D4.1, the orchestrator evaluated the "D4 Baseline" with `use_early_stopping=False`:
   ```python
   summary_base, folds_base, oof_base, iters_base = run_spatial_cv(
       "LightGBM", None, X_train_base, y_train, groups_train, N_FOLDS, use_early_stopping=False
   )
   ```
   By forcing all 1,000 trees without stopping on the 4-fold training subsets (approx. 140,000 rows each), LightGBM severely overfit to the training cities. On Fold 2 and Fold 4, generalization collapsed, dropping the mean spatial CV score to $0.3614 \pm 0.3117$ (and $0.3125 \pm 0.4209$ depending on seed offset).

---

## 3. Scientific Verification and Reproducibility
Controlled empirical testing re-running both configurations on the identical frozen 2023 dataset (`vaayu_authoritative_joined_dataset.csv`) confirms:

| Configuration | Early Stopping on Folds | Trees Built | Mean Spatial CV $R^2$ | CV $R^2$ Std Dev | Replicability |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **D4 Original Code** | YES (50 rounds) | 150–320 | **0.4697** | **± 0.1308** | Verified identical to `vaayu_ml/d4/metrics/spatial_cv_metrics.json` |
| **D4.1 Reproduction** | NO (Full 1000) | 1,000 | **0.3125 – 0.3614** | **± 0.3117 – 0.4209** | Replicates over-fitted collapse |

**Conclusion:** The scientifically reproducible and authentic D4 baseline spatial CV metric is **$R^2 = 0.4697 \pm 0.1308$**.

---

## 4. Impact on D4.1 Reported Improvement
The claim that D4.1 improved spatial CV $R^2$ from $0.3614$ to $0.4872$ is **NOT** an apples-to-apples comparison, because the $0.3614$ figure reflects unstopped tree overfitting rather than the actual D4 validated model.

The true, apples-to-apples comparison between D4 and D4.1-A is:

| Metric | D4 Baseline (Verified) | D4.1-A (Tuned + Calibrated) | True Delta ($\Delta$) | Status |
| :--- | :---: | :---: | :---: | :--- |
| **Spatial CV $R^2$** | $0.4697 \pm 0.1308$ | $0.4872 \pm 0.1023$ | **+0.0175** | **LEGITIMATE GAIN** (+21.8% variance reduction) |
| **Spatial CV RMSE** | $31.44\ \mu\text{g/m}^3$ | $31.05\ \mu\text{g/m}^3$ | **-0.39 $\mu\text{g/m}^3$** | **LEGITIMATE GAIN** |
| **Spatial CV MAE** | $22.06\ \mu\text{g/m}^3$ | $21.47\ \mu\text{g/m}^3$ | **-0.59 $\mu\text{g/m}^3$** | **LEGITIMATE GAIN** |
| **2024 Test $R^2$** | $0.5154$ | $0.5372$ | **+0.0218** | **LEGITIMATE GAIN** (+4.2% relative) |
| **2024 Test RMSE** | $31.45\ \mu\text{g/m}^3$ | $30.73\ \mu\text{g/m}^3$ | **-0.72 $\mu\text{g/m}^3$** | **LEGITIMATE GAIN** |
| **2024 Test MAE** | $19.07\ \mu\text{g/m}^3$ | $18.65\ \mu\text{g/m}^3$ | **-0.42 $\mu\text{g/m}^3$** | **LEGITIMATE GAIN** |

### Recalibration Recommendation:
Any claim of a $+0.1258$ spatial CV gain must be withdrawn and replaced with the genuine $+0.0175$ gain ($0.4697 \to 0.4872$). The genuine contribution of D4.1 is that it achieved:
1. Higher mean spatial generalization ($0.4872$ vs $0.4697$).
2. Substantially lower spatial variance across unobserved cities ($\sigma = 0.1023$ vs $0.1308$).
3. Lower test error on 2024 holdout ($30.73$ vs $31.45\ \mu\text{g/m}^3$).
4. Principled tree calibration (280 trees vs 1,000 blind trees).
