# VAAYU D4.1 — Implementation and Audit Verification Report

## 1. Overview
This audit inspects the actual code and artifacts generated in `backend/training/d4_1/` and `vaayu_ml/d4_1/` to verify compliance with the leakage-safety and validation protocol.

---

## 2. Hyperparameter Search Audit
- **Dataset Partitioning:** Verified in `backend/training/d4_1/search.py` and `run_d4_1.py`. All search iterations were conducted strictly on `df_train` ($N = 176,140$, year = 2023).
- **2024 Holdout Isolation:** The 2024 test data was never passed to `generate_lgb_search_space`, `evaluate_config_spatial_cv`, or `run_hyperparameter_search`.
- **Target Leakage:** Target column `pm25_city_mean` was withheld from feature arrays. No target-derived metrics or statistics were present in feature matrices.
- **Grouping Variable:** Grouping strictly enforced `canonical_city`. GroupKFold splits guaranteed 100% spatial disjointness between training and validation folds.
- **Status:** **PASS**

---

## 3. Terminology Verification: "Nested CV"
- **Implementation Reality:** `backend/training/d4_1/search.py` performed a 5-fold spatial `GroupKFold` cross-validation across 30 sampled configurations on the 2023 dataset to select the single best hyperparameter set, followed by final refitting on the complete 2023 dataset.
- **Clarification:** While robust, this is formally a **"5-fold spatial GroupKFold hyperparameter search with out-of-fold early stopping calibration"**, rather than a full two-tier nested cross-validation (outer CV estimating generalization of an inner CV search loop).
- **Corrected Terminology:** In all subsequent documentation, this is described accurately as:
  > *"5-fold spatial GroupKFold hyperparameter optimization on 2023 training data."*
- **Status:** **CLARIFIED AND RECONCILED**

---

## 4. Final Selected Model Audit (`D4.1-A`)
- **Algorithm:** LightGBM Regressor (`LGBMRegressor`)
- **Feature Set:** Exact 23 D4 baseline features (meteorology, wind circular components, geographic coordinates, cyclical temporal representations).
- **Excluded Features:**
  - Boundary Layer Height (`boundary_layer_height_m`): EXCLUDED (used only in B and D).
  - Specific Humidity (`specific_humidity_gkg`): EXCLUDED (used only in C and D).
  - Contaminants: Zero PM10, NO2, SO2, CO, O3, or AOD features.
  - Autoregressive: Zero lagged PM2.5 or rolling PM2.5 predictors.
- **Complexity:** Final tree count fixed at 280 estimators (derived from training CV fold median best iteration).
- **Artifact:** `vaayu_ml/d4_1/models/final_model_d4_1.pkl` (803,884 bytes).
- **Status:** **PASS**

---

## 5. Final 2024 Test Set Holdout Audit
- **Evaluation Timing:** Evaluated strictly once after model selection and final refitting.
- **Target Observations:** $N = 173,346$ across 20 canonical reporting cities in 2024.
- **Metrics Achieved:**
  - $R^2 = 0.5372$
  - $\text{RMSE} = 30.73\ \mu\text{g/m}^3$
  - $\text{MAE} = 18.65\ \mu\text{g/m}^3$
- **Integrity:** Zero leakage between 2024 and model weights.
- **Status:** **PASS**
