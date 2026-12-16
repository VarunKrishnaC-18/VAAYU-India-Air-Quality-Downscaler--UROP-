# VAAYU LEGACY ARCHIVE

This directory contains artifacts from previous VAAYU experimental pipelines.

These artifacts are **preserved for historical reference only**.

They are **NOT** part of the current scientific VAAYU pipeline.

**D4 and all subsequent scientific experiments MUST NOT load, import,
scan, compare against, or depend on files in this directory unless
a future experiment explicitly requests historical comparison.**

Current authoritative scientific data begins with **D3**.

---

## What Was Moved and From Where

### `legacy/models/`
| File | Original Location | Notes |
|---|---|---|
| `model_best.pkl` | `vaayu_ml/` | Old best model (unknown dataset/pipeline) |
| `model_best_advanced.pkl` | `vaayu_ml/` | Old advanced stacked model |
| `model_lgb.pkl` | `vaayu_ml/` | Old LightGBM (Kaggle/OpenAQ era) |
| `model_rf.pkl` | `vaayu_ml/` | Old Random Forest (333 MB) |
| `model_stacking.pkl` | `vaayu_ml/` | Old ensemble stacking model |
| `model_xgboost.pkl` | `vaayu_ml/` | Old XGBoost |
| `xgboost_advanced.pkl` | `vaayu_ml/` | Old XGBoost advanced |
| `lightgbm_advanced.pkl` | `vaayu_ml/` | Old LightGBM advanced |
| `randomforest_advanced.pkl` | `vaayu_ml/` | Old Random Forest advanced |

### `legacy/scalers/`
| File | Original Location | Notes |
|---|---|---|
| `scaler.pkl` | `vaayu_ml/` | Old StandardScaler (trained on Kaggle/OpenAQ data) |
| `scaler_advanced.pkl` | `vaayu_ml/` | Old advanced scaler |

### `legacy/metrics/`
| File | Original Location | Notes |
|---|---|---|
| `advanced_model_metrics.json` | `vaayu_ml/` | Old advanced pipeline metrics |
| `model_metrics.json` | `vaayu_ml/` | Old general model metrics |
| `spatial_cv_metrics.json` | `vaayu_ml/` | Old spatial CV results |
| `city_predictions.json` | `vaayu_ml/` | Old city-level predictions |
| `model_comparison_test.png` | `paper_visualizations/` | Old model comparison figure |
| `fig_scatter.png` | `paper_visualizations/` | Old scatter plot |
| `residual_analysis.png` | `paper_visualizations/` | Old residual analysis |

### `legacy/feature_engineering/`
| File | Original Location | Notes |
|---|---|---|
| `features.json` | `vaayu_ml/` | Old feature list (Kaggle/OpenAQ era) |
| `feature_importance.json` | `vaayu_ml/` | Old feature importance values |

### `legacy/spatial_outputs/`
| File | Original Location | Notes |
|---|---|---|
| `spatial_map.geojson` | `vaayu_ml/` | Old IDW/blended spatial map (19.7 MB) |
| `correlation_heatmap.png` | `paper_visualizations/` | Old correlation figure |
| `spatial_prediction_map.png` | `paper_visualizations/` | Old spatial prediction map |

### `legacy/shap_outputs/`
| File | Original Location | Notes |
|---|---|---|
| `shap_summary_best.png` | `paper_visualizations/` | Old SHAP summary (from legacy model) |
| `feature_importance_best.png` | `paper_visualizations/` | Old feature importance figure |

### `legacy/datasets/`
| File | Original Location | Notes |
|---|---|---|
| `training_data.csv` | `vaayu_ml/` | Old merged training CSV (Kaggle+OpenAQ era) |
| `raw_data.csv` | `backend/training/raw_data/` | Old raw data CSV (Kaggle-based) |

### `legacy/old_scripts/`
| File | Original Location | Notes |
|---|---|---|
| `train_models.py` | `backend/training/` | Old training script |
| `feature_engineering.py` | `backend/training/` | Old feature engineering |
| `advanced_validation.py` | `backend/training/` | Old validation pipeline |
| `compute_shap.py` | `backend/training/` | Old SHAP computation |
| `generate_artifacts.py` | `backend/training/` | Old artifact generator |
| `fetch_data.py` | `backend/training/` | Old data fetcher |
| `import_kaggle.py` | `backend/training/` | Old Kaggle importer |
| `generate_paper_visuals.py` | `scripts/` | Old paper figure generator |
| `test_data_pipeline.py` | `tests/` | Old pipeline tests |
| `test_feature_engineering.py` | `tests/` | Old feature engineering tests |
| `test_model_metrics.py` | `tests/` | Old model metric tests |

### `legacy/` (top-level docs)
| File | Original Location | Notes |
|---|---|---|
| `PAPER_READY_SUMMARY.md` | Root | Old paper summary (pre-D3 experiment) |
| `TIER2_SUMMARY.md` | Root | Old TIER-2 validation summary |
| `TIER2_VALIDATION_REPORT.md` | Root | Old TIER-2 validation report |
| `KNOWLEDGE_BASE.md` | Root | Old knowledge base |

---

## Why These Were Archived

The previous VAAYU pipeline used:
- Kaggle air quality datasets
- OpenAQ PM₂.₅ observations
- Synthetic/blended spatial maps (IDW + plume/wave adjustments)
- AOD proxy features
- Old scalers trained on non-authoritative data
- Non-chronological cross-validation

**D3** replaces all of these with:
- CPCB CAAQMS authoritative PM₂.₅ observations
- Open-Meteo ERA5-based meteorology
- Strict chronological train/test split (2023 train, 2024 test)
- No imputation, no synthetic PM₂.₅, no AOD

**D4** is the first scientifically valid model trained exclusively on D3 data.

---

*Legacy historical experiment — not used in current scientific evaluation.*
