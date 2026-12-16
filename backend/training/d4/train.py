"""
VAAYU D4 — Model Training
==========================
Trains XGBoost, LightGBM, and Random Forest independently on D3 data.

Protocol:
  - 2023 data → training + spatial GroupKFold CV
  - 2024 data → frozen final test (never touched during model selection)
  - GroupKFold by canonical_city (5 folds)
  - All three models trained with fixed seeds
  - No legacy model objects, no legacy scalers, no legacy hyperparameters
"""
import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
import xgboost as xgb
import lightgbm as lgb

from backend.training.d4.config import (
    D3_DATASET, D4_MODELS, D4_METRICS, D4_VALIDATION,
    N_FOLDS, SEED_XGB, SEED_LGB, SEED_RF, TARGET, TRAIN_YEAR, TEST_YEAR,
)
from backend.training.d4.features import build_features, FEATURE_NAMES

log = logging.getLogger(__name__)


# ── Model Definitions ─────────────────────────────────────────────────────────

def _make_xgb() -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_weight=5,
        random_state=SEED_XGB,
        n_jobs=-1,
        tree_method="hist",
        early_stopping_rounds=50,
        eval_metric="rmse",
    )


def _make_lgb() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=SEED_LGB,
        n_jobs=-1,
        verbose=-1,
    )


def _make_rf() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=20,
        min_samples_leaf=5,
        max_features=0.6,
        random_state=SEED_RF,
        n_jobs=-1,
    )


MODEL_FACTORIES = {
    "XGBoost":       _make_xgb,
    "LightGBM":      _make_lgb,
    "RandomForest":  _make_rf,
}


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    r2   = r2_score(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    mae  = mean_absolute_error(y_true, y_pred)
    return {"r2": round(r2, 6), "rmse": round(rmse, 4), "mae": round(mae, 4),
            "n": int(len(y_true))}


def load_d3_split(d3_path: Path) -> tuple:
    """
    Load D3 dataset, parse timestamps, split 2023/2024.
    Returns (df_train, df_test) preserving all original columns.
    STOP conditions raised as RuntimeError.
    """
    log.info("Loading D3 dataset from %s", d3_path)
    df = pd.read_csv(d3_path, low_memory=False)

    # Verify target exists
    if TARGET not in df.columns:
        raise RuntimeError(f"STOP: Target column '{TARGET}' missing from D3 dataset.")

    # Parse timestamps
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    # Verify no duplicate city-hour keys
    dups = df.duplicated(["canonical_city", "timestamp_utc"]).sum()
    if dups > 0:
        raise RuntimeError(f"STOP: {dups} duplicate city-hour rows in D3 dataset.")

    # Check nulls in target
    null_target = df[TARGET].isna().sum()
    if null_target > 0:
        raise RuntimeError(f"STOP: {null_target} null values in target '{TARGET}'.")

    # Temporal split
    train_mask = df["timestamp_utc"].dt.year == TRAIN_YEAR
    test_mask  = df["timestamp_utc"].dt.year == TEST_YEAR

    df_train = df[train_mask].copy().reset_index(drop=True)
    df_test  = df[test_mask].copy().reset_index(drop=True)

    if len(df_train) == 0:
        raise RuntimeError(f"STOP: No training data found for year {TRAIN_YEAR}.")
    if len(df_test) == 0:
        raise RuntimeError(f"STOP: No test data found for year {TEST_YEAR}.")

    # Verify chronological separation
    train_max = df_train["timestamp_utc"].max()
    test_min  = df_test["timestamp_utc"].min()
    if not (train_max < test_min):
        raise RuntimeError(
            f"STOP: Chronological split invalid. train_max={train_max}, test_min={test_min}"
        )

    n_train_cities = df_train["canonical_city"].nunique()
    if n_train_cities < N_FOLDS:
        raise RuntimeError(
            f"STOP: Only {n_train_cities} cities in training data — insufficient for {N_FOLDS}-fold GroupKFold."
        )

    log.info(
        "Split complete: train=%d rows, %d cities (%d); test=%d rows, %d cities (%d)",
        len(df_train), df_train["canonical_city"].nunique(), TRAIN_YEAR,
        len(df_test),  df_test["canonical_city"].nunique(),  TEST_YEAR,
    )
    return df_train, df_test


def _fit_model(name: str, model: Any,
               X_tr: pd.DataFrame, y_tr: pd.Series,
               X_val: pd.DataFrame, y_val: pd.Series) -> Any:
    """Fit a model, using validation set for early stopping where supported."""
    if name == "XGBoost":
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
    elif name == "LightGBM":
        callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)]
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=callbacks,
        )
    else:
        model.fit(X_tr, y_tr)
    return model


def spatial_cv(df_train: pd.DataFrame, model_name: str) -> dict:
    """
    5-fold spatial GroupKFold on 2023 training data.
    Groups = canonical_city (same city never in both train and val within a fold).
    Returns per-fold metrics and means.
    """
    log.info("=== Spatial GroupKFold CV: %s ===", model_name)

    X_all = build_features(df_train)
    y_all = df_train[TARGET].values
    groups = df_train["canonical_city"].values

    gkf = GroupKFold(n_splits=N_FOLDS)
    fold_metrics = []
    cv_assignments = []

    for fold_idx, (tr_idx, val_idx) in enumerate(gkf.split(X_all, y_all, groups)):
        X_tr, X_val = X_all.iloc[tr_idx], X_all.iloc[val_idx]
        y_tr, y_val = y_all[tr_idx], y_all[val_idx]

        tr_cities  = sorted(set(groups[tr_idx]))
        val_cities = sorted(set(groups[val_idx]))

        # Verify no city overlap
        overlap = set(tr_cities) & set(val_cities)
        if overlap:
            raise RuntimeError(f"STOP: City overlap in GroupKFold fold {fold_idx}: {overlap}")

        model = MODEL_FACTORIES[model_name]()
        model = _fit_model(model_name, model, X_tr, y_tr, X_val, y_val)
        y_pred = model.predict(X_val)
        m = _compute_metrics(y_val, y_pred)
        m["fold"] = fold_idx
        m["val_cities"] = val_cities
        m["n_train_cities"] = len(tr_cities)
        fold_metrics.append(m)

        for city in val_cities:
            cv_assignments.append({
                "city": city, "fold": fold_idx, "role": "validation"
            })
        for city in tr_cities:
            cv_assignments.append({
                "city": city, "fold": fold_idx, "role": "train"
            })

        log.info(
            "  Fold %d | val_cities=%s | R²=%.4f RMSE=%.2f MAE=%.2f",
            fold_idx, val_cities, m["r2"], m["rmse"], m["mae"],
        )

    r2s   = [m["r2"]   for m in fold_metrics]
    rmses = [m["rmse"] for m in fold_metrics]
    maes  = [m["mae"]  for m in fold_metrics]

    summary = {
        "model":       model_name,
        "n_folds":     N_FOLDS,
        "mean_r2":     round(float(np.mean(r2s)),   6),
        "std_r2":      round(float(np.std(r2s)),    6),
        "mean_rmse":   round(float(np.mean(rmses)), 4),
        "std_rmse":    round(float(np.std(rmses)),  4),
        "mean_mae":    round(float(np.mean(maes)),  4),
        "std_mae":     round(float(np.std(maes)),   4),
        "fold_details": fold_metrics,
    }
    log.info(
        "  %s Spatial CV Summary: R²=%.4f±%.4f  RMSE=%.2f±%.2f  MAE=%.2f±%.2f",
        model_name, summary["mean_r2"], summary["std_r2"],
        summary["mean_rmse"], summary["std_rmse"],
        summary["mean_mae"], summary["std_mae"],
    )
    return summary, cv_assignments


def train_final_model(model_name: str, df_train: pd.DataFrame,
                      best_model_obj: Any = None) -> Any:
    """
    Train selected model on ALL 2023 training data (no val set for early stopping).
    For XGBoost/LGB: use n_estimators from earlier CV run; no early stopping here.
    """
    log.info("Training final %s on full 2023 data...", model_name)
    X_all = build_features(df_train)
    y_all = df_train[TARGET].values

    if model_name == "XGBoost":
        # Use best_ntree_limit from CV if available; otherwise safe fixed value
        best_n = 1000
        if best_model_obj is not None and hasattr(best_model_obj, "best_iteration"):
            best_n = max(best_model_obj.best_iteration, 100)
        model = xgb.XGBRegressor(
            n_estimators=best_n,
            learning_rate=0.05,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            min_child_weight=5,
            random_state=SEED_XGB,
            n_jobs=-1,
            tree_method="hist",
        )
        model.fit(X_all, y_all, verbose=False)
    elif model_name == "LightGBM":
        best_n = 1000
        if best_model_obj is not None and hasattr(best_model_obj, "best_iteration_"):
            best_n = max(best_model_obj.best_iteration_, 100)
        model = lgb.LGBMRegressor(
            n_estimators=best_n,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=SEED_LGB,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_all, y_all)
    else:
        model = _make_rf()
        model.fit(X_all, y_all)

    log.info("Final %s trained.", model_name)
    return model


def evaluate_final(model: Any, df_test: pd.DataFrame, model_name: str) -> dict:
    """
    ONE-TIME evaluation on 2024 final test data.
    Returns metrics dict with per-city breakdown.
    """
    X_test = build_features(df_test)
    y_test = df_test[TARGET].values
    y_pred = model.predict(X_test)

    overall = _compute_metrics(y_test, y_pred)
    overall["model"]  = model_name
    overall["period"] = str(TEST_YEAR)

    # Per-city breakdown
    df_test = df_test.copy()
    df_test["_pred"] = y_pred
    city_metrics = {}
    for city, grp in df_test.groupby("canonical_city"):
        yt = grp[TARGET].values
        yp = grp["_pred"].values
        city_metrics[city] = _compute_metrics(yt, yp)

    overall["city_metrics"] = city_metrics
    return overall, y_pred


def run_training_pipeline(d3_path: Path) -> dict:
    """
    Full D4 training pipeline:
    1. Load + split D3 data
    2. Build features, run leakage audit
    3. Spatial GroupKFold CV for all three models
    4. Select best model (criterion: mean spatial CV R²)
    5. Train final model on all 2023 data
    6. ONE-TIME evaluate on 2024 test
    7. Save all artifacts
    """
    t0 = time.time()

    # ── Load and split ────────────────────────────────────────────────────────
    df_train, df_test = load_d3_split(d3_path)

    # ── Leakage audit ─────────────────────────────────────────────────────────
    from backend.training.d4.features import leakage_audit
    log.info("Running leakage audit...")
    X_sample = build_features(df_train.head(5000))
    y_sample  = df_train[TARGET].head(5000)
    leakage_result = leakage_audit(X_sample, y_sample)
    log.info("Leakage audit: %s", leakage_result["status"])

    # ── Spatial CV for all three models ───────────────────────────────────────
    all_cv_results = {}
    all_cv_assignments = []
    last_models = {}

    for model_name in MODEL_FACTORIES:
        cv_summary, assignments = spatial_cv(df_train, model_name)
        all_cv_results[model_name] = cv_summary
        all_cv_assignments.extend(assignments)

    # Save spatial CV assignments
    D4_VALIDATION.mkdir(parents=True, exist_ok=True)
    cv_assign_df = pd.DataFrame(all_cv_assignments)
    cv_assign_df.to_csv(D4_VALIDATION / "spatial_cv_assignments.csv", index=False)
    log.info("Spatial CV assignments saved.")

    # ── Model selection: highest mean spatial CV R² ───────────────────────────
    best_model_name = max(all_cv_results, key=lambda k: all_cv_results[k]["mean_r2"])
    log.info("=== MODEL SELECTION ===")
    log.info("Criterion: highest mean spatial GroupKFold R²")
    for name, res in all_cv_results.items():
        log.info("  %s: R²=%.4f±%.4f  RMSE=%.2f±%.2f",
                 name, res["mean_r2"], res["std_r2"], res["mean_rmse"], res["std_rmse"])
    log.info(">>> Selected: %s", best_model_name)

    # ── Train final model on all 2023 data ────────────────────────────────────
    final_model = train_final_model(best_model_name, df_train)

    # ── Save all three models (CV-trained representative) ─────────────────────
    D4_MODELS.mkdir(parents=True, exist_ok=True)
    for model_name in MODEL_FACTORIES:
        log.info("Saving final %s model for artifact...", model_name)
        m = train_final_model(model_name, df_train)
        fname = {
            "XGBoost":      "xgboost_model.pkl",
            "LightGBM":     "lightgbm_model.pkl",
            "RandomForest": "random_forest_model.pkl",
        }[model_name]
        with open(D4_MODELS / fname, "wb") as f:
            pickle.dump(m, f)
        last_models[model_name] = m

    final_model = last_models[best_model_name]

    # Save final model separately
    with open(D4_MODELS / "final_model.pkl", "wb") as f:
        pickle.dump(final_model, f)

    # ── ONE-TIME final test evaluation ────────────────────────────────────────
    log.info("=== FINAL TEMPORAL TEST (2024) — ONE-TIME EVALUATION ===")
    final_test_results = {}
    all_test_preds = {}

    for model_name in MODEL_FACTORIES:
        m = last_models[model_name]
        metrics, y_pred = evaluate_final(m, df_test, model_name)
        final_test_results[model_name] = metrics
        all_test_preds[model_name] = y_pred
        log.info(
            "  %s Final Test: R²=%.4f  RMSE=%.2f  MAE=%.2f  n=%d",
            model_name, metrics["r2"], metrics["rmse"], metrics["mae"], metrics["n"]
        )

    # ── Build model comparison table ──────────────────────────────────────────
    rows = []
    for name in MODEL_FACTORIES:
        cv  = all_cv_results[name]
        ft  = final_test_results[name]
        rows.append({
            "Model":              name,
            "Spatial_CV_R2":      cv["mean_r2"],
            "Spatial_CV_RMSE":    cv["mean_rmse"],
            "Spatial_CV_MAE":     cv["mean_mae"],
            "Temporal_Test_R2":   ft["r2"],
            "Temporal_Test_RMSE": ft["rmse"],
            "Temporal_Test_MAE":  ft["mae"],
        })
    comparison_df = pd.DataFrame(rows)

    D4_METRICS.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(D4_METRICS / "model_comparison.csv", index=False)
    log.info("Model comparison table saved.")

    elapsed = time.time() - t0

    return {
        "df_train":            df_train,
        "df_test":             df_test,
        "leakage_result":      leakage_result,
        "cv_results":          all_cv_results,
        "final_test_results":  final_test_results,
        "best_model_name":     best_model_name,
        "final_model":         final_model,
        "all_models":          last_models,
        "all_test_preds":      all_test_preds,
        "elapsed_s":           elapsed,
    }
