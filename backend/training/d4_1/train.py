"""
VAAYU D4.1 — Training and Validation Pipeline
=============================================
Manages spatial GroupKFold CV and final model evaluation for:
  - BASE (D4 baseline reproduction)
  - Experiment A (Hyperparameter optimization)
  - Experiment B (BLH addition)
  - Experiment C (Specific humidity replacement)
  - Experiment D (Combined: Opt + BLH + SH + CV-derived iterations)

CRITICAL RULES:
  - 2023 = training + spatial GroupKFold CV (5 folds by canonical_city)
  - 2024 = frozen test set (evaluated once at the end)
  - CV-derived early stopping: final model iteration count set to median best_iteration from CV
  - Zero leakage, zero legacy dependencies
"""
import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import xgboost as xgb

from backend.training.d4_1.config import (
    GROUP_COL, N_FOLDS, SEED_GLOBAL, SEED_LGB, SEED_RF, SEED_XGB, TARGET
)

log = logging.getLogger(__name__)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {
        "r2": round(r2, 6),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "n": int(len(y_true)),
    }


def make_d4_baseline_model(model_name: str, seed_offset: int = 0) -> Any:
    """Creates exact D4 baseline model configuration."""
    if model_name == "LightGBM":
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
            random_state=SEED_LGB + seed_offset,
            n_jobs=-1,
            verbose=-1,
        )
    elif model_name == "XGBoost":
        return xgb.XGBRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            min_child_weight=5,
            random_state=SEED_XGB + seed_offset,
            n_jobs=-1,
            tree_method="hist",
            eval_metric="rmse",
        )
    elif model_name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=300,
            max_depth=20,
            min_samples_leaf=5,
            max_features=0.6,
            random_state=SEED_RF + seed_offset,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")


def make_configured_model(model_name: str, params: Dict[str, Any], n_estimators: int, seed_offset: int = 0) -> Any:
    """Creates a model instance with given hyperparameter dict and n_estimators."""
    p = dict(params)
    p.pop("n_estimators", None)
    p.pop("recommended_n_estimators", None)

    if model_name == "LightGBM":
        return lgb.LGBMRegressor(
            **p,
            n_estimators=n_estimators,
            random_state=SEED_LGB + seed_offset,
            n_jobs=-1,
            verbose=-1,
        )
    elif model_name == "XGBoost":
        return xgb.XGBRegressor(
            **p,
            n_estimators=n_estimators,
            random_state=SEED_XGB + seed_offset,
            n_jobs=-1,
            tree_method="hist",
            eval_metric="rmse",
        )
    elif model_name == "RandomForest":
        return RandomForestRegressor(
            **p,
            n_estimators=n_estimators,
            random_state=SEED_RF + seed_offset,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")


def run_spatial_cv(
    model_name: str,
    params: Optional[Dict[str, Any]],
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = N_FOLDS,
    use_early_stopping: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], np.ndarray, List[int]]:
    """
    Run 5-fold spatial GroupKFold CV.
    Returns:
      - summary_metrics: mean and std across folds
      - fold_metrics: metrics per fold
      - oof_preds: out-of-fold predictions
      - best_iterations: best iteration per fold
    """
    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros(len(y), dtype=np.float64)
    fold_metrics = []
    best_iterations = []

    for fold_idx, (trn_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, y_tr = X.iloc[trn_idx], y[trn_idx]
        X_va, y_va = X.iloc[val_idx], y[val_idx]
        val_cities = sorted(np.unique(groups[val_idx]).tolist())

        if params is None:
            # Baseline model
            model = make_d4_baseline_model(model_name, seed_offset=fold_idx)
        else:
            base_n_est = params.get("n_estimators", 500)
            model = make_configured_model(model_name, params, n_estimators=base_n_est, seed_offset=fold_idx)

        # Fit with or without early stopping
        if use_early_stopping and model_name == "LightGBM":
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
            b_iter = int(model.best_iteration_) if hasattr(model, "best_iteration_") and model.best_iteration_ else model.n_estimators
            best_iterations.append(b_iter)
            pred = model.predict(X_va)

        elif use_early_stopping and model_name == "XGBoost":
            model.set_params(early_stopping_rounds=50)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                verbose=False,
            )
            b_iter = int(model.best_iteration) if hasattr(model, "best_iteration") and model.best_iteration is not None else model.n_estimators
            best_iterations.append(b_iter)
            pred = model.predict(X_va)

        else:
            model.fit(X_tr, y_tr)
            b_iter = getattr(model, "n_estimators", 150)
            best_iterations.append(b_iter)
            pred = model.predict(X_va)

        oof_preds[val_idx] = pred
        m = compute_metrics(y_va, pred)
        m["fold"] = fold_idx + 1
        m["val_cities"] = val_cities
        m["best_iteration"] = b_iter
        fold_metrics.append(m)
        log.info("  Fold %d: R²=%.4f, RMSE=%.2f, MAE=%.2f (cities: %s)",
                 fold_idx + 1, m["r2"], m["rmse"], m["mae"], val_cities)

    overall_m = compute_metrics(y, oof_preds)
    r2_scores = [f["r2"] for f in fold_metrics]
    rmse_scores = [f["rmse"] for f in fold_metrics]
    mae_scores = [f["mae"] for f in fold_metrics]

    summary = {
        "model": model_name,
        "mean_r2": float(np.mean(r2_scores)),
        "std_r2": float(np.std(r2_scores)),
        "mean_rmse": float(np.mean(rmse_scores)),
        "std_rmse": float(np.std(rmse_scores)),
        "mean_mae": float(np.mean(mae_scores)),
        "std_mae": float(np.std(mae_scores)),
        "overall_oof_r2": overall_m["r2"],
        "overall_oof_rmse": overall_m["rmse"],
        "overall_oof_mae": overall_m["mae"],
        "median_best_iteration": int(np.median(best_iterations)) if best_iterations else 500,
    }
    return summary, fold_metrics, oof_preds, best_iterations


def train_final_model(
    model_name: str,
    params: Optional[Dict[str, Any]],
    n_estimators: int,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
) -> Any:
    """
    Fits final model on ALL 2023 training data using derived n_estimators.
    NO early stopping against 2024 test data!
    """
    log.info("Training final %s model on all 2023 data (%d rows) with %d estimators ...",
             model_name, len(X_train), n_estimators)
    if params is None:
        if model_name == "LightGBM":
            model = lgb.LGBMRegressor(
                n_estimators=n_estimators,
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
        elif model_name == "XGBoost":
            model = xgb.XGBRegressor(
                n_estimators=n_estimators,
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
                eval_metric="rmse",
            )
        elif model_name == "RandomForest":
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=20,
                min_samples_leaf=5,
                max_features=0.6,
                random_state=SEED_RF,
                n_jobs=-1,
            )
        else:
            raise ValueError(f"Unknown model_name: {model_name}")
    else:
        model = make_configured_model(model_name, params, n_estimators=n_estimators, seed_offset=0)

    model.fit(X_train, y_train)
    return model


def evaluate_test_set(
    model: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Evaluates trained model once on 2024 test data.
    """
    preds = model.predict(X_test)
    metrics = compute_metrics(y_test, preds)
    return metrics, preds
