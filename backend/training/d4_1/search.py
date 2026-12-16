"""
VAAYU D4.1 — Hyperparameter Optimization
=========================================
Performs controlled, reproducible hyperparameter search for:
  - LightGBM
  - XGBoost
  - Random Forest

CRITICAL LEAKAGE RULES:
  - Search runs ONLY on 2023 training data.
  - 2024 test data NEVER enters search, early stopping, or evaluation.
  - Evaluation metric: mean spatial GroupKFold R² (canonical_city, 5 folds).
  - Seed = 42 for all parameter sampling and model instances.
  - 30-50 configurations tested per model family.
"""
import itertools
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import xgboost as xgb

from backend.training.d4_1.config import (
    GROUP_COL, N_FOLDS, SEED_GLOBAL, SEED_LGB, SEED_RF, SEED_SEARCH, SEED_XGB, TARGET
)

log = logging.getLogger(__name__)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"r2": round(r2, 6), "rmse": round(rmse, 4), "mae": round(mae, 4), "n": int(len(y_true))}


def generate_lgb_search_space(n_samples: int = 35) -> List[Dict[str, Any]]:
    rng = np.random.RandomState(SEED_SEARCH)
    grid = {
        "learning_rate": [0.03, 0.05, 0.08, 0.1],
        "num_leaves": [31, 63, 95, 127],
        "max_depth": [-1, 7, 9, 12],
        "min_child_samples": [10, 20, 30, 50],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "reg_alpha": [0.0, 0.05, 0.1, 1.0],
        "reg_lambda": [0.1, 1.0, 5.0, 10.0],
        "n_estimators": [300, 500, 800],
    }
    configs = []
    # Baseline configuration first
    configs.append({
        "learning_rate": 0.05, "num_leaves": 63, "max_depth": -1,
        "min_child_samples": 20, "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_alpha": 0.1, "reg_lambda": 1.0, "n_estimators": 500,
    })
    for _ in range(n_samples - 1):
        cfg = {k: rng.choice(v) for k, v in grid.items()}
        cfg = {k: (int(v) if isinstance(v, (np.integer, int)) and k not in ("reg_alpha", "reg_lambda", "learning_rate") else float(v) if isinstance(v, (np.floating, float)) else int(v)) for k, v in cfg.items()}
        configs.append(cfg)
    return configs


def generate_xgb_search_space(n_samples: int = 35) -> List[Dict[str, Any]]:
    rng = np.random.RandomState(SEED_SEARCH + 1)
    grid = {
        "learning_rate": [0.03, 0.05, 0.08, 0.1],
        "max_depth": [5, 6, 7, 8, 9],
        "min_child_weight": [1, 3, 5, 10],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "reg_alpha": [0.0, 0.05, 0.1, 1.0],
        "reg_lambda": [0.1, 1.0, 5.0, 10.0],
        "n_estimators": [300, 500, 800],
    }
    configs = []
    # Baseline configuration first
    configs.append({
        "learning_rate": 0.05, "max_depth": 7, "min_child_weight": 5,
        "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_alpha": 0.1, "reg_lambda": 1.0, "n_estimators": 500,
    })
    for _ in range(n_samples - 1):
        cfg = {k: rng.choice(v) for k, v in grid.items()}
        cfg = {k: (int(v) if isinstance(v, (np.integer, int)) and k not in ("reg_alpha", "reg_lambda", "learning_rate") else float(v) if isinstance(v, (np.floating, float)) else int(v)) for k, v in cfg.items()}
        configs.append(cfg)
    return configs


def generate_rf_search_space(n_samples: int = 25) -> List[Dict[str, Any]]:
    rng = np.random.RandomState(SEED_SEARCH + 2)
    grid = {
        "n_estimators": [100, 150, 200],
        "max_depth": [12, 16, 20, 24],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [2, 5, 8],
        "max_features": [0.5, 0.7, "sqrt"],
        "max_samples": [0.5, 0.7, 0.8],
    }
    configs = []
    # Baseline configuration
    configs.append({
        "n_estimators": 150, "max_depth": 20, "min_samples_split": 2,
        "min_samples_leaf": 5, "max_features": 0.6, "max_samples": 0.7,
    })
    for _ in range(n_samples - 1):
        cfg = {k: rng.choice(v) for k, v in grid.items()}
        cfg = {k: (str(v) if k == "max_features" and v == "sqrt" else int(v) if isinstance(v, (np.integer, int)) else float(v) if isinstance(v, (np.floating, float)) else v) for k, v in cfg.items()}
        configs.append(cfg)
    return configs


def evaluate_config_spatial_cv(
    model_name: str,
    params: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups: np.ndarray,
    n_splits: int = N_FOLDS,
) -> Tuple[float, float, float, List[int]]:
    """
    Evaluates one hyperparameter configuration using spatial GroupKFold CV.
    Returns (mean_r2, mean_rmse, mean_mae, best_iterations_per_fold).
    """
    gkf = GroupKFold(n_splits=n_splits)
    fold_r2s, fold_rmses, fold_maes = [], [], []
    best_iters = []

    for fold_idx, (trn_idx, val_idx) in enumerate(gkf.split(X_train, y_train, groups=groups)):
        X_tr, y_tr = X_train.iloc[trn_idx], y_train[trn_idx]
        X_va, y_va = X_train.iloc[val_idx], y_train[val_idx]

        if model_name == "LightGBM":
            p = dict(params)
            n_est = p.pop("n_estimators", 500)
            model = lgb.LGBMRegressor(
                **p,
                n_estimators=n_est,
                random_state=SEED_LGB + fold_idx,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
            )
            best_iters.append(int(model.best_iteration_) if hasattr(model, "best_iteration_") and model.best_iteration_ else n_est)
            pred = model.predict(X_va)

        elif model_name == "XGBoost":
            p = dict(params)
            n_est = p.pop("n_estimators", 500)
            model = xgb.XGBRegressor(
                **p,
                n_estimators=n_est,
                random_state=SEED_XGB + fold_idx,
                n_jobs=-1,
                tree_method="hist",
                eval_metric="rmse",
                early_stopping_rounds=30,
            )
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                verbose=False,
            )
            best_iters.append(int(model.best_iteration) if hasattr(model, "best_iteration") and model.best_iteration is not None else n_est)
            pred = model.predict(X_va)

        elif model_name == "RandomForest":
            p = dict(params)
            model = RandomForestRegressor(
                **p,
                random_state=SEED_RF + fold_idx,
                n_jobs=-1,
            )
            model.fit(X_tr, y_tr)
            best_iters.append(p.get("n_estimators", 150))
            pred = model.predict(X_va)

        else:
            raise ValueError(f"Unknown model_name: {model_name}")

        m = _compute_metrics(y_va, pred)
        fold_r2s.append(m["r2"])
        fold_rmses.append(m["rmse"])
        fold_maes.append(m["mae"])

    return float(np.mean(fold_r2s)), float(np.mean(fold_rmses)), float(np.mean(fold_maes)), best_iters


def run_hyperparameter_search(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups: np.ndarray,
    n_configs: int = 30,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Run full randomized spatial CV hyperparameter search for a given model.
    Returns (best_config, all_results_sorted).
    """
    log.info("Starting hyperparameter search for %s (%d configs) ...", model_name, n_configs)
    if model_name == "LightGBM":
        configs = generate_lgb_search_space(n_configs)
    elif model_name == "XGBoost":
        configs = generate_xgb_search_space(n_configs)
    elif model_name == "RandomForest":
        configs = generate_rf_search_space(min(n_configs, 20))
    else:
        raise ValueError(f"Unknown model: {model_name}")

    results = []
    best_r2 = -float("inf")
    best_cfg = None

    t0 = time.time()
    for idx, cfg in enumerate(configs):
        r2, rmse, mae, iters = evaluate_config_spatial_cv(
            model_name, cfg, X_train, y_train, groups, n_splits=N_FOLDS
        )
        med_iter = int(np.median(iters)) if iters else cfg.get("n_estimators", 500)
        res = {
            "config_id": idx + 1,
            "params": cfg,
            "spatial_cv_r2": round(r2, 6),
            "spatial_cv_rmse": round(rmse, 4),
            "spatial_cv_mae": round(mae, 4),
            "median_best_iteration": med_iter,
        }
        results.append(res)
        if r2 > best_r2:
            best_r2 = r2
            best_cfg = dict(cfg)
            best_cfg["recommended_n_estimators"] = med_iter
            log.info("  [%s cfg #%d/%d] NEW BEST: R²=%.4f, RMSE=%.2f, MAE=%.2f (med_iter=%d)",
                     model_name, idx + 1, len(configs), r2, rmse, mae, med_iter)

    # Sort results by spatial_cv_r2 descending
    results.sort(key=lambda x: x["spatial_cv_r2"], reverse=True)
    elapsed = time.time() - t0
    log.info("%s search finished in %.1fs. Best R² = %.4f", model_name, elapsed, best_r2)
    return best_cfg, results
