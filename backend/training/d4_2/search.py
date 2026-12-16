"""
VAAYU D4.2 — Controlled Hyperparameter Search
==============================================
Reproducible search over physically reasonable hyperparameter ranges
using strictly 2023 training data with 5-fold spatial GroupKFold.
"""
import logging
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import xgboost as xgb

from backend.training.d4_2.config import (
    GROUP_COL, N_FOLDS, SEED_LGB, SEED_RF, SEED_SEARCH, SEED_XGB
)

log = logging.getLogger(__name__)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"r2": round(r2, 6), "rmse": round(rmse, 4), "mae": round(mae, 4), "n": int(len(y_true))}


def run_bounded_search(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups: np.ndarray,
    n_configs: int = 25,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Evaluates configurations using 5-fold spatial GroupKFold with early stopping on folds.
    """
    rng = np.random.RandomState(SEED_SEARCH)
    configs = []

    if model_name == "LightGBM":
        # Candidate 1: D4.1-A baseline
        configs.append({
            "learning_rate": 0.05, "num_leaves": 63, "max_depth": -1,
            "min_child_samples": 20, "subsample": 0.8, "colsample_bytree": 0.8,
            "reg_alpha": 0.1, "reg_lambda": 1.0, "n_estimators": 500,
        })
        grid = {
            "learning_rate": [0.03, 0.05, 0.08],
            "num_leaves": [31, 45, 63, 95],
            "max_depth": [-1, 7, 9, 12],
            "min_child_samples": [20, 30, 50],
            "subsample": [0.7, 0.8, 0.9],
            "colsample_bytree": [0.7, 0.8, 0.9],
            "reg_alpha": [0.05, 0.1, 0.5],
            "reg_lambda": [0.5, 1.0, 3.0],
            "n_estimators": [500],
        }
        for _ in range(n_configs - 1):
            cfg = {k: rng.choice(v) for k, v in grid.items()}
            cfg = {k: (int(v) if isinstance(v, (np.integer, int)) and k not in ("reg_alpha", "reg_lambda", "learning_rate") else float(v) if isinstance(v, (np.floating, float)) else int(v)) for k, v in cfg.items()}
            configs.append(cfg)

    elif model_name == "XGBoost":
        configs.append({
            "learning_rate": 0.05, "max_depth": 7, "min_child_weight": 5,
            "subsample": 0.8, "colsample_bytree": 0.8,
            "reg_alpha": 0.1, "reg_lambda": 1.0, "n_estimators": 500,
        })
        grid = {
            "learning_rate": [0.03, 0.05, 0.08],
            "max_depth": [5, 6, 7, 8],
            "min_child_weight": [3, 5, 8],
            "subsample": [0.7, 0.8, 0.9],
            "colsample_bytree": [0.7, 0.8, 0.9],
            "reg_alpha": [0.05, 0.1, 0.5],
            "reg_lambda": [0.5, 1.0, 3.0],
            "n_estimators": [500],
        }
        for _ in range(n_configs - 1):
            cfg = {k: rng.choice(v) for k, v in grid.items()}
            cfg = {k: (int(v) if isinstance(v, (np.integer, int)) and k not in ("reg_alpha", "reg_lambda", "learning_rate") else float(v) if isinstance(v, (np.floating, float)) else int(v)) for k, v in cfg.items()}
            configs.append(cfg)

    elif model_name == "RandomForest":
        configs.append({
            "n_estimators": 150, "max_depth": 20, "min_samples_split": 5,
            "min_samples_leaf": 5, "max_features": 0.6, "max_samples": 0.7,
        })
        grid = {
            "n_estimators": [100, 150],
            "max_depth": [15, 20, 25],
            "min_samples_split": [5, 10],
            "min_samples_leaf": [5, 8],
            "max_features": [0.5, 0.7],
            "max_samples": [0.6, 0.8],
        }
        for _ in range(min(n_configs, 10) - 1):
            cfg = {k: rng.choice(v) for k, v in grid.items()}
            cfg = {k: (int(v) if isinstance(v, (np.integer, int)) else float(v) if isinstance(v, (np.floating, float)) else v) for k, v in cfg.items()}
            configs.append(cfg)

    gkf = GroupKFold(n_splits=N_FOLDS)
    results = []
    best_r2 = -float("inf")
    best_cfg = None

    log.info("Starting bounded search for %s (%d configs) ...", model_name, len(configs))
    t0 = time.time()

    for idx, cfg in enumerate(configs):
        p = dict(cfg)
        n_est = p.pop("n_estimators", 500)
        fold_r2s, fold_rmses, fold_maes = [], [], []
        best_iters = []

        for fold_idx, (tr_idx, val_idx) in enumerate(gkf.split(X_train, y_train, groups=groups)):
            X_tr, y_tr = X_train.iloc[tr_idx], y_train[tr_idx]
            X_va, y_va = X_train.iloc[val_idx], y_train[val_idx]

            if model_name == "LightGBM":
                model = lgb.LGBMRegressor(
                    **p, n_estimators=n_est, random_state=SEED_LGB + fold_idx,
                    n_jobs=-1, verbose=-1,
                )
                model.fit(
                    X_tr, y_tr, eval_set=[(X_va, y_va)],
                    callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
                )
                b_iter = int(model.best_iteration_) if hasattr(model, "best_iteration_") and model.best_iteration_ else n_est
                best_iters.append(b_iter)
                pred = model.predict(X_va)

            elif model_name == "XGBoost":
                model = xgb.XGBRegressor(
                    **p, n_estimators=n_est, random_state=SEED_XGB + fold_idx,
                    n_jobs=-1, tree_method="hist", eval_metric="rmse", early_stopping_rounds=40,
                )
                model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
                b_iter = int(model.best_iteration) if hasattr(model, "best_iteration") and model.best_iteration is not None else n_est
                best_iters.append(b_iter)
                pred = model.predict(X_va)

            elif model_name == "RandomForest":
                model = RandomForestRegressor(**p, n_estimators=n_est, random_state=SEED_RF + fold_idx, n_jobs=-1)
                model.fit(X_tr, y_tr)
                best_iters.append(n_est)
                pred = model.predict(X_va)

            m = compute_metrics(y_va, pred)
            fold_r2s.append(m["r2"])
            fold_rmses.append(m["rmse"])
            fold_maes.append(m["mae"])

        mean_r2 = float(np.mean(fold_r2s))
        std_r2  = float(np.std(fold_r2s))
        mean_rmse = float(np.mean(fold_rmses))
        mean_mae  = float(np.mean(fold_maes))
        med_iter  = int(np.median(best_iters)) if best_iters else n_est

        res = {
            "config_id": idx + 1,
            "params": cfg,
            "spatial_cv_r2": round(mean_r2, 6),
            "spatial_cv_r2_std": round(std_r2, 6),
            "spatial_cv_rmse": round(mean_rmse, 4),
            "spatial_cv_mae": round(mean_mae, 4),
            "median_best_iteration": med_iter,
        }
        results.append(res)

        if mean_r2 > best_r2:
            best_r2 = mean_r2
            best_cfg = dict(cfg)
            best_cfg["recommended_n_estimators"] = med_iter
            log.info("  [%s cfg #%d] NEW BEST: R²=%.4f±%.4f, RMSE=%.2f, MAE=%.2f (iters=%d)",
                     model_name, idx + 1, mean_r2, std_r2, mean_rmse, mean_mae, med_iter)

    results.sort(key=lambda x: x["spatial_cv_r2"], reverse=True)
    log.info("%s search finished in %.1fs. Best R² = %.4f", model_name, time.time() - t0, best_r2)
    return best_cfg, results
