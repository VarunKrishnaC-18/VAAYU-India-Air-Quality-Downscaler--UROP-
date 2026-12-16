"""
VAAYU D4.2 — Training and Spatial Cross-Validation
==================================================
Spatial GroupKFold cross-validation and final model fitting.
"""
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import xgboost as xgb

from backend.training.d4_2.config import (
    GROUP_COL, N_FOLDS, SEED_LGB, SEED_RF, SEED_XGB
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


def make_model(model_name: str, params: Dict[str, Any], n_estimators: int, seed_offset: int = 0) -> Any:
    p = dict(params)
    p.pop("n_estimators", None)
    p.pop("recommended_n_estimators", None)

    if model_name == "LightGBM":
        return lgb.LGBMRegressor(
            **p, n_estimators=n_estimators, random_state=SEED_LGB + seed_offset,
            n_jobs=-1, verbose=-1,
        )
    elif model_name == "XGBoost":
        return xgb.XGBRegressor(
            **p, n_estimators=n_estimators, random_state=SEED_XGB + seed_offset,
            n_jobs=-1, tree_method="hist", eval_metric="rmse",
        )
    elif model_name == "RandomForest":
        return RandomForestRegressor(
            **p, n_estimators=n_estimators, random_state=SEED_RF + seed_offset,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")


def run_spatial_cv(
    model_name: str,
    params: Dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = N_FOLDS,
    stopping_rounds: int = 40,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], np.ndarray, List[int]]:
    """
    Executes 5-fold spatial GroupKFold CV.
    Returns (summary_dict, fold_metrics_list, oof_predictions, best_iterations).
    """
    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros(len(y), dtype=np.float64)
    fold_metrics = []
    best_iterations = []

    base_n_est = params.get("n_estimators", 500)

    for fold_idx, (trn_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, y_tr = X.iloc[trn_idx], y[trn_idx]
        X_va, y_va = X.iloc[val_idx], y[val_idx]
        val_cities = sorted(np.unique(groups[val_idx]).tolist())

        model = make_model(model_name, params, n_estimators=base_n_est, seed_offset=fold_idx)

        if model_name == "LightGBM":
            model.fit(
                X_tr, y_tr, eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(stopping_rounds=stopping_rounds, verbose=False)],
            )
            b_iter = int(model.best_iteration_) if hasattr(model, "best_iteration_") and model.best_iteration_ else base_n_est
            best_iterations.append(b_iter)
            pred = model.predict(X_va)

        elif model_name == "XGBoost":
            model.set_params(early_stopping_rounds=stopping_rounds)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            b_iter = int(model.best_iteration) if hasattr(model, "best_iteration") and model.best_iteration is not None else base_n_est
            best_iterations.append(b_iter)
            pred = model.predict(X_va)

        elif model_name == "RandomForest":
            model.fit(X_tr, y_tr)
            best_iterations.append(base_n_est)
            pred = model.predict(X_va)

        oof_preds[val_idx] = pred
        m = compute_metrics(y_va, pred)
        m["fold"] = fold_idx + 1
        m["val_cities"] = val_cities
        m["best_iteration"] = best_iterations[-1]
        fold_metrics.append(m)

    r2s   = [f["r2"] for f in fold_metrics]
    rmses = [f["rmse"] for f in fold_metrics]
    maes  = [f["mae"] for f in fold_metrics]

    summary = {
        "model": model_name,
        "mean_r2": float(np.mean(r2s)),
        "std_r2": float(np.std(r2s)),
        "mean_rmse": float(np.mean(rmses)),
        "std_rmse": float(np.std(rmses)),
        "mean_mae": float(np.mean(maes)),
        "std_mae": float(np.std(maes)),
        "median_best_iteration": int(np.median(best_iterations)) if best_iterations else base_n_est,
    }
    return summary, fold_metrics, oof_preds, best_iterations


def train_final_model(
    model_name: str,
    params: Dict[str, Any],
    n_estimators: int,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
) -> Any:
    """
    Fits final model on ALL 2023 training data using derived iteration count.
    """
    log.info("Refitting final %s model on all 2023 data (%d rows) with %d estimators ...",
             model_name, len(X_train), n_estimators)
    model = make_model(model_name, params, n_estimators=n_estimators, seed_offset=0)
    model.fit(X_train, y_train)
    return model
