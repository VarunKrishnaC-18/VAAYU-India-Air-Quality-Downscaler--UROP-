"""
VAAYU D4.2 — Error Analysis and Extreme Event Diagnostics
=========================================================
Comprehensive error analysis:
  - City-level performance
  - Seasonal breakdowns
  - Neutral numeric concentration bins
  - Extreme event evaluations (>100, >150, >250 µg/m³)
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

log = logging.getLogger(__name__)

# Neutral numeric concentration ranges
NUMERIC_RANGES = [
    ("0_to_30",    0.0,   30.0),
    ("30_to_60",  30.0,   60.0),
    ("60_to_90",  60.0,   90.0),
    ("90_to_120", 90.0,  120.0),
    ("120_to_250", 120.0, 250.0),
    ("gt_250",    250.0, 5000.0),
]


def _get_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    elif month in (3, 4, 5):
        return "Pre-monsoon"
    elif month in (6, 7, 8, 9):
        return "Monsoon"
    else:
        return "Post-monsoon"


def _calc_subset_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    if len(y_true) < 2:
        return {"r2": None, "rmse": None, "mae": None, "bias": None, "n": len(y_true)}
    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    bias = float(np.mean(y_pred - y_true))
    return {
        "r2": round(r2, 4),
        "rmse": round(rmse, 3),
        "mae": round(mae, 3),
        "bias": round(bias, 3),
        "mean_true": round(float(np.mean(y_true)), 2),
        "mean_pred": round(float(np.mean(y_pred)), 2),
        "n": int(len(y_true)),
    }


def _calc_extreme_metrics(y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> dict:
    mask = y_true > threshold
    yt_sub = y_true[mask]
    yp_sub = y_pred[mask]
    if len(yt_sub) == 0:
        return {"threshold": threshold, "n": 0}
    under_pct = float(np.mean(yp_sub < yt_sub) * 100.0)
    bias = float(np.mean(yp_sub - yt_sub))
    rmse = float(np.sqrt(mean_squared_error(yt_sub, yp_sub)))
    mae = float(mean_absolute_error(yt_sub, yp_sub))
    return {
        "threshold": threshold,
        "n_samples": int(len(yt_sub)),
        "observed_mean": round(float(np.mean(yt_sub)), 2),
        "predicted_mean": round(float(np.mean(yp_sub)), 2),
        "bias": round(bias, 2),
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "pct_underpredicted": round(under_pct, 1),
    }


def run_comprehensive_error_analysis(
    df_test: pd.DataFrame,
    y_pred: np.ndarray,
    target_col: str = "pm25_city_mean",
) -> Dict[str, Any]:
    df = df_test.copy().reset_index(drop=True)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df["_pred"]   = y_pred
    df["_resid"]  = df["_pred"] - df[target_col]
    df["_month"]  = df["timestamp_utc"].dt.month
    df["_season"] = df["_month"].apply(_get_season)

    # 1. City Analysis
    city_errors = {}
    for city, grp in df.groupby("canonical_city"):
        city_errors[city] = _calc_subset_metrics(grp[target_col].values, grp["_pred"].values)

    # 2. Seasonal Analysis
    season_errors = {}
    for s in ["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"]:
        grp = df[df["_season"] == s]
        season_errors[s] = _calc_subset_metrics(grp[target_col].values, grp["_pred"].values) if len(grp) else {"n": 0}

    # 3. Numeric Concentration Range Analysis
    range_errors = {}
    for label, lo, hi in NUMERIC_RANGES:
        grp = df[(df[target_col] >= lo) & (df[target_col] < hi)]
        range_errors[label] = _calc_subset_metrics(grp[target_col].values, grp["_pred"].values) if len(grp) else {"n": 0}

    # 4. Extreme Event Analyses (>100, >150, >250 µg/m³)
    yt = df[target_col].values
    yp = df["_pred"].values
    extreme_analysis = {
        "gt_100": _calc_extreme_metrics(yt, yp, 100.0),
        "gt_150": _calc_extreme_metrics(yt, yp, 150.0),
        "gt_250": _calc_extreme_metrics(yt, yp, 250.0),
    }

    return {
        "city_errors": city_errors,
        "season_errors": season_errors,
        "range_errors": range_errors,
        "extreme_events": extreme_analysis,
    }


def save_error_analysis(analysis: Dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "error_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)

    pd.DataFrame.from_dict(analysis["city_errors"], orient="index").to_csv(
        output_dir / "city_error_breakdown.csv"
    )
    pd.DataFrame.from_dict(analysis["season_errors"], orient="index").to_csv(
        output_dir / "season_error_breakdown.csv"
    )
    pd.DataFrame.from_dict(analysis["range_errors"], orient="index").to_csv(
        output_dir / "range_error_breakdown.csv"
    )
    pd.DataFrame.from_dict(analysis["extreme_events"], orient="index").to_csv(
        output_dir / "extreme_event_breakdown.csv"
    )
    log.info("Error analysis saved to %s", output_dir)
