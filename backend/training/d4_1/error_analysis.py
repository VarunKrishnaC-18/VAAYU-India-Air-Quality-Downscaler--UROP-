"""
VAAYU D4.1 — Error Analysis and Residual Diagnostics
====================================================
Comprehensive performance decomposition across:
  - Canonical cities (spatial generalization)
  - Meteorological seasons (temporal generalization)
  - Concentration bands (dynamic range coverage)
  - High-PM2.5 residual analysis (>100 µg/m³ extreme pollution events)
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

log = logging.getLogger(__name__)

# Concentration bands defined a priori (µg/m³) based on CPCB NAAQS & WHO
PM25_RANGES = [
    ("Good (0-30)",         0.0,   30.0),
    ("Satisfactory (30-60)", 30.0,  60.0),
    ("Moderate (60-90)",    60.0,  90.0),
    ("Poor (90-120)",       90.0, 120.0),
    ("Very Poor (120-250)", 120.0, 250.0),
    ("Severe (>250)",       250.0, 2000.0),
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


def _calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    if len(y_true) < 2:
        return {"r2": None, "rmse": None, "mae": None, "n": len(y_true), "bias": None}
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


def run_error_analysis(
    df_test: pd.DataFrame,
    y_pred: np.ndarray,
    target_col: str = "pm25_city_mean",
) -> Dict[str, Any]:
    """
    Computes breakdowns for 2024 test predictions.
    """
    df = df_test.copy().reset_index(drop=True)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df["_pred"] = y_pred
    df["_resid"] = df["_pred"] - df[target_col]
    df["_month"] = df["timestamp_utc"].dt.month
    df["_season"] = df["_month"].apply(_get_season)

    # 1. City Breakdown
    city_errors = {}
    for city, grp in df.groupby("canonical_city"):
        yt = grp[target_col].values
        yp = grp["_pred"].values
        city_errors[city] = _calc_metrics(yt, yp)

    # 2. Seasonal Breakdown
    season_errors = {}
    for season in ["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"]:
        grp = df[df["_season"] == season]
        if len(grp) == 0:
            season_errors[season] = {"r2": None, "rmse": None, "mae": None, "n": 0, "bias": None}
        else:
            yt = grp[target_col].values
            yp = grp["_pred"].values
            season_errors[season] = _calc_metrics(yt, yp)

    # 3. Concentration Range Breakdown
    range_errors = {}
    for label, lo, hi in PM25_RANGES:
        grp = df[(df[target_col] >= lo) & (df[target_col] < hi)]
        if len(grp) == 0:
            range_errors[label] = {"r2": None, "rmse": None, "mae": None, "n": 0, "bias": None}
        else:
            yt = grp[target_col].values
            yp = grp["_pred"].values
            range_errors[label] = _calc_metrics(yt, yp)

    # 4. Extreme Pollution Residual Analysis (PM2.5 > 100 ug/m3)
    high_pm = df[df[target_col] > 100.0]
    if len(high_pm) > 0:
        yt_h = high_pm[target_col].values
        yp_h = high_pm["_pred"].values
        under_est_pct = float(np.mean(yp_h < yt_h) * 100)
        mean_under_est = float(np.mean(yt_h - yp_h))
        extreme_analysis = {
            "n_samples": int(len(high_pm)),
            "pct_of_test_set": round(float(len(high_pm) / len(df) * 100), 2),
            "mean_true": round(float(np.mean(yt_h)), 2),
            "mean_pred": round(float(np.mean(yp_h)), 2),
            "mean_bias": round(float(np.mean(yp_h - yt_h)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(yt_h, yp_h))), 2),
            "mae": round(float(mean_absolute_error(yt_h, yp_h)), 2),
            "pct_underpredicted": round(under_est_pct, 1),
            "mean_underprediction_gap": round(mean_under_est, 2),
        }
    else:
        extreme_analysis = {"n_samples": 0}

    return {
        "city_errors": city_errors,
        "season_errors": season_errors,
        "range_errors": range_errors,
        "extreme_event_analysis": extreme_analysis,
    }


def save_error_analysis(analysis: Dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "error_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)

    # Save CSVs for easy table inspection
    pd.DataFrame.from_dict(analysis["city_errors"], orient="index").to_csv(
        output_dir / "city_error_breakdown.csv"
    )
    pd.DataFrame.from_dict(analysis["season_errors"], orient="index").to_csv(
        output_dir / "season_error_breakdown.csv"
    )
    pd.DataFrame.from_dict(analysis["range_errors"], orient="index").to_csv(
        output_dir / "range_error_breakdown.csv"
    )
    log.info("Error analysis saved to %s", output_dir)
