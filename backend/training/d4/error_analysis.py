"""
VAAYU D4 — Error Analysis and Residual Diagnostics
====================================================
City-level, seasonal, and concentration-range breakdowns.
Ranges defined BEFORE inspecting results (no post-hoc adjustment).
"""
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# PM2.5 concentration ranges defined a priori (µg/m³)
# Based on India NAAQS standards and WHO guidelines
PM25_RANGES = [
    ("Very_Low",   0,   15),
    ("Low",       15,   30),
    ("Moderate",  30,   60),
    ("High",      60,  100),
    ("Very_High", 100, 500),
]

# Indian meteorological seasons (month → label)
def _get_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    elif month in (3, 4, 5):
        return "Pre-monsoon"
    elif month in (6, 7, 8, 9):
        return "Monsoon"
    else:
        return "Post-monsoon"


def run_error_analysis(df_test: pd.DataFrame, y_pred: np.ndarray,
                       target_col: str = "pm25_city_mean") -> dict:
    """
    Full error analysis for a single model's predictions on 2024 test set.

    Parameters
    ----------
    df_test  : D3 test dataframe with metadata (canonical_city, timestamp_utc)
    y_pred   : model predictions aligned with df_test
    target_col : target column name

    Returns
    -------
    dict with city_errors, season_errors, range_errors
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    df = df_test.copy().reset_index(drop=True)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df["_pred"]   = y_pred
    df["_resid"]  = df["_pred"] - df[target_col]
    df["_month"]  = df["timestamp_utc"].dt.month
    df["_season"] = df["_month"].apply(_get_season)

    def metrics_dict(yt, yp):
        if len(yt) < 2:
            return {"r2": None, "rmse": None, "mae": None, "n": len(yt)}
        return {
            "r2":   round(r2_score(yt, yp), 4),
            "rmse": round(mean_squared_error(yt, yp, squared=False), 3),
            "mae":  round(mean_absolute_error(yt, yp), 3),
            "n":    int(len(yt)),
        }

    # ── City breakdown ─────────────────────────────────────────────────────
    city_errors = {}
    for city, grp in df.groupby("canonical_city"):
        yt = grp[target_col].values
        yp = grp["_pred"].values
        city_errors[city] = metrics_dict(yt, yp)

    # ── Seasonal breakdown ─────────────────────────────────────────────────
    season_errors = {}
    for season in ["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"]:
        grp = df[df["_season"] == season]
        if len(grp) == 0:
            season_errors[season] = {"r2": None, "rmse": None, "mae": None, "n": 0}
            continue
        yt = grp[target_col].values
        yp = grp["_pred"].values
        season_errors[season] = metrics_dict(yt, yp)

    # ── Concentration range breakdown ──────────────────────────────────────
    range_errors = {}
    for label, lo, hi in PM25_RANGES:
        mask = (df[target_col] >= lo) & (df[target_col] < hi)
        grp = df[mask]
        if len(grp) == 0:
            range_errors[label] = {"r2": None, "rmse": None, "mae": None, "n": 0}
            continue
        yt = grp[target_col].values
        yp = grp["_pred"].values
        range_errors[label] = metrics_dict(yt, yp)
        range_errors[label]["range_ugm3"] = f"[{lo}, {hi})"

    # ── High-PM2.5 underprediction analysis ───────────────────────────────
    high_pm25_mask = df[target_col] >= 100
    if high_pm25_mask.sum() > 0:
        grp = df[high_pm25_mask]
        mean_resid = float(grp["_resid"].mean())
        frac_under = float((grp["_resid"] < 0).mean())
        high_pm25_analysis = {
            "n": int(high_pm25_mask.sum()),
            "mean_residual_pred_minus_actual": round(mean_resid, 3),
            "fraction_underpredicted": round(frac_under, 4),
        }
    else:
        high_pm25_analysis = {"n": 0}

    return {
        "city_errors":        city_errors,
        "season_errors":      season_errors,
        "range_errors":       range_errors,
        "high_pm25_analysis": high_pm25_analysis,
        "pm25_ranges_used":   [(l, lo, hi) for l, lo, hi in PM25_RANGES],
    }
