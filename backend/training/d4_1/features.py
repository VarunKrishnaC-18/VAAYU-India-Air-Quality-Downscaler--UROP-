"""
VAAYU D4.1 — Feature Engineering
==================================
Builds feature matrices for four experiments:
  BASE  — exact D4 feature set (23 features)
  A     — same as BASE (hyperparameter search only)
  B     — BASE + boundary_layer_height_m (24 features)
  C     — BASE - dew_point_depression + specific_humidity_gkg (23 features)
  D     — BASE - dew_point_depression + specific_humidity_gkg
          + boundary_layer_height_m (24 features)

No PM2.5 features. No AOD. No pollutants. No lagged PM2.5.
"""
import json
import math
import logging
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from backend.training.d4_1.config import FORBIDDEN_FEATURES

log = logging.getLogger(__name__)

# ── Meteorological pass-through columns ──────────────────────────────────────
_METEO_RAW = [
    "temp_2m_c", "humidity_pct", "dew_point_c", "wind_speed_kmh",
    "surface_pressure_hpa", "precipitation_mm", "cloud_cover_pct",
    "solar_radiation_wm2",
]

# ── D4 baseline feature list (23) ─────────────────────────────────────────────
FEATURE_NAMES_BASE = [
    "temp_2m_c", "humidity_pct", "dew_point_c", "wind_speed_kmh",
    "surface_pressure_hpa", "precipitation_mm", "cloud_cover_pct",
    "solar_radiation_wm2",
    "wind_dir_sin", "wind_dir_cos",
    "dew_point_depression",
    "latitude", "longitude",
    "hour", "day_of_week", "month", "day_of_year", "is_weekend", "season",
    "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos",
]

# ── D4.1-C/D feature list: replace dew_point_depression → specific_humidity ──
FEATURE_NAMES_SH = [
    "temp_2m_c", "humidity_pct", "dew_point_c", "wind_speed_kmh",
    "surface_pressure_hpa", "precipitation_mm", "cloud_cover_pct",
    "solar_radiation_wm2",
    "wind_dir_sin", "wind_dir_cos",
    "specific_humidity_gkg",           # replaces dew_point_depression
    "latitude", "longitude",
    "hour", "day_of_week", "month", "day_of_year", "is_weekend", "season",
    "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos",
]

# ── D4.1-B feature list: BASE + BLH ──────────────────────────────────────────
FEATURE_NAMES_BLH = FEATURE_NAMES_BASE + ["boundary_layer_height_m"]

# ── D4.1-D feature list: SH + BLH ────────────────────────────────────────────
FEATURE_NAMES_D = FEATURE_NAMES_SH + ["boundary_layer_height_m"]

EXPERIMENT_FEATURES = {
    "BASE": FEATURE_NAMES_BASE,
    "A":    FEATURE_NAMES_BASE,   # A is hyperparameter search only, same features
    "B":    FEATURE_NAMES_BLH,
    "C":    FEATURE_NAMES_SH,
    "D":    FEATURE_NAMES_D,
}


def _india_season(month: pd.Series) -> pd.Series:
    """India meteorological seasons: 0=Winter(DJF) 1=Pre-monsoon(MAM)
       2=Monsoon(JJAS) 3=Post-monsoon(ON)"""
    m = month
    return pd.cut(
        m,
        bins=[0, 2, 5, 9, 11, 12],
        labels=[0, 1, 2, 3, 0],
        ordered=False,
    ).astype(int)


def _specific_humidity(dew_point_c: pd.Series,
                       surface_pressure_hpa: pd.Series) -> pd.Series:
    """
    Specific humidity in g/kg using Bolton (1980) saturation vapour pressure.

    e_s(Td) = 6.112 * exp(17.67 * Td / (Td + 243.5))   [hPa]
    q = 0.622 * e_s / (P_hPa - e_s)                     [kg/kg]
    specific_humidity_gkg = 1000 * q                     [g/kg]

    Physically valid range: ~0.5 – 25 g/kg for India.
    No PM2.5 dependence.
    """
    Td = dew_point_c
    P  = surface_pressure_hpa
    e_s = 6.112 * np.exp(17.67 * Td / (Td + 243.5))
    # Guard against P <= e_s (physically impossible but guard for edge cases)
    denom = P - e_s
    denom = denom.where(denom > 0.01, other=0.01)
    q = 0.622 * e_s / denom
    return (1000.0 * q).clip(lower=0.0, upper=100.0)


def build_features(df: pd.DataFrame, experiment: str = "BASE") -> pd.DataFrame:
    """
    Build feature matrix for a given D4.1 experiment.

    Parameters
    ----------
    df         : D3 (or D3+BLH) dataframe with timestamp_utc parsed as datetime
    experiment : one of 'BASE','A','B','C','D'

    Returns
    -------
    DataFrame of shape (n, n_features) matching EXPERIMENT_FEATURES[experiment]
    """
    if experiment not in EXPERIMENT_FEATURES:
        raise ValueError(f"Unknown experiment: {experiment}")
    feature_list = EXPERIMENT_FEATURES[experiment]

    # Required base columns
    required = _METEO_RAW + ["wind_direction_deg", "latitude", "longitude",
                             "timestamp_utc"]
    if experiment in ("B", "D"):
        required.append("boundary_layer_height_m")

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"D3 dataset missing required columns: {missing}")

    ts  = pd.to_datetime(df["timestamp_utc"], utc=True)
    feat = pd.DataFrame(index=df.index)

    # Meteorological pass-through
    for col in _METEO_RAW:
        feat[col] = df[col].values

    # Wind direction circular
    wd_rad = df["wind_direction_deg"] * math.pi / 180.0
    feat["wind_dir_sin"] = np.sin(wd_rad)
    feat["wind_dir_cos"] = np.cos(wd_rad)

    # Derived moisture feature
    if experiment in ("BASE", "A", "B"):
        feat["dew_point_depression"] = (df["temp_2m_c"].values
                                        - df["dew_point_c"].values)
    else:
        feat["specific_humidity_gkg"] = _specific_humidity(
            df["dew_point_c"], df["surface_pressure_hpa"]
        ).values

    # Spatial
    feat["latitude"]  = df["latitude"].values
    feat["longitude"] = df["longitude"].values

    # Temporal
    hour  = ts.dt.hour
    doy   = ts.dt.dayofyear
    month = ts.dt.month
    dow   = ts.dt.dayofweek

    feat["hour"]        = hour.values
    feat["day_of_week"] = dow.values
    feat["month"]       = month.values
    feat["day_of_year"] = doy.values
    feat["is_weekend"]  = (dow >= 5).astype(int).values
    feat["season"]      = _india_season(month).values

    feat["hour_sin"]        = np.sin(hour.values * 2 * math.pi / 24)
    feat["hour_cos"]        = np.cos(hour.values * 2 * math.pi / 24)
    feat["day_of_year_sin"] = np.sin(doy.values * 2 * math.pi / 365)
    feat["day_of_year_cos"] = np.cos(doy.values * 2 * math.pi / 365)

    # BLH (experiments B and D)
    if experiment in ("B", "D"):
        feat["boundary_layer_height_m"] = df["boundary_layer_height_m"].values

    # Reorder to canonical order
    feat = feat[feature_list]

    # Assert correctness
    assert list(feat.columns) == feature_list, (
        f"Feature mismatch for experiment {experiment}.\n"
        f"Expected: {feature_list}\nGot: {list(feat.columns)}"
    )
    return feat


def leakage_audit(feature_df: pd.DataFrame, target: pd.Series,
                  experiment: str = "BASE") -> dict:
    """
    Full leakage audit for D4.1 feature matrix.
    Returns dict; raises RuntimeError on failure.
    """
    results = {
        "experiment":                experiment,
        "forbidden_columns_present": [],
        "near_perfect_correlations": [],
        "target_values_in_features": [],
        "status":                    "PASS",
    }

    # Check 1: exact forbidden name match
    for col in feature_df.columns:
        if col.lower() in {f.lower() for f in FORBIDDEN_FEATURES}:
            results["forbidden_columns_present"].append(col)

    # Check 2: near-perfect correlation with target (r > 0.999)
    for col in feature_df.columns:
        try:
            r = feature_df[col].corr(target)
            if abs(r) > 0.999:
                results["near_perfect_correlations"].append(
                    {"feature": col, "r": float(r)}
                )
        except Exception:
            pass

    # Check 3: target values identical to a feature column (identity)
    target_vals = set(target.round(2).values[:200])
    for col in feature_df.select_dtypes(include="number").columns:
        col_vals = set(feature_df[col].round(2).values[:200])
        if target_vals == col_vals and len(target_vals) > 10:
            results["target_values_in_features"].append(col)

    if (results["forbidden_columns_present"] or
            results["near_perfect_correlations"] or
            results["target_values_in_features"]):
        results["status"] = "FAIL"
        raise RuntimeError(
            f"LEAKAGE DETECTED — D4.1 STOP.\n"
            f"{json.dumps(results, indent=2)}"
        )

    return results


def save_feature_metadata(output_dir: Path) -> None:
    """Save feature lists and audit spec for all experiments."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for exp, flist in EXPERIMENT_FEATURES.items():
        out = {
            "experiment":  exp,
            "features":    flist,
            "count":       len(flist),
            "has_blh":     "boundary_layer_height_m" in flist,
            "has_sh":      "specific_humidity_gkg" in flist,
            "has_dpd":     "dew_point_depression" in flist,
        }
        with open(output_dir / f"features_{exp}.json", "w") as f:
            json.dump(out, f, indent=2)
    log.info("Feature metadata saved to %s", output_dir)
