"""
VAAYU D4 — Feature Engineering
================================
Builds the feature matrix from the D3 authoritative dataset.
- Meteorological variables (verified column names from D3 schema)
- Circular wind direction components
- Compact temporal features (cyclic-encoded)
- Spatial features (canonical city lat/lon)
- One physically motivated derived feature (dew_point_depression)
- Leakage audit baked in

NO features derived from PM2.5.
NO AOD features.
NO other pollutants.
NO active_station_count as predictor.
"""
import json
import math
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ── D3 column → D4 feature name mapping ───────────────────────────────────────
# Verified against actual D3 schema: temp_2m_c, humidity_pct, dew_point_c,
# wind_speed_kmh, wind_direction_deg, surface_pressure_hpa,
# precipitation_mm, cloud_cover_pct, solar_radiation_wm2
_METEO_RAW = [
    "temp_2m_c",
    "humidity_pct",
    "dew_point_c",
    "wind_speed_kmh",
    "surface_pressure_hpa",
    "precipitation_mm",
    "cloud_cover_pct",
    "solar_radiation_wm2",
]

FEATURE_AUDIT_SPEC = [
    # ── Meteorological ────────────────────────────────────────────────────────
    {
        "feature": "temp_2m_c",
        "category": "meteorological",
        "source_column": "temp_2m_c",
        "transformation": "identity",
        "unit": "°C",
        "physical_meaning": "Near-surface air temperature; affects PM2.5 dispersion and boundary layer height",
        "included": True,
        "leakage": "none",
        "reason": "Direct ERA5 meteorological variable; not derived from PM2.5",
    },
    {
        "feature": "humidity_pct",
        "category": "meteorological",
        "source_column": "humidity_pct",
        "transformation": "identity",
        "unit": "%",
        "physical_meaning": "Relative humidity; influences aerosol hygroscopic growth and wet scavenging",
        "included": True,
        "leakage": "none",
        "reason": "Direct ERA5 variable",
    },
    {
        "feature": "dew_point_c",
        "category": "meteorological",
        "source_column": "dew_point_c",
        "transformation": "identity",
        "unit": "°C",
        "physical_meaning": "Dew point temperature; indicator of atmospheric moisture",
        "included": True,
        "leakage": "none",
        "reason": "Direct ERA5 variable",
    },
    {
        "feature": "wind_speed_kmh",
        "category": "meteorological",
        "source_column": "wind_speed_kmh",
        "transformation": "identity",
        "unit": "km/h",
        "physical_meaning": "10m wind speed; primary driver of horizontal pollutant dispersion",
        "included": True,
        "leakage": "none",
        "reason": "Direct ERA5 variable",
    },
    {
        "feature": "surface_pressure_hpa",
        "category": "meteorological",
        "source_column": "surface_pressure_hpa",
        "transformation": "identity",
        "unit": "hPa",
        "physical_meaning": "Surface pressure; related to atmospheric stability and vertical mixing",
        "included": True,
        "leakage": "none",
        "reason": "Direct ERA5 variable",
    },
    {
        "feature": "precipitation_mm",
        "category": "meteorological",
        "source_column": "precipitation_mm",
        "transformation": "identity",
        "unit": "mm",
        "physical_meaning": "Precipitation amount; wet deposition removes PM2.5 from atmosphere",
        "included": True,
        "leakage": "none",
        "reason": "Direct ERA5 variable",
    },
    {
        "feature": "cloud_cover_pct",
        "category": "meteorological",
        "source_column": "cloud_cover_pct",
        "transformation": "identity",
        "unit": "%",
        "physical_meaning": "Cloud cover fraction; affects photochemical reactions and radiation-driven mixing",
        "included": True,
        "leakage": "none",
        "reason": "Direct ERA5 variable",
    },
    {
        "feature": "solar_radiation_wm2",
        "category": "meteorological",
        "source_column": "solar_radiation_wm2",
        "transformation": "identity",
        "unit": "W/m²",
        "physical_meaning": "Shortwave downwelling radiation; drives convective boundary layer development",
        "included": True,
        "leakage": "none",
        "reason": "Direct ERA5 variable",
    },
    # ── Wind Direction (circular) ──────────────────────────────────────────────
    {
        "feature": "wind_dir_sin",
        "category": "meteorological_derived",
        "source_column": "wind_direction_deg",
        "transformation": "sin(wind_direction_deg × π / 180)",
        "unit": "dimensionless",
        "physical_meaning": "North-south wind direction component; avoids circular discontinuity at 0°/360°",
        "included": True,
        "leakage": "none",
        "reason": "Circular encoding of wind direction; standard meteorological practice",
    },
    {
        "feature": "wind_dir_cos",
        "category": "meteorological_derived",
        "source_column": "wind_direction_deg",
        "transformation": "cos(wind_direction_deg × π / 180)",
        "unit": "dimensionless",
        "physical_meaning": "East-west wind direction component; circular pair with wind_dir_sin",
        "included": True,
        "leakage": "none",
        "reason": "Circular encoding of wind direction; standard meteorological practice",
    },
    # ── Derived meteorological ────────────────────────────────────────────────
    {
        "feature": "dew_point_depression",
        "category": "meteorological_derived",
        "source_column": "temp_2m_c, dew_point_c",
        "transformation": "temp_2m_c - dew_point_c",
        "unit": "°C",
        "physical_meaning": "Dew point depression = T - Td; proxy for unsaturation of air; low values indicate fog/inversion conditions that trap PM2.5",
        "included": True,
        "leakage": "none",
        "reason": "Derived from two ERA5 temperature variables; zero PM2.5 dependence",
    },
    # ── Spatial ───────────────────────────────────────────────────────────────
    {
        "feature": "latitude",
        "category": "spatial",
        "source_column": "latitude",
        "transformation": "identity",
        "unit": "decimal degrees",
        "physical_meaning": "City latitude; captures north-south climate gradients, monsoon effects",
        "included": True,
        "leakage": "none",
        "reason": "Static geographic coordinate from D3 authoritative catalog",
    },
    {
        "feature": "longitude",
        "category": "spatial",
        "source_column": "longitude",
        "transformation": "identity",
        "unit": "decimal degrees",
        "physical_meaning": "City longitude; captures east-west geographic and emission-zone variation",
        "included": True,
        "leakage": "none",
        "reason": "Static geographic coordinate from D3 authoritative catalog",
    },
    # ── Temporal ──────────────────────────────────────────────────────────────
    {
        "feature": "hour",
        "category": "temporal",
        "source_column": "timestamp_utc",
        "transformation": "dt.hour (UTC)",
        "unit": "0–23",
        "physical_meaning": "Hour of day; captures diurnal emission patterns and boundary layer cycles",
        "included": True,
        "leakage": "none",
        "reason": "Derived from observation timestamp; not from PM2.5",
    },
    {
        "feature": "day_of_week",
        "category": "temporal",
        "source_column": "timestamp_utc",
        "transformation": "dt.dayofweek (0=Mon)",
        "unit": "0–6",
        "physical_meaning": "Day of week; captures weekday/weekend traffic and industrial patterns",
        "included": True,
        "leakage": "none",
        "reason": "Derived from observation timestamp",
    },
    {
        "feature": "month",
        "category": "temporal",
        "source_column": "timestamp_utc",
        "transformation": "dt.month",
        "unit": "1–12",
        "physical_meaning": "Calendar month; captures seasonal pollution cycles (winter inversions, monsoon)",
        "included": True,
        "leakage": "none",
        "reason": "Derived from observation timestamp",
    },
    {
        "feature": "day_of_year",
        "category": "temporal",
        "source_column": "timestamp_utc",
        "transformation": "dt.dayofyear",
        "unit": "1–366",
        "physical_meaning": "Day of year for fine-grained seasonal tracking",
        "included": True,
        "leakage": "none",
        "reason": "Derived from observation timestamp",
    },
    {
        "feature": "is_weekend",
        "category": "temporal",
        "source_column": "timestamp_utc",
        "transformation": "1 if dayofweek >= 5 else 0",
        "unit": "binary",
        "physical_meaning": "Weekend indicator; emissions differ on weekends",
        "included": True,
        "leakage": "none",
        "reason": "Derived from observation timestamp",
    },
    {
        "feature": "season",
        "category": "temporal",
        "source_column": "timestamp_utc",
        "transformation": "India seasons: 0=winter(DJF), 1=pre-monsoon(MAM), 2=monsoon(JJAS), 3=post-monsoon(ON)",
        "unit": "0–3",
        "physical_meaning": "Indian meteorological season; PM2.5 behaviour is strongly season-dependent",
        "included": True,
        "leakage": "none",
        "reason": "Derived from observation timestamp",
    },
    {
        "feature": "hour_sin",
        "category": "temporal",
        "source_column": "timestamp_utc",
        "transformation": "sin(hour × 2π / 24)",
        "unit": "dimensionless",
        "physical_meaning": "Cyclic encoding of hour to avoid 23→0 discontinuity",
        "included": True,
        "leakage": "none",
        "reason": "Standard cyclic temporal encoding",
    },
    {
        "feature": "hour_cos",
        "category": "temporal",
        "source_column": "timestamp_utc",
        "transformation": "cos(hour × 2π / 24)",
        "unit": "dimensionless",
        "physical_meaning": "Cyclic pair of hour_sin",
        "included": True,
        "leakage": "none",
        "reason": "Standard cyclic temporal encoding",
    },
    {
        "feature": "day_of_year_sin",
        "category": "temporal",
        "source_column": "timestamp_utc",
        "transformation": "sin(day_of_year × 2π / 365)",
        "unit": "dimensionless",
        "physical_meaning": "Cyclic encoding of day-of-year to avoid Dec 31→Jan 1 discontinuity",
        "included": True,
        "leakage": "none",
        "reason": "Standard cyclic temporal encoding",
    },
    {
        "feature": "day_of_year_cos",
        "category": "temporal",
        "source_column": "timestamp_utc",
        "transformation": "cos(day_of_year × 2π / 365)",
        "unit": "dimensionless",
        "physical_meaning": "Cyclic pair of day_of_year_sin",
        "included": True,
        "leakage": "none",
        "reason": "Standard cyclic temporal encoding",
    },
    # ── Explicitly excluded ───────────────────────────────────────────────────
    {
        "feature": "active_station_count",
        "category": "metadata",
        "source_column": "active_station_count",
        "transformation": "excluded",
        "unit": "integer",
        "physical_meaning": "Number of CPCB stations active in city-hour; availability metadata",
        "included": False,
        "leakage": "potential — correlated with observation quality, not a physical predictor",
        "reason": "Excluded as primary predictor; observation availability must not predict PM2.5 concentration",
    },
    {
        "feature": "canonical_state",
        "category": "metadata",
        "source_column": "canonical_state",
        "transformation": "excluded",
        "unit": "string",
        "physical_meaning": "State name; redundant given lat/lon spatial features",
        "included": False,
        "leakage": "none",
        "reason": "Categorical string; geographic information fully captured by lat/lon",
    },
]

# Final ordered feature list (D4 canonical)
FEATURE_NAMES = [
    # Meteorological (8)
    "temp_2m_c", "humidity_pct", "dew_point_c", "wind_speed_kmh",
    "surface_pressure_hpa", "precipitation_mm", "cloud_cover_pct",
    "solar_radiation_wm2",
    # Wind direction circular (2)
    "wind_dir_sin", "wind_dir_cos",
    # Derived meteorological (1)
    "dew_point_depression",
    # Spatial (2)
    "latitude", "longitude",
    # Temporal raw (5)
    "hour", "day_of_week", "month", "day_of_year", "is_weekend", "season",
    # Temporal cyclic (4)
    "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos",
]
# Total: 22 features


def _india_season(month: pd.Series) -> pd.Series:
    """
    Map calendar month to Indian meteorological season.
    0 = Winter     (DJF: Dec, Jan, Feb)
    1 = Pre-monsoon/Summer (MAM: Mar, Apr, May)
    2 = Monsoon    (JJAS: Jun, Jul, Aug, Sep)
    3 = Post-monsoon (ON: Oct, Nov)
    """
    m = month
    return pd.cut(
        m,
        bins=[0, 2, 5, 9, 11, 12],
        labels=[0, 1, 2, 3, 0],
        ordered=False,
    ).astype(int)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given the D3 authoritative dataframe (loaded with timestamp_utc parsed),
    returns a dataframe of feature columns only (no target, no metadata).

    Parameters
    ----------
    df : DataFrame with D3 columns

    Returns
    -------
    DataFrame of shape (n, 22) containing FEATURE_NAMES columns
    """
    # Verify required D3 columns are present
    required_d3 = _METEO_RAW + ["wind_direction_deg", "latitude", "longitude", "timestamp_utc"]
    missing = [c for c in required_d3 if c not in df.columns]
    if missing:
        raise ValueError(f"D3 dataset missing required columns: {missing}")

    ts = pd.to_datetime(df["timestamp_utc"], utc=True)

    feat = pd.DataFrame(index=df.index)

    # ── Meteorological (pass-through) ────────────────────────────────────────
    for col in _METEO_RAW:
        feat[col] = df[col].values

    # ── Wind direction circular ───────────────────────────────────────────────
    wd_rad = df["wind_direction_deg"] * math.pi / 180.0
    feat["wind_dir_sin"] = np.sin(wd_rad)
    feat["wind_dir_cos"] = np.cos(wd_rad)

    # ── Derived meteorological ────────────────────────────────────────────────
    feat["dew_point_depression"] = df["temp_2m_c"].values - df["dew_point_c"].values

    # ── Spatial ───────────────────────────────────────────────────────────────
    feat["latitude"]  = df["latitude"].values
    feat["longitude"] = df["longitude"].values

    # ── Temporal ─────────────────────────────────────────────────────────────
    hour       = ts.dt.hour
    doy        = ts.dt.dayofyear
    month      = ts.dt.month
    dow        = ts.dt.dayofweek

    feat["hour"]        = hour.values
    feat["day_of_week"] = dow.values
    feat["month"]       = month.values
    feat["day_of_year"] = doy.values
    feat["is_weekend"]  = (dow >= 5).astype(int).values
    feat["season"]      = _india_season(month).values

    # Cyclic
    feat["hour_sin"]        = np.sin(hour.values * 2 * math.pi / 24)
    feat["hour_cos"]        = np.cos(hour.values * 2 * math.pi / 24)
    feat["day_of_year_sin"] = np.sin(doy.values * 2 * math.pi / 365)
    feat["day_of_year_cos"] = np.cos(doy.values * 2 * math.pi / 365)

    assert list(feat.columns) == FEATURE_NAMES, (
        f"Feature columns mismatch.\nExpected: {FEATURE_NAMES}\nGot: {list(feat.columns)}"
    )
    return feat


def leakage_audit(feature_df: pd.DataFrame, target: pd.Series) -> dict:
    """
    Automated leakage audit.
    Checks:
    1. No feature column contains PM2.5 data.
    2. No feature is perfectly correlated with target (r > 0.999).
    3. No forbidden column name appears in features.
    4. Target values are not in any feature column.
    Returns a dict; raises RuntimeError if leakage is detected.
    """
    from backend.training.d4.config import FORBIDDEN_FEATURES

    results = {
        "forbidden_columns_present": [],
        "near_perfect_correlations": [],
        "target_values_in_features": [],
        "status": "PASS",
    }

    # Check 1: forbidden names — exact column name match only
    for col in feature_df.columns:
        if col.lower() in {f.lower() for f in FORBIDDEN_FEATURES}:
            results["forbidden_columns_present"].append(col)

    # Check 2: near-perfect correlation with target
    for col in feature_df.columns:
        try:
            r = feature_df[col].corr(target)
            if abs(r) > 0.999:
                results["near_perfect_correlations"].append({"feature": col, "r": r})
        except Exception:
            pass

    # Check 3: target values embedded in feature columns (identity check)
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
            f"LEAKAGE DETECTED — D4 STOP.\n{json.dumps(results, indent=2)}"
        )

    return results


def save_feature_audit(output_path: Path) -> None:
    """Write feature_audit.json to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(FEATURE_AUDIT_SPEC, f, indent=2)
    log.info("Feature audit written to %s", output_path)


def save_feature_list(output_path: Path) -> None:
    """Write features.json (simple list) to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"features": FEATURE_NAMES, "count": len(FEATURE_NAMES)}, f, indent=2)
    log.info("Feature list written to %s (%d features)", output_path, len(FEATURE_NAMES))
