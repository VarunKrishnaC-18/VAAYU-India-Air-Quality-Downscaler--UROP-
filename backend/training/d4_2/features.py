"""
VAAYU D4.2 — Feature Engineering
=================================
Constructs the validated 23-feature matrix from authoritative meteorological
and spatio-temporal inputs. Zero target leakage.
"""
import math
import logging
from typing import List
import numpy as np
import pandas as pd

from backend.training.d4_2.config import FORBIDDEN_FEATURES

log = logging.getLogger(__name__)

FEATURE_NAMES = [
    "temp_2m_c", "humidity_pct", "dew_point_c", "wind_speed_kmh",
    "surface_pressure_hpa", "precipitation_mm", "cloud_cover_pct",
    "solar_radiation_wm2",
    "wind_dir_sin", "wind_dir_cos",
    "dew_point_depression",
    "latitude", "longitude",
    "hour", "day_of_week", "month", "day_of_year", "is_weekend", "season",
    "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos",
]

_METEO_RAW = [
    "temp_2m_c", "humidity_pct", "dew_point_c", "wind_speed_kmh",
    "surface_pressure_hpa", "precipitation_mm", "cloud_cover_pct",
    "solar_radiation_wm2",
]


def _india_season(month: pd.Series) -> pd.Series:
    """India meteorological seasons: 0=Winter(DJF), 1=Pre-monsoon(MAM), 2=Monsoon(JJAS), 3=Post-monsoon(ON)."""
    return pd.cut(
        month,
        bins=[0, 2, 5, 9, 11, 12],
        labels=[0, 1, 2, 3, 0],
        ordered=False,
    ).astype(int)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs the 23-feature matrix from D3 DataFrame.
    """
    ts = pd.to_datetime(df["timestamp_utc"], utc=True)
    feat = pd.DataFrame(index=df.index)

    # Meteorological pass-through
    for col in _METEO_RAW:
        feat[col] = df[col].values

    # Wind direction circular encoding
    wd_rad = df["wind_direction_deg"] * math.pi / 180.0
    feat["wind_dir_sin"] = np.sin(wd_rad)
    feat["wind_dir_cos"] = np.cos(wd_rad)

    # Dew point depression
    feat["dew_point_depression"] = df["temp_2m_c"].values - df["dew_point_c"].values

    # Spatial coordinates
    feat["latitude"]  = df["latitude"].values
    feat["longitude"] = df["longitude"].values

    # Temporal components
    hour  = ts.dt.hour
    dow   = ts.dt.dayofweek
    month = ts.dt.month
    doy   = ts.dt.dayofyear

    feat["hour"]        = hour.values
    feat["day_of_week"] = dow.values
    feat["month"]       = month.values
    feat["day_of_year"] = doy.values
    feat["is_weekend"]  = (dow >= 5).astype(int).values
    feat["season"]      = _india_season(month).values

    # Cyclical hour and day of year
    feat["hour_sin"]        = np.sin(hour.values * 2 * math.pi / 24)
    feat["hour_cos"]        = np.cos(hour.values * 2 * math.pi / 24)
    feat["day_of_year_sin"] = np.sin(doy.values * 2 * math.pi / 365)
    feat["day_of_year_cos"] = np.cos(doy.values * 2 * math.pi / 365)

    feat = feat[FEATURE_NAMES]
    assert list(feat.columns) == FEATURE_NAMES
    return feat
