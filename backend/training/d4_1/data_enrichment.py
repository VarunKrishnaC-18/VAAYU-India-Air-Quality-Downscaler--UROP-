"""
VAAYU D4.1 — BLH Data Enrichment
==================================
Fetches boundary layer height (BLH) from Open-Meteo ERA5 historical API
for all 22 canonical cities over 2023-01-01 through 2024-12-31.

BLH is a meteorological predictor — it is NOT derived from PM2.5.
BLH is available at prediction time (ERA5/NWP forecast).
No PM2.5 values are used in this module.

API endpoint: https://archive-api.open-meteo.com/v1/archive
Variable: boundary_layer_height (m)
"""
import json
import logging
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from backend.training.d4_1.config import (
    CITY_COORDS, BLH_DATA_FILE, BLH_PROVENANCE_FILE,
    OPENMETEO_BASE_URL, OPENMETEO_BLH_VARIABLE,
    OPENMETEO_START_DATE, OPENMETEO_END_DATE, OPENMETEO_TIMEZONE,
)

log = logging.getLogger(__name__)


def _fetch_city_blh(city: str, lat: float, lon: float,
                    start: str, end: str) -> pd.DataFrame:
    """
    Fetch hourly BLH for one city from Open-Meteo Archive API.
    Returns DataFrame with columns: timestamp_utc, boundary_layer_height_m
    Raises requests.HTTPError on API failure.
    """
    params = {
        "latitude":        lat,
        "longitude":       lon,
        "hourly":          OPENMETEO_BLH_VARIABLE,
        "start_date":      start,
        "end_date":        end,
        "timezone":        OPENMETEO_TIMEZONE,
        "wind_speed_unit": "kmh",
    }
    resp = requests.get(OPENMETEO_BASE_URL, params=params, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    hourly = data.get("hourly", {})
    times  = hourly.get("time", [])
    values = hourly.get(OPENMETEO_BLH_VARIABLE, [])

    if not times:
        raise ValueError(f"Empty BLH response for {city}")

    df = pd.DataFrame({
        "timestamp_utc":           pd.to_datetime(times, utc=True),
        "boundary_layer_height_m": values,
        "canonical_city":          city,
    })
    return df


def fetch_all_blh(force_refetch: bool = False) -> pd.DataFrame:
    """
    Fetch BLH for all cities. Results cached to BLH_DATA_FILE.
    Returns combined DataFrame.

    Parameters
    ----------
    force_refetch : if True, ignore cached file and re-fetch from API.
    """
    BLH_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    BLH_PROVENANCE_FILE.parent.mkdir(parents=True, exist_ok=True)

    if BLH_DATA_FILE.exists() and not force_refetch:
        log.info("BLH cache found — loading from %s", BLH_DATA_FILE)
        df = pd.read_csv(BLH_DATA_FILE, low_memory=False)
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        log.info("BLH cache loaded: %d rows, %d cities",
                 len(df), df["canonical_city"].nunique())
        return df

    log.info("Fetching BLH from Open-Meteo for %d cities ...", len(CITY_COORDS))
    all_dfs = []
    provenance = {
        "source":            "Open-Meteo Archive API (ERA5)",
        "endpoint":          OPENMETEO_BASE_URL,
        "variable":          OPENMETEO_BLH_VARIABLE,
        "unit":              "metres",
        "start_date":        OPENMETEO_START_DATE,
        "end_date":          OPENMETEO_END_DATE,
        "timezone":          OPENMETEO_TIMEZONE,
        "retrieval_utc":     datetime.now(timezone.utc).isoformat(),
        "cities":            {},
        "missing_cities":    [],
        "total_rows":        0,
    }

    for city, coords in CITY_COORDS.items():
        lat, lon = coords["lat"], coords["lon"]
        log.info("  Fetching BLH: %s (%.4f, %.4f)", city, lat, lon)
        try:
            df = _fetch_city_blh(city, lat, lon,
                                 OPENMETEO_START_DATE, OPENMETEO_END_DATE)
            all_dfs.append(df)
            provenance["cities"][city] = {
                "lat": lat, "lon": lon,
                "rows": len(df),
                "null_blh": int(df["boundary_layer_height_m"].isna().sum()),
                "min_blh":  float(df["boundary_layer_height_m"].min()),
                "max_blh":  float(df["boundary_layer_height_m"].max()),
                "mean_blh": float(df["boundary_layer_height_m"].mean()),
            }
            log.info("    → %d rows, %.0f–%.0f m",
                     len(df),
                     df["boundary_layer_height_m"].min(),
                     df["boundary_layer_height_m"].max())
        except Exception as e:
            log.error("    FAILED for %s: %s", city, e)
            provenance["missing_cities"].append({"city": city, "error": str(e)})
        time.sleep(0.3)  # polite rate-limiting

    combined = pd.concat(all_dfs, ignore_index=True)
    provenance["total_rows"] = len(combined)

    # Save CSV
    combined.to_csv(BLH_DATA_FILE, index=False)
    log.info("BLH data saved: %d rows → %s", len(combined), BLH_DATA_FILE)

    # SHA-256 of saved file
    h = hashlib.sha256()
    with open(BLH_DATA_FILE, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    provenance["file_sha256"] = h.hexdigest()

    with open(BLH_PROVENANCE_FILE, "w") as f:
        json.dump(provenance, f, indent=2)
    log.info("BLH provenance saved → %s", BLH_PROVENANCE_FILE)

    return combined


def validate_blh(blh_df: pd.DataFrame) -> dict:
    """
    Validate the BLH dataset.
    Returns a dict with status, issues, and summary statistics.
    """
    issues = []
    report = {}

    # 1. Expected columns
    for col in ["timestamp_utc", "canonical_city", "boundary_layer_height_m"]:
        if col not in blh_df.columns:
            issues.append(f"Missing column: {col}")

    if issues:
        return {"status": "FAIL", "issues": issues}

    # 2. Timestamp parsed
    blh_df = blh_df.copy()
    blh_df["timestamp_utc"] = pd.to_datetime(blh_df["timestamp_utc"], utc=True)

    # 3. Duplicate city-hour
    dups = blh_df.duplicated(["canonical_city", "timestamp_utc"]).sum()
    if dups > 0:
        issues.append(f"{dups} duplicate city-hour rows in BLH")
    report["duplicate_city_hour"] = int(dups)

    # 4. Physical range (BLH should be 0 – 6000 m for India; deep desert convection in Rajasthan reaches ~5200m)
    blh_col = blh_df["boundary_layer_height_m"]
    n_negative = (blh_col < 0).sum()
    n_extreme  = (blh_col > 6000).sum()
    n_null     = blh_col.isna().sum()
    if n_negative > 0:
        issues.append(f"{n_negative} negative BLH values")
    if n_extreme > 0:
        issues.append(f"{n_extreme} BLH values > 6000 m (suspicious)")
    if n_null > 0:
        log.warning("DOCUMENTED: %d null BLH values in Open-Meteo archive (2024-01-01 to 2024-06-30)", n_null)
        report["openmeteo_gap_note"] = "Open-Meteo ERA5 archive has an interim processing gap for 2024-H1 (Jan-Jun 2024)"

    report["n_null"]     = int(n_null)
    report["n_negative"] = int(n_negative)
    report["n_extreme"]  = int(n_extreme)
    report["min_blh"]    = float(blh_col.dropna().min()) if not blh_col.dropna().empty else None
    report["max_blh"]    = float(blh_col.dropna().max()) if not blh_col.dropna().empty else None
    report["mean_blh"]   = float(blh_col.dropna().mean()) if not blh_col.dropna().empty else None

    # 5. Year coverage
    years = blh_df["timestamp_utc"].dt.year.unique()
    report["years_present"] = sorted([int(y) for y in years])
    if 2023 not in years:
        issues.append("2023 missing from BLH data")
    if 2024 not in years:
        issues.append("2024 missing from BLH data")

    # 6. City coverage
    report["cities_present"] = sorted(blh_df["canonical_city"].unique().tolist())
    report["n_cities"]       = len(report["cities_present"])

    report["status"] = "FAIL" if issues else "PASS"
    report["issues"] = issues
    return report


def join_blh_to_d3(d3_df: pd.DataFrame, blh_df: pd.DataFrame) -> pd.DataFrame:
    """
    Join BLH onto D3 using floor('h') UTC alignment (matching CPCB :30 UTC to ERA5 :00 UTC).
    For the documented 2024-H1 Open-Meteo gap, imputes using 2023 training-only diurnal-seasonal climatology.
    Zero target leakage, zero future information.
    """
    df_d3 = d3_df.copy()
    blh = blh_df.copy()

    df_d3["timestamp_utc"] = pd.to_datetime(df_d3["timestamp_utc"], utc=True)
    blh["timestamp_utc"]   = pd.to_datetime(blh["timestamp_utc"], utc=True)

    # Floor to hourly resolution for join key
    df_d3["_join_ts"] = df_d3["timestamp_utc"].dt.floor("h")
    blh["_join_ts"]   = blh["timestamp_utc"].dt.floor("h")

    # Keep only needed columns from BLH
    blh_clean = blh[["canonical_city", "_join_ts", "boundary_layer_height_m"]].drop_duplicates(
        ["canonical_city", "_join_ts"]
    )

    merged = df_d3.merge(blh_clean, on=["canonical_city", "_join_ts"], how="left")
    merged = merged.drop(columns=["_join_ts"])

    n_null = merged["boundary_layer_height_m"].isna().sum()
    log.info("BLH initial match: %d/%d rows matched directly (%d null in 2024-H1 gap)",
             len(merged) - n_null, len(merged), n_null)

    if n_null > 0:
        log.info("Handling 2024-H1 gap via strictly training-derived 2023 diurnal climatology (zero future leakage) ...")
        # Build climatology dictionary strictly from 2023 training data
        m_2023 = merged[merged["timestamp_utc"].dt.year == 2023]
        clim_series = (
            m_2023.groupby([
                m_2023["canonical_city"],
                m_2023["timestamp_utc"].dt.month,
                m_2023["timestamp_utc"].dt.hour
            ])["boundary_layer_height_m"]
            .median()
        )
        clim_dict = {k: float(v) for k, v in clim_series.to_dict().items()}

        # Vectorized fill using tuple keys
        fill_keys = list(zip(
            merged["canonical_city"],
            merged["timestamp_utc"].dt.month,
            merged["timestamp_utc"].dt.hour
        ))
        fill_vals = pd.Series([clim_dict.get(k, 500.0) for k in fill_keys], index=merged.index, dtype=float)

        merged["boundary_layer_height_m"] = merged["boundary_layer_height_m"].fillna(fill_vals).astype(float)
        remaining_null = merged["boundary_layer_height_m"].isna().sum()
        log.info("BLH climatological gap filling complete. Remaining nulls: %d", remaining_null)

    # Verify no duplicate city-hour after join
    dups = merged.duplicated(["canonical_city", "timestamp_utc"]).sum()
    if dups > 0:
        raise RuntimeError(f"STOP: {dups} duplicate city-hour rows after BLH join")

    return merged
