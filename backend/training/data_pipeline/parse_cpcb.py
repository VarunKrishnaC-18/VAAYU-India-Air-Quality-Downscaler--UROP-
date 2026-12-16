"""
VAAYU D3 – CPCB PM2.5 Parser
parse_cpcb.py – Parse raw CPCB CSV files → cleaned station-level DataFrame

Rules:
  • PM2.5 column detected as 'PM2.5 (µg/m³)' or any case variant
  • Timestamps treated as Asia/Kolkata and converted to UTC
  • No imputation – NaN remains NaN
  • Physical range check: 0 < pm25 ≤ 1000 µg/m³ (does NOT drop extreme highs)
  • Sentinel values (e.g., -999, 0 exactly) flagged but not automatically dropped
"""

import logging
import re
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import pytz

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")

# Expected column names (primary and fallbacks)
PM25_PATTERNS = [
    r"pm[\s\.\-_]?2[\s\.\-_]?\.?5\s*\(.*\)",  # PM2.5 (µg/m³) and variants
    r"pm[\s\.\-_]?2[\s\.\-_]?\.?5",
]
TIMESTAMP_PATTERNS = [
    "timestamp",
    "time",
    "date",
    "datetime",
]

EXPECTED_HOURS = {
    "2023": 8760,
    "2024": 8784,
}

# Physical PM2.5 bounds (µg/m³)
PM25_MIN = 0.0     # strictly positive required
PM25_MAX = 1000.0  # implausibly high but not impossible in extreme events


def _detect_pm25_column(df: pd.DataFrame) -> str:
    """
    Detect the PM2.5 column in a DataFrame.
    Tries exact match then regex fallbacks.
    Raises ValueError if not found.
    """
    cols_lower = {c.lower().strip(): c for c in df.columns}

    # Try exact canonical name first
    for col in df.columns:
        if col.strip() == "PM2.5 (µg/m³)":
            return col

    # Try case-insensitive canonical
    for key, orig in cols_lower.items():
        if "pm2.5" in key and "µg" in key:
            return orig
        if "pm2.5" in key and "ug" in key:
            return orig

    # Regex fallback
    for pattern in PM25_PATTERNS:
        rx = re.compile(pattern, re.IGNORECASE)
        for col in df.columns:
            if rx.search(col.strip()):
                return col

    raise ValueError(
        f"Could not identify PM2.5 column. Available columns: {list(df.columns)}"
    )


def _detect_timestamp_column(df: pd.DataFrame) -> str:
    """Detect the timestamp/datetime column."""
    for col in df.columns:
        if col.lower().strip() in TIMESTAMP_PATTERNS:
            return col
    # Fallback: first column
    logger.warning(f"Could not detect timestamp column; using first column: {df.columns[0]}")
    return df.columns[0]


def parse_cpcb_csv(
    filepath: Path,
    station_id: str,
    station_name: str,
    operator: str,
    cpcb_state: str,
    cpcb_city: str,
    canonical_city: str,
    year: str,
) -> Tuple[pd.DataFrame, dict]:
    """
    Parse one CPCB raw CSV file.

    Returns:
        df: DataFrame with columns [station_id, station_name, operator, state, city,
            canonical_city, timestamp_ist, timestamp_utc, pm25, source_file, source_year]
        qc: dict with quality-control statistics
    """
    logger.info(f"  Parsing: {filepath.name}")

    # ── Read CSV ─────────────────────────────────────────────────────────────
    try:
        df_raw = pd.read_csv(
            filepath,
            encoding="utf-8",
            encoding_errors="replace",
            low_memory=False,
        )
    except Exception as exc:
        raise IOError(f"Failed to read {filepath}: {exc}") from exc

    # Drop completely empty rows
    df_raw.dropna(how="all", inplace=True)
    df_raw.columns = [c.strip() for c in df_raw.columns]

    # ── Detect columns ────────────────────────────────────────────────────────
    ts_col  = _detect_timestamp_column(df_raw)
    pm25_col = _detect_pm25_column(df_raw)

    logger.info(f"    Timestamp column: '{ts_col}'")
    logger.info(f"    PM2.5 column:     '{pm25_col}'")

    # ── Parse timestamps ──────────────────────────────────────────────────────
    # CPCB timestamps are in Asia/Kolkata (IST = UTC+5:30)
    try:
        ts_series = pd.to_datetime(df_raw[ts_col], errors="coerce")
    except Exception as exc:
        raise ValueError(f"Timestamp parsing failed: {exc}") from exc

    n_unparseable = ts_series.isna().sum()
    if n_unparseable > 0:
        logger.warning(f"    {n_unparseable} unparseable timestamps → dropped")

    # Build output DataFrame with only valid timestamps
    df = pd.DataFrame()
    df["timestamp_ist_naive"] = ts_series
    df["pm25_raw"]             = df_raw[pm25_col].values
    df = df.dropna(subset=["timestamp_ist_naive"])

    # Localise to IST then convert to UTC
    df["timestamp_ist"] = df["timestamp_ist_naive"].dt.tz_localize(IST, ambiguous="NaT", nonexistent="NaT")
    df["timestamp_utc"] = df["timestamp_ist"].dt.tz_convert(pytz.utc)
    df.drop(columns=["timestamp_ist_naive"], inplace=True)

    # Remove rows where timezone conversion failed (e.g., DST gaps – rare in India)
    n_tz_fail = df["timestamp_ist"].isna().sum()
    if n_tz_fail > 0:
        logger.warning(f"    {n_tz_fail} rows lost to timezone conversion")
    df = df.dropna(subset=["timestamp_ist", "timestamp_utc"])

    # ── Parse PM2.5 values ────────────────────────────────────────────────────
    df["pm25"] = pd.to_numeric(df["pm25_raw"], errors="coerce")
    df.drop(columns=["pm25_raw"], inplace=True)

    # ── Quality control ───────────────────────────────────────────────────────
    n_total     = len(df)
    n_null      = df["pm25"].isna().sum()
    n_negative  = (df["pm25"] < PM25_MIN).sum()
    n_zero      = (df["pm25"] == 0.0).sum()
    n_above_max = (df["pm25"] > PM25_MAX).sum()
    n_valid     = ((df["pm25"] > PM25_MIN) & (df["pm25"] <= PM25_MAX)).sum()

    expected_hrs = EXPECTED_HOURS.get(year, 8760)

    # Flag out-of-range values (do NOT drop extreme highs automatically)
    df["pm25_qc_flag"] = "valid"
    df.loc[df["pm25"] < PM25_MIN,  "pm25_qc_flag"] = "negative"
    df.loc[df["pm25"] == 0.0,      "pm25_qc_flag"] = "zero"
    df.loc[df["pm25"] > PM25_MAX,  "pm25_qc_flag"] = "above_max"
    df.loc[df["pm25"].isna(),      "pm25_qc_flag"] = "missing"

    # For the actual pm25 column used downstream, set non-valid to NaN
    # (negative, zero, above_max are set to NaN in the authoritative column)
    df["pm25"] = df["pm25"].where(
        (df["pm25"] > PM25_MIN) & (df["pm25"] <= PM25_MAX),
        other=float("nan")
    )

    # Deduplicate timestamps (keep first occurrence; log conflicts)
    n_dups = df.duplicated(subset=["timestamp_ist"]).sum()
    if n_dups > 0:
        logger.warning(f"    {n_dups} duplicate timestamps detected → keeping first")
        df = df.drop_duplicates(subset=["timestamp_ist"], keep="first")

    # ── Add metadata columns ──────────────────────────────────────────────────
    df["station_id"]    = station_id
    df["station_name"]  = station_name
    df["operator"]      = operator
    df["state"]         = cpcb_state
    df["city"]          = cpcb_city
    df["canonical_city"] = canonical_city
    df["source_file"]   = filepath.name
    df["source_year"]   = year

    # Sort by timestamp
    df.sort_values("timestamp_utc", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ── QC Summary ────────────────────────────────────────────────────────────
    n_unique_ts = df["timestamp_ist"].nunique()
    pm25_valid  = df["pm25"].dropna()

    qc = {
        "station_id":           station_id,
        "station_name":         station_name,
        "canonical_city":       canonical_city,
        "year":                 year,
        "source_file":          filepath.name,
        "expected_hours":       expected_hrs,
        "observed_rows":        n_total,
        "unique_timestamps":    n_unique_ts,
        "duplicate_timestamps": n_dups,
        "missing_timestamps":   expected_hrs - n_unique_ts if n_unique_ts <= expected_hrs else 0,
        "valid_pm25":           int(pm25_valid.count()),
        "missing_pm25":         int(df["pm25"].isna().sum()),
        "negative_pm25":        int(n_negative),
        "zero_pm25":            int(n_zero),
        "above_max_pm25":       int(n_above_max),
        "pm25_coverage":        round(pm25_valid.count() / expected_hrs, 4),
        "pm25_min":             round(float(pm25_valid.min()), 4) if len(pm25_valid) > 0 else None,
        "pm25_max":             round(float(pm25_valid.max()), 4) if len(pm25_valid) > 0 else None,
        "pm25_mean":            round(float(pm25_valid.mean()), 4) if len(pm25_valid) > 0 else None,
        "pm25_median":          round(float(pm25_valid.median()), 4) if len(pm25_valid) > 0 else None,
        "pm25_std":             round(float(pm25_valid.std()), 4) if len(pm25_valid) > 0 else None,
    }

    coverage_pct = qc["pm25_coverage"] * 100
    logger.info(f"    ✓ Rows: {n_total:,} | Valid PM2.5: {qc['valid_pm25']:,} ({coverage_pct:.1f}%) | Dups: {n_dups}")

    return df, qc
