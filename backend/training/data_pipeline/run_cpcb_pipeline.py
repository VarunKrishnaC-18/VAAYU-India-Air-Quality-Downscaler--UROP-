"""
VAAYU D3 – CPCB Pipeline Orchestrator
run_cpcb_pipeline.py

Usage:
    python backend/training/data_pipeline/run_cpcb_pipeline.py --all
    python backend/training/data_pipeline/run_cpcb_pipeline.py --discover-only
    python backend/training/data_pipeline/run_cpcb_pipeline.py --download
    python backend/training/data_pipeline/run_cpcb_pipeline.py --build
    python backend/training/data_pipeline/run_cpcb_pipeline.py --validate
"""

import argparse
import csv
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import pytz

# ─── Project paths ────────────────────────────────────────────────────────────
REPO_ROOT    = Path(__file__).resolve().parents[3]
DATA_PIPE    = Path(__file__).resolve().parent
AUTH_DATA    = REPO_ROOT / "vaayu_ml" / "authoritative_data"
RAW_CPCB_DIR = AUTH_DATA / "cpcb_raw"
AUTH_DATA.mkdir(parents=True, exist_ok=True)
RAW_CPCB_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT))

# ─── Import pipeline modules ──────────────────────────────────────────────────
from backend.training.data_pipeline.fetch_cpcb import (
    CPCB_STATION_CATALOG,
    run_discovery_and_download,
    sha256_of_file,
)
from backend.training.data_pipeline.parse_cpcb import (
    EXPECTED_HOURS,
    parse_cpcb_csv,
)
from backend.training.data_pipeline.config import CANONICAL_CITIES

# ─── Completeness threshold ───────────────────────────────────────────────────
PM25_MIN_ANNUAL_COVERAGE = 0.75   # VAAYU methodology: ≥75% of expected hours

# ─── Output file paths ────────────────────────────────────────────────────────
OUT = {
    "station_catalog":    AUTH_DATA / "cpcb_station_catalog.csv",
    "provenance":         AUTH_DATA / "cpcb_provenance_manifest.json",
    "station_hourly":     AUTH_DATA / "cpcb_pm25_station_hourly.csv",
    "station_year_qual":  AUTH_DATA / "station_year_quality.csv",
    "city_hourly":        AUTH_DATA / "cpcb_pm25_city_hourly.csv",
    "city_coverage":      AUTH_DATA / "city_pm25_coverage.csv",
    "joined_dataset":     AUTH_DATA / "vaayu_authoritative_joined_dataset.csv",
    "data_dict":          AUTH_DATA / "DATA_DICTIONARY.md",
    "provenance_md":      AUTH_DATA / "CPCB_DATA_PROVENANCE.md",
    "coverage_report":    AUTH_DATA / "CPCB_CITY_COVERAGE_REPORT.md",
    "quality_report":     AUTH_DATA / "CPCB_FINAL_DATA_QUALITY_REPORT.md",
}

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(AUTH_DATA / "cpcb_pipeline.log", mode="a"),
    ],
)
log = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 2+4: Discovery + Download
# ═════════════════════════════════════════════════════════════════════════════

def phase_discover_and_download(dry_run: bool = False):
    log.info("\n" + "="*70)
    log.info("PHASE: Station Discovery + Download (2023 & 2024)")
    log.info("="*70)

    station_rows, dl_records = run_discovery_and_download(
        target_years=["2023", "2024"],
        dry_run=dry_run,
    )

    # ── Write station catalog CSV ─────────────────────────────────────────────
    if station_rows:
        fieldnames = [
            "canonical_city", "canonical_state", "cpcb_state", "cpcb_city",
            "station_id", "station_name", "operator",
            "latitude", "longitude", "available_2023", "available_2024",
            "all_years", "source",
        ]
        with open(OUT["station_catalog"], "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(station_rows)
        log.info(f"\n✓ Station catalog written: {OUT['station_catalog'].name} ({len(station_rows)} stations)")

    # ── Write provenance manifest ─────────────────────────────────────────────
    manifest = {
        "project": "VAAYU – D3 Authoritative PM2.5 Data Pipeline",
        "source": "CPCB CAAQMS Data Repository",
        "repository_url": "https://airquality.cpcb.gov.in/ccr/#/repository/data",
        "api_file_path_endpoint":   "https://airquality.cpcb.gov.in/caaqms-common/dataRepository/file-path",
        "api_download_endpoint":    "https://airquality.cpcb.gov.in/caaqms-common/dataRepository/download-excel-file",
        "retrieval_timestamp": datetime.now(timezone.utc).isoformat(),
        "period": "2023-01-01 to 2024-12-31",
        "frequency": "Hourly (1H)",
        "canonical_city_count": len(CANONICAL_CITIES),
        "stations_in_catalog": len(station_rows),
        "download_records": dl_records,
        "openaq_pm25_used": False,
        "kaggle_pm25_used": False,
        "aod_used": False,
        "pm25_imputation": "NONE",
    }
    with open(OUT["provenance"], "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)
    log.info(f"✓ Provenance manifest written: {OUT['provenance'].name}")

    # Summary
    successful = [r for r in dl_records if r["status"] in ("success", "skipped_existing")]
    failed     = [r for r in dl_records if r["status"] == "failed"]
    log.info(f"\n  Downloads: {len(successful)} successful, {len(failed)} failed")
    for r in failed:
        log.error(f"    FAILED: {r['station_id']} / {r['year']} → {r['error']}")

    return station_rows, dl_records


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 7-11: Parse + QC + Completeness
# ═════════════════════════════════════════════════════════════════════════════

def phase_parse_and_qc() -> pd.DataFrame:
    log.info("\n" + "="*70)
    log.info("PHASE: Parse + QC + Station-Year Completeness")
    log.info("="*70)

    # Build map of station_id → station metadata
    station_meta: Dict[str, Dict] = {}
    for city, stns in CPCB_STATION_CATALOG.items():
        for s in stns:
            station_meta[s["station_id"]] = {**s, "canonical_city": city}

    all_dfs:  List[pd.DataFrame] = []
    all_qc:   List[dict]         = []
    qual_rows: List[dict]        = []

    # Walk the raw download directory
    for csv_file in sorted(RAW_CPCB_DIR.rglob("*.csv")):
        # Infer station_id and year from path
        parts = csv_file.parts
        # Expected structure: .../cpcb_raw/<state>/<city>/<station_dir>/<year>/<file.csv>
        try:
            year_dir = csv_file.parent.name      # "2023" or "2024"
            stn_dir  = csv_file.parent.parent.name  # "site_293_AlandurBus..."
            station_id = "_".join(stn_dir.split("_")[:2])  # "site_293"
        except Exception:
            log.warning(f"  Cannot infer station/year from path: {csv_file}")
            continue

        if year_dir not in ("2023", "2024"):
            log.warning(f"  Skipping file outside 2023/2024: {csv_file.name}")
            continue

        meta = station_meta.get(station_id)
        if not meta:
            log.warning(f"  Station {station_id} not in catalog; skipping {csv_file.name}")
            continue

        try:
            df, qc = parse_cpcb_csv(
                filepath=csv_file,
                station_id=station_id,
                station_name=meta["station_name"],
                operator=meta.get("operator", "UNKNOWN"),
                cpcb_state=meta["cpcb_state"],
                cpcb_city=meta["cpcb_city"],
                canonical_city=meta["canonical_city"],
                year=year_dir,
            )
            all_dfs.append(df)
            all_qc.append(qc)
        except Exception as exc:
            log.error(f"  Parse FAILED {csv_file.name}: {exc}")
            continue

        # ── Station-year eligibility ──────────────────────────────────────────
        expected = EXPECTED_HOURS.get(year_dir, 8760)
        threshold = int(PM25_MIN_ANNUAL_COVERAGE * expected)
        passes    = qc["valid_pm25"] >= threshold
        qual_rows.append({
            "canonical_city":    meta["canonical_city"],
            "station_id":        station_id,
            "station_name":      meta["station_name"],
            "year":              year_dir,
            "expected_hours":    expected,
            "valid_pm25":        qc["valid_pm25"],
            "pm25_coverage":     qc["pm25_coverage"],
            "threshold_75pct":   threshold,
            "passes_75pct":      passes,
            "pm25_mean":         qc["pm25_mean"],
            "pm25_median":       qc["pm25_median"],
            "duplicate_ts":      qc["duplicate_timestamps"],
        })

    # ── Write station-hour parquet/csv ────────────────────────────────────────
    if not all_dfs:
        log.error("No CSVs parsed! Check download step.")
        return pd.DataFrame()

    station_df = pd.concat(all_dfs, ignore_index=True)

    # Select final output columns for station_hourly
    station_out_cols = [
        "canonical_city", "state", "city", "station_id", "station_name",
        "operator", "timestamp_ist", "timestamp_utc", "pm25",
        "source_file", "source_year",
    ]
    station_df[station_out_cols].to_csv(OUT["station_hourly"], index=False)
    log.info(f"\n✓ Station hourly written: {OUT['station_hourly'].name} ({len(station_df):,} rows)")

    # ── Write station-year quality ────────────────────────────────────────────
    qual_df = pd.DataFrame(qual_rows)
    qual_df.to_csv(OUT["station_year_qual"], index=False)
    log.info(f"✓ Station-year quality written: {OUT['station_year_qual'].name}")

    passing = qual_df[qual_df["passes_75pct"] == True]
    log.info(f"  Station-years passing 75% threshold: {len(passing)}/{len(qual_df)}")

    return station_df


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 12-13: City Aggregation
# ═════════════════════════════════════════════════════════════════════════════

def phase_city_aggregation(station_df: pd.DataFrame) -> pd.DataFrame:
    log.info("\n" + "="*70)
    log.info("PHASE: City Aggregation")
    log.info("="*70)

    if station_df.empty:
        log.error("Empty station DataFrame; skipping aggregation.")
        return pd.DataFrame()

    # Load station-year quality to restrict to eligible station-years
    qual_df = pd.read_csv(OUT["station_year_qual"])
    eligible = set(
        zip(qual_df[qual_df["passes_75pct"]==True]["station_id"],
            qual_df[qual_df["passes_75pct"]==True]["year"].astype(str))
    )
    log.info(f"  Eligible (station, year) pairs: {len(eligible)}")

    station_df["source_year"] = station_df["source_year"].astype(str)
    mask = station_df.apply(
        lambda r: (r["station_id"], r["source_year"]) in eligible, axis=1
    )
    eligible_df = station_df[mask].copy()
    log.info(f"  Rows from eligible stations: {len(eligible_df):,} (of {len(station_df):,})")

    # Only use observed valid PM2.5 (no imputation)
    eligible_df = eligible_df.dropna(subset=["pm25"])

    if eligible_df.empty:
        log.error("No valid PM2.5 after eligibility filter!")
        return pd.DataFrame()

    # Aggregate by canonical_city + timestamp_utc
    city_agg = (
        eligible_df
        .groupby(["canonical_city", "timestamp_utc"], as_index=False)
        .agg(
            pm25_city_mean=("pm25", "mean"),
            active_station_count=("station_id", "nunique"),
            state=("state", "first"),
            timestamp_ist=("timestamp_ist", "first"),
        )
    )
    city_agg["pm25_city_mean"] = city_agg["pm25_city_mean"].round(4)

    # Add canonical state
    city_state_map = {city: info["state"] for city, info in CANONICAL_CITIES.items()}
    city_agg["canonical_state"] = city_agg["canonical_city"].map(city_state_map)

    cols_out = [
        "canonical_city", "canonical_state", "timestamp_ist", "timestamp_utc",
        "pm25_city_mean", "active_station_count",
    ]
    city_agg = city_agg[cols_out].sort_values(["canonical_city", "timestamp_utc"])
    city_agg.to_csv(OUT["city_hourly"], index=False)
    log.info(f"✓ City hourly written: {OUT['city_hourly'].name} ({len(city_agg):,} rows)")

    # ── City coverage stats ────────────────────────────────────────────────────
    coverage_rows = []
    for city in sorted(CANONICAL_CITIES.keys()):
        cdf = city_agg[city_agg["canonical_city"] == city]
        for yr in ["2023", "2024"]:
            exp = EXPECTED_HOURS.get(yr, 8760)
            # Filter by year string in timestamp_ist
            ydf = cdf[cdf["timestamp_ist"].astype(str).str.startswith(yr)]
            valid_hrs = len(ydf)
            coverage_rows.append({
                "canonical_city": city,
                "year": yr,
                "expected_hours": exp,
                "valid_city_hours": valid_hrs,
                "pm25_coverage": round(valid_hrs / exp, 4),
                "min_active_stations": int(ydf["active_station_count"].min()) if valid_hrs > 0 else 0,
                "max_active_stations": int(ydf["active_station_count"].max()) if valid_hrs > 0 else 0,
                "median_active_stations": float(ydf["active_station_count"].median()) if valid_hrs > 0 else 0.0,
                "pm25_mean": round(float(ydf["pm25_city_mean"].mean()), 4) if valid_hrs > 0 else None,
                "status": "OK" if valid_hrs >= int(PM25_MIN_ANNUAL_COVERAGE * exp) else "INSUFFICIENT",
            })

    cov_df = pd.DataFrame(coverage_rows)
    cov_df.to_csv(OUT["city_coverage"], index=False)
    log.info(f"✓ City coverage written: {OUT['city_coverage'].name}")

    cities_ok  = cov_df.groupby("canonical_city")["status"].apply(lambda x: all(v=="OK" for v in x))
    n_ok = cities_ok.sum()
    log.info(f"  Cities with adequate PM2.5 in both years: {n_ok} / {len(CANONICAL_CITIES)}")

    return city_agg


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 15: Join with existing meteorology
# ═════════════════════════════════════════════════════════════════════════════

def phase_join_meteorology(city_agg: pd.DataFrame) -> pd.DataFrame:
    log.info("\n" + "="*70)
    log.info("PHASE: Join with Existing Authoritative Meteorology")
    log.info("="*70)

    # Locate authoritative meteorology
    meteo_candidates = sorted(AUTH_DATA.glob("authoritative_meteorology*.csv"))
    if not meteo_candidates:
        meteo_candidates = sorted(AUTH_DATA.glob("*.csv"))
        meteo_candidates = [f for f in meteo_candidates if "meteor" in f.name.lower()]

    if not meteo_candidates:
        log.error("No authoritative meteorology CSV found in vaayu_ml/authoritative_data/")
        return pd.DataFrame()

    meteo_path = meteo_candidates[-1]
    log.info(f"  Using meteorology: {meteo_path.name}")

    meteo = pd.read_csv(meteo_path, low_memory=False)
    log.info(f"  Meteorology rows: {len(meteo):,}, columns: {list(meteo.columns[:8])}…")

    # Standardise column names
    meteo.columns = [c.lower().strip().replace(" ", "_") for c in meteo.columns]

    # Detect city and timestamp columns in meteo
    city_col = next((c for c in meteo.columns if "city" in c), None)
    ts_col   = next((c for c in meteo.columns if "utc" in c or "timestamp" in c), None)
    if not city_col:
        city_col = next((c for c in meteo.columns if "canonical" not in c and "city" in c), None)

    if not city_col or not ts_col:
        log.error(f"Cannot find city/timestamp in meteo columns: {list(meteo.columns[:15])}")
        return pd.DataFrame()

    log.info(f"  Meteo city col: '{city_col}', timestamp col: '{ts_col}'")

    # Rename for join
    meteo = meteo.rename(columns={city_col: "canonical_city", ts_col: "timestamp_utc"})

    # Parse timestamps
    meteo["timestamp_utc"] = pd.to_datetime(meteo["timestamp_utc"], utc=True, errors="coerce")
    city_agg["timestamp_utc"] = pd.to_datetime(city_agg["timestamp_utc"], utc=True, errors="coerce")

    # Normalise city names to Title Case for safety
    meteo["canonical_city"] = meteo["canonical_city"].str.strip()
    city_agg["canonical_city"] = city_agg["canonical_city"].str.strip()

    # Verify no duplicate city-timestamp in meteo
    dup_meteo = meteo.duplicated(subset=["canonical_city", "timestamp_utc"]).sum()
    if dup_meteo > 0:
        log.warning(f"  {dup_meteo} duplicate city-timestamps in meteorology → deduplicating")
        meteo = meteo.drop_duplicates(subset=["canonical_city", "timestamp_utc"], keep="first")

    # CPCB timestamps are in Asia/Kolkata (IST = UTC+5:30) giving :30 UTC minutes.
    # ERA5 meteorology timestamps are at :00 UTC. Align via floor('h') join key.
    meteo["_join_ts"] = meteo["timestamp_utc"].dt.floor("h")
    city_agg["_join_ts"] = city_agg["timestamp_utc"].dt.floor("h")

    # Join
    joined = pd.merge(
        city_agg,
        meteo,
        left_on=["canonical_city", "_join_ts"],
        right_on=["canonical_city", "_join_ts"],
        how="inner",
        suffixes=("", "_meteo"),
    )
    joined.drop(columns=["_join_ts"], inplace=True)
    if "timestamp_utc_meteo" in joined.columns:
        joined.drop(columns=["timestamp_utc_meteo"], inplace=True)
    if "canonical_city_meteo" in joined.columns:
        joined.drop(columns=["canonical_city_meteo"], inplace=True)


    # Validate no AOD columns crept in
    aod_cols = [c for c in joined.columns if "aod" in c.lower()]
    if aod_cols:
        log.warning(f"  AOD columns detected in joined dataset – dropping: {aod_cols}")
        joined.drop(columns=aod_cols, inplace=True)

    # Rename pm25_city_mean to the target column name
    if "pm25_city_mean" in joined.columns:
        joined = joined.rename(columns={"pm25_city_mean": "pm25_city_mean"})

    joined.to_csv(OUT["joined_dataset"], index=False)
    log.info(f"✓ Joined dataset written: {OUT['joined_dataset'].name} ({len(joined):,} rows)")

    return joined


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 17: Data Dictionary
# ═════════════════════════════════════════════════════════════════════════════

def phase_write_data_dictionary(joined: pd.DataFrame):
    cols = list(joined.columns) if not joined.empty else []
    lines = [
        "# VAAYU D3 Authoritative Dataset – Data Dictionary\n",
        "**Dataset**: `vaayu_authoritative_joined_dataset.csv`\n",
        "**Source**: CPCB CAAQMS PM2.5 + Open-Meteo/ERA5-seamless meteorology\n",
        "**PM2.5 imputation**: NONE – only observed values\n",
        "**AOD**: EXCLUDED\n\n",
        "| Field | Meaning | Unit | Source | Timezone | Target/Predictor | Missing Handling |\n",
        "|-------|---------|------|--------|----------|-----------------|------------------|\n",
        "| canonical_city | VAAYU canonical city name | - | Config | - | Index | N/A |\n",
        "| canonical_state | VAAYU canonical state | - | Config | - | Index | N/A |\n",
        "| timestamp_ist | IST observation time | datetime | CPCB | Asia/Kolkata | Index | N/A |\n",
        "| timestamp_utc | UTC observation time | datetime | CPCB | UTC | Join key | N/A |\n",
        "| pm25_city_mean | City-level mean PM2.5 (arithmetic mean of eligible stations) | µg/m³ | CPCB CAAQMS | IST (stored as UTC) | **TARGET** | NaN = no observation |\n",
        "| active_station_count | Number of stations contributing to city mean | count | CPCB CAAQMS | - | Metadata | 0 if no valid stations |\n",
        "| temperature_2m | Air temperature at 2 m | °C | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |\n",
        "| relative_humidity_2m | Relative humidity at 2 m | % | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |\n",
        "| dew_point_2m | Dew point temperature at 2 m | °C | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |\n",
        "| wind_speed_10m | Wind speed at 10 m | km/h | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |\n",
        "| wind_direction_10m | Wind direction at 10 m | degrees | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |\n",
        "| surface_pressure | Surface pressure | hPa | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |\n",
        "| precipitation | Total precipitation | mm | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |\n",
        "| cloud_cover | Total cloud cover | % | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |\n",
        "| shortwave_radiation | Surface shortwave radiation | W/m² | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |\n",
        "\n## Notes\n",
        "- **AOD is excluded** from all columns per VAAYU D3 methodology.\n",
        "- **PM2.5 imputation is prohibited**. Rows with NaN pm25_city_mean are training gaps, not filled.\n",
        "- **Timestamp convention**: all join operations use UTC; IST timestamps preserved for audit.\n",
        "- **City aggregation rule**: arithmetic mean of valid (non-NaN) observed PM2.5 from eligible stations.\n",
        "- **Eligibility threshold**: station-year must have ≥75% of expected hourly observations with valid PM2.5.\n",
    ]
    OUT["data_dict"].write_text("".join(lines), encoding="utf-8")
    log.info(f"✓ Data dictionary written: {OUT['data_dict'].name}")


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 19: Quality Report
# ═════════════════════════════════════════════════════════════════════════════

def phase_write_quality_report(station_rows, dl_records, station_df, city_agg, joined):
    lines = [
        "# VAAYU D3 – CPCB Final Data Quality Report\n\n",
        f"**Generated**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}\n\n",
        "## 1. Source\nCPCB CAAQMS Data Repository\n\n",
        "## 2. Repository URL\nhttps://airquality.cpcb.gov.in/ccr/#/repository/data\n\n",
        "## 3. API Acquisition Method\n",
        "- file-path: `POST /caaqms-common/dataRepository/file-path` (no auth required)\n",
        "- download: `GET /caaqms-common/dataRepository/download-excel-file?file_name=<path>`\n",
        "- Station metadata API requires session auth → station IDs curated manually\n\n",
        "## 4. Retrieval Period\n2023-01-01 – 2024-12-31\n\n",
        "## 5. Frequency\nHourly (1H)\n\n",
    ]

    n_cities    = len(CANONICAL_CITIES)
    n_stations  = len(station_rows) if station_rows else "N/A"
    n_dl_ok     = sum(1 for r in dl_records if r.get("status") in ("success","skipped_existing"))
    n_dl_fail   = sum(1 for r in dl_records if r.get("status") == "failed")
    n_rows_stn  = len(station_df) if station_df is not None and not station_df.empty else "N/A"
    n_rows_city = len(city_agg)   if city_agg  is not None and not city_agg.empty  else "N/A"
    n_joined    = len(joined)     if joined    is not None and not joined.empty     else "N/A"

    lines += [
        f"## 6. Canonical Cities Attempted\n{n_cities} / 29\n\n",
        f"## 7. Stations Discovered\n{n_stations}\n\n",
        f"## 8. Station-Year Files Attempted\n{len(dl_records)}\n\n",
        f"## 9. Successful Downloads\n{n_dl_ok}\n\n",
        f"## 10. Failed Downloads\n{n_dl_fail}\n\n",
    ]

    if OUT["station_year_qual"].exists():
        qual_df = pd.read_csv(OUT["station_year_qual"])
        passing = qual_df[qual_df["passes_75pct"]==True]
        lines.append(f"## 11. Station-Year Eligibility (≥75% annual coverage)\n")
        lines.append(f"Passing: {len(passing)} / {len(qual_df)} station-years\n\n")

    if OUT["city_coverage"].exists():
        cov = pd.read_csv(OUT["city_coverage"])
        ok_cities = cov.groupby("canonical_city")["status"].apply(lambda x: all(v=="OK" for v in x))
        n_ok = ok_cities.sum()
        lines.append(f"## 12. City Coverage\nCities with adequate PM2.5 (both years): {n_ok} / {n_cities}\n\n")
        lines.append("| City | 2023 Coverage | 2024 Coverage | Status |\n|------|--------------|--------------|--------|\n")
        for city in sorted(CANONICAL_CITIES.keys()):
            row23 = cov[(cov["canonical_city"]==city) & (cov["year"]=="2023")]
            row24 = cov[(cov["canonical_city"]==city) & (cov["year"]=="2024")]
            c23 = f"{row23['pm25_coverage'].values[0]:.1%}" if len(row23) > 0 else "N/A"
            c24 = f"{row24['pm25_coverage'].values[0]:.1%}" if len(row24) > 0 else "N/A"
            ok  = "✅" if ok_cities.get(city, False) else "⚠️"
            lines.append(f"| {city} | {c23} | {c24} | {ok} |\n")
        lines.append("\n")

    lines += [
        f"## 13. Final Station-Hour PM2.5 Rows\n{n_rows_stn:,}\n\n" if isinstance(n_rows_stn, int) else f"## 13. Final Station-Hour PM2.5 Rows\n{n_rows_stn}\n\n",
        f"## 14. Final City-Hour PM2.5 Rows\n{n_rows_city:,}\n\n" if isinstance(n_rows_city, int) else f"## 14. Final City-Hour PM2.5 Rows\n{n_rows_city}\n\n",
        f"## 15. Final Joined Training Rows\n{n_joined:,}\n\n" if isinstance(n_joined, int) else f"## 15. Final Joined Training Rows\n{n_joined}\n\n",
        "## 16. PM2.5 Imputation\nNONE – only observed CPCB values are used.\n\n",
        "## 17. AOD\nEXCLUDED from all datasets.\n\n",
        "## 18. OpenAQ PM2.5\nNOT USED for final authoritative PM2.5.\n\n",
        "## 19. Kaggle PM2.5\nNOT USED for final authoritative PM2.5.\n\n",
        "## 20. Limitations\n",
        "- Station metadata endpoint requires CPCB session auth; station IDs curated manually.\n",
        "- Some smaller cities (Agartala, Aizawl, Gangtok, Imphal, Itanagar, Kohima, Shillong) ",
        "may have fewer/no stations with adequate annual coverage.\n",
        "- PM2.5 physical range cap: 0 < pm25 ≤ 1000 µg/m³.\n\n",
        "## 21. Reproducibility\n",
        "Run: `python backend/training/data_pipeline/run_cpcb_pipeline.py --all`\n",
        "Provenance: `vaayu_ml/authoritative_data/cpcb_provenance_manifest.json`\n",
    ]

    OUT["quality_report"].write_text("".join(lines), encoding="utf-8")
    log.info(f"✓ Quality report written: {OUT['quality_report'].name}")

    # Also write CPCB_DATA_PROVENANCE.md
    prov_lines = [
        "# CPCB Data Provenance\n\n",
        "## Source\nCPCB CAAQMS Data Repository\n\n",
        "## Station Eligibility Rule (VAAYU Methodology)\n",
        "A station-year is eligible if it has ≥75% of the expected annual hourly observations ",
        "with valid (observed, non-imputed) PM2.5 readings.\n\n",
        "- 2023 threshold: ≥6,570 valid hourly PM2.5 rows (75% × 8,760)\n",
        "- 2024 threshold: ≥6,588 valid hourly PM2.5 rows (75% × 8,784)\n\n",
        "This is a **VAAYU methodology choice**, not a CPCB requirement.\n\n",
        "## Permitted Operators\nCPCB, SPCB, PCC and state equivalents.\n\n",
        "## PM2.5 Physical Bounds\n0 < pm25 ≤ 1000 µg/m³\n\n",
        "## Imputation Policy\nNONE. No PM2.5 values are imputed.\n\n",
        "## AOD Policy\nEXCLUDED. No AOD data used.\n\n",
        "## Excluded Sources\nOpenAQ PM2.5, Kaggle PM2.5, synthetic satellite data.\n",
    ]
    OUT["provenance_md"].write_text("".join(prov_lines), encoding="utf-8")
    log.info(f"✓ Provenance MD written: {OUT['provenance_md'].name}")

    # City coverage report
    if OUT["city_coverage"].exists():
        cov = pd.read_csv(OUT["city_coverage"])
        cr_lines = [
            "# VAAYU D3 – City PM2.5 Coverage Report\n\n",
            "| City | State | 2023 Valid Hrs | 2023 Coverage | 2024 Valid Hrs | 2024 Coverage | Status |\n",
            "|------|-------|---------------|--------------|----------------|--------------|--------|\n",
        ]
        for city in sorted(CANONICAL_CITIES.keys()):
            state = CANONICAL_CITIES[city]["state"]
            r23 = cov[(cov["canonical_city"]==city) & (cov["year"]=="2023")]
            r24 = cov[(cov["canonical_city"]==city) & (cov["year"]=="2024")]
            h23 = r23["valid_city_hours"].values[0] if len(r23) > 0 else 0
            h24 = r24["valid_city_hours"].values[0] if len(r24) > 0 else 0
            c23 = f"{r23['pm25_coverage'].values[0]:.1%}" if len(r23) > 0 else "0.0%"
            c24 = f"{r24['pm25_coverage'].values[0]:.1%}" if len(r24) > 0 else "0.0%"
            s23 = r23["status"].values[0] if len(r23) > 0 else "MISSING"
            s24 = r24["status"].values[0] if len(r24) > 0 else "MISSING"
            ok = "✅" if s23=="OK" and s24=="OK" else "⚠️"
            cr_lines.append(f"| {city} | {state} | {h23:,} | {c23} | {h24:,} | {c24} | {ok} |\n")
        OUT["coverage_report"].write_text("".join(cr_lines), encoding="utf-8")
        log.info(f"✓ Coverage report written: {OUT['coverage_report'].name}")


# ═════════════════════════════════════════════════════════════════════════════
# FINAL STATUS REPORT
# ═════════════════════════════════════════════════════════════════════════════

def print_final_status(dl_records, station_df, city_agg, joined, n_tests_pass=None):
    stn_ok  = sum(1 for r in dl_records if r.get("status") in ("success","skipped_existing"))
    stn_fail = sum(1 for r in dl_records if r.get("status") == "failed")

    # City coverage
    cov_2023 = cov_2024 = "N/A"
    if OUT["city_coverage"].exists():
        cov = pd.read_csv(OUT["city_coverage"])
        avg23 = cov[cov["year"]=="2023"]["pm25_coverage"].mean()
        avg24 = cov[cov["year"]=="2024"]["pm25_coverage"].mean()
        cov_2023 = f"{avg23:.1%}" if pd.notna(avg23) else "N/A"
        cov_2024 = f"{avg24:.1%}" if pd.notna(avg24) else "N/A"

    n_cities_ok = "N/A"
    if OUT["city_coverage"].exists():
        cov = pd.read_csv(OUT["city_coverage"])
        ok_c = cov.groupby("canonical_city")["status"].apply(lambda x: all(v=="OK" for v in x))
        n_cities_ok = ok_c.sum()

    n_qual_pass = "N/A"
    if OUT["station_year_qual"].exists():
        qdf = pd.read_csv(OUT["station_year_qual"])
        n_qual_pass = qdf["passes_75pct"].sum()

    print("\n" + "=" * 44)
    print("VAAYU D3 FINAL STATUS")
    print("=" * 44)
    print(f"\nCPCB source:\nCPCB CAAQMS Data Repository")
    print(f"\nPeriod:\n2023-01-01 → 2024-12-31")
    print(f"\nFrequency:\nHourly")
    print(f"\nCanonical cities attempted:\n{len(CANONICAL_CITIES)} / 29")
    print(f"\nCities with usable PM2.5:\n{n_cities_ok}")
    print(f"\nStations in catalog:\n{sum(len(v) for v in CPCB_STATION_CATALOG.values())}")
    print(f"\nStation-years attempted:\n{len(dl_records)}")
    print(f"\nStation-years successfully acquired:\n{stn_ok}")
    print(f"\nStation-years failed:\n{stn_fail}")
    print(f"\nStation-years passing 75% threshold:\n{n_qual_pass}")
    print(f"\nFinal station-hour PM2.5 rows:\n{len(station_df) if station_df is not None and not station_df.empty else 'N/A'}")
    print(f"\nFinal city-hour PM2.5 rows:\n{len(city_agg) if city_agg is not None and not city_agg.empty else 'N/A'}")
    print(f"\nFinal joined training rows:\n{len(joined) if joined is not None and not joined.empty else 'N/A'}")
    print(f"\n2023 city coverage (avg):\n{cov_2023}")
    print(f"\n2024 city coverage (avg):\n{cov_2024}")
    print(f"\nPM2.5 imputation:\nNONE")
    print(f"\nAOD:\nEXCLUDED")
    print(f"\nOpenAQ PM2.5:\nNOT USED")
    print(f"\nKaggle PM2.5:\nNOT USED")
    print(f"\nMeteorology:\nExisting authoritative 29-city ERA5-seamless dataset")
    print(f"\nTests:\n{n_tests_pass if n_tests_pass else 'RUN SEPARATELY'}")
    print(f"\nML artifacts:\nUNCHANGED")

    d3_ok = (stn_ok > 0 and not joined.empty if joined is not None else stn_ok > 0)
    print(f"\nD3 status:\n{'COMPLETE' if d3_ok else 'PARTIAL – see quality report for details'}")
    print("\n" + "=" * 44)


# ═════════════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="VAAYU D3 CPCB PM2.5 Pipeline")
    parser.add_argument("--discover-only", action="store_true",
                        help="Discover stations and available file paths only")
    parser.add_argument("--download",      action="store_true",
                        help="Run station discovery + download raw files")
    parser.add_argument("--build",         action="store_true",
                        help="Parse + QC + aggregate + join (uses existing raw files)")
    parser.add_argument("--validate",      action="store_true",
                        help="Run validation script only")
    parser.add_argument("--all",           action="store_true",
                        help="Run full pipeline end-to-end")
    parser.add_argument("--dry-run",       action="store_true",
                        help="Skip actual downloads (for testing)")
    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help()
        sys.exit(0)

    station_rows = []
    dl_records   = []
    station_df   = pd.DataFrame()
    city_agg     = pd.DataFrame()
    joined       = pd.DataFrame()

    # ── Discovery + Download ──────────────────────────────────────────────────
    if args.all or args.download or args.discover_only:
        station_rows, dl_records = phase_discover_and_download(dry_run=args.dry_run)
        if args.discover_only:
            log.info("Discover-only mode complete.")
            return

    # ── Parse + QC + Aggregation + Join ──────────────────────────────────────
    if args.all or args.build:
        station_df = phase_parse_and_qc()
        if not station_df.empty:
            city_agg = phase_city_aggregation(station_df)
        if not city_agg.empty:
            joined = phase_join_meteorology(city_agg)

        # Write reports
        phase_write_data_dictionary(joined)
        phase_write_quality_report(station_rows, dl_records, station_df, city_agg, joined)

    # ── Validate ──────────────────────────────────────────────────────────────
    if args.all or args.validate:
        log.info("\n" + "="*70)
        log.info("PHASE: Validation")
        log.info("="*70)
        import subprocess
        val_script = DATA_PIPE / "validate_cpcb_dataset.py"
        if val_script.exists():
            result = subprocess.run(
                [sys.executable, str(val_script)],
                capture_output=True, text=True
            )
            log.info(result.stdout)
            if result.returncode != 0:
                log.error(result.stderr)
        else:
            log.warning(f"Validation script not found: {val_script}")

    # ── Final status ──────────────────────────────────────────────────────────
    if args.all or args.build:
        print_final_status(dl_records, station_df, city_agg, joined)


if __name__ == "__main__":
    main()
