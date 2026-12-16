"""
VAAYU D3 Data Pipeline - CPCB Validation Module.
validate_cpcb_dataset.py

Executes rigorous validation checks on the CPCB authoritative PM2.5 dataset
and joined meteorology dataset.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any

import pandas as pd
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
AUTH_DATA = REPO_ROOT / "vaayu_ml" / "authoritative_data"

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
log = logging.getLogger(__name__)

EXPECTED_HOURS_2023 = 8760
EXPECTED_HOURS_2024 = 8784
TOTAL_HOURS = EXPECTED_HOURS_2023 + EXPECTED_HOURS_2024
PM25_MIN = 0.0
PM25_MAX = 1000.0


def validate():
    log.info("=" * 70)
    log.info("VALIDATING CPCB AUTHORITATIVE DATASET & JOINED METEOROLOGY")
    log.info("=" * 70)

    files = {
        "catalog":      AUTH_DATA / "cpcb_station_catalog.csv",
        "provenance":   AUTH_DATA / "cpcb_provenance_manifest.json",
        "station_hr":   AUTH_DATA / "cpcb_pm25_station_hourly.csv",
        "station_qc":   AUTH_DATA / "station_year_quality.csv",
        "city_hr":      AUTH_DATA / "cpcb_pm25_city_hourly.csv",
        "city_cov":     AUTH_DATA / "city_pm25_coverage.csv",
        "joined":       AUTH_DATA / "vaayu_authoritative_joined_dataset.csv",
    }

    checks = {}
    passed_all = True

    # 1. File existence
    for name, p in files.items():
        exists = p.exists() and p.stat().st_size > 0
        checks[f"file_exists_{name}"] = exists
        if not exists:
            log.error(f"Missing required file: {p}")
            passed_all = False
        else:
            log.info(f"✓ Found {name}: {p.name} ({p.stat().st_size:,} bytes)")

    if not passed_all:
        log.error("Aborting validation: required files missing.")
        sys.exit(1)

    # 2. Check Station Hourly
    df_stn = pd.read_csv(files["station_hr"], low_memory=False)
    log.info(f"\nStation Hourly: {len(df_stn):,} rows")
    
    # Check duplicate station-timestamp
    dup_stn = int(df_stn.duplicated(subset=["station_id", "timestamp_utc"]).sum())
    checks["no_duplicate_station_hour"] = (dup_stn == 0)
    log.info(f"  Duplicate station-hour rows: {dup_stn}")

    # Check physical PM2.5 bounds on valid rows
    valid_pm25 = df_stn["pm25"].dropna()
    neg_pm25 = int((valid_pm25 <= PM25_MIN).sum())
    above_max = int((valid_pm25 > PM25_MAX).sum())
    checks["pm25_physical_bounds"] = (neg_pm25 == 0 and above_max == 0)
    log.info(f"  Valid PM2.5 rows: {len(valid_pm25):,} (<=0: {neg_pm25}, >1000: {above_max})")

    # 3. Check City Hourly
    df_city = pd.read_csv(files["city_hr"], low_memory=False)
    log.info(f"\nCity Hourly: {len(df_city):,} rows")
    
    dup_city = int(df_city.duplicated(subset=["canonical_city", "timestamp_utc"]).sum())
    checks["no_duplicate_city_hour"] = (dup_city == 0)
    log.info(f"  Duplicate city-hour rows: {dup_city}")

    # Monotonic timestamps per city
    monotonic = True
    for c, grp in df_city.groupby("canonical_city"):
        if not pd.to_datetime(grp["timestamp_utc"]).is_monotonic_increasing:
            monotonic = False
            break
    checks["timestamps_monotonic"] = monotonic
    log.info(f"  Timestamps monotonic increasing per city: {monotonic}")

    # 4. Check Joined Dataset
    df_joined = pd.read_csv(files["joined"], low_memory=False)
    log.info(f"\nJoined Dataset: {len(df_joined):,} rows, {len(df_joined.columns)} columns")
    
    dup_joined = int(df_joined.duplicated(subset=["canonical_city", "timestamp_utc"]).sum())
    checks["no_duplicate_joined_keys"] = (dup_joined == 0)
    log.info(f"  Duplicate joined city-hour keys: {dup_joined}")

    # Check target column has no missing values
    pm25_target_col = "pm25_city_mean"
    if pm25_target_col in df_joined.columns:
        null_target = int(df_joined[pm25_target_col].isna().sum())
    else:
        null_target = -1
    checks["target_pm25_no_nulls"] = (null_target == 0)
    log.info(f"  Null target PM2.5 in joined dataset: {null_target}")

    # Check meteorology variables have no nulls
    meteo_cols = [c for c in df_joined.columns if c not in ["canonical_city", "canonical_state", "timestamp_ist", "timestamp_utc", "pm25_city_mean", "active_station_count", "state", "city"]]
    null_meteo = {c: int(df_joined[c].isna().sum()) for c in meteo_cols}
    has_null_meteo = any(v > 0 for v in null_meteo.values())
    checks["meteo_no_nulls"] = (not has_null_meteo)
    log.info(f"  Meteorology columns: {meteo_cols}")
    log.info(f"  Missing values in meteorology: {null_meteo}")

    # Check that AOD is NOT present
    aod_cols = [c for c in df_joined.columns if "aod" in c.lower()]
    checks["no_aod_in_joined"] = (len(aod_cols) == 0)
    log.info(f"  AOD columns present: {aod_cols}")

    # Check Provenance Manifest
    with open(files["provenance"]) as f:
        prov = json.load(f)
    checks["provenance_source_cpcb"] = (prov.get("source") == "CPCB CAAQMS Data Repository")
    checks["provenance_no_openaq"] = (prov.get("openaq_pm25_used") is False)
    checks["provenance_no_imputation"] = (prov.get("pm25_imputation") == "NONE")

    # Overall Summary
    log.info("\n" + "=" * 70)
    log.info("VALIDATION SUMMARY")
    log.info("=" * 70)
    all_ok = True
    for chk, ok in checks.items():
        status = "PASSED" if ok else "FAILED"
        if not ok:
            all_ok = False
        log.info(f"  {chk:35}: {status}")

    report_path = AUTH_DATA / "cpcb_validation_report.json"
    with open(report_path, "w") as f:
        json.dump({"passed": all_ok, "checks": checks}, f, indent=2)
    log.info(f"\nValidation report written to: {report_path.name}")

    if all_ok:
        log.info("\n>>> ALL VALIDATION CHECKS PASSED SUCCESSFULLY! <<<")
        sys.exit(0)
    else:
        log.error("\n>>> ONE OR MORE VALIDATION CHECKS FAILED! <<<")
        sys.exit(1)


if __name__ == "__main__":
    validate()
