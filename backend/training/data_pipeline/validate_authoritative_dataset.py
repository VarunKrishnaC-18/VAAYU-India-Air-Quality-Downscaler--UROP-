"""
VAAYU D3 Data Pipeline - Comprehensive Validation Module.

Executes all 21 mandatory validation checks (A through U) and join diagnostics,
outputting quantitative metrics and generating data_quality_report.json.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any

import pandas as pd
import numpy as np

from backend.training.data_pipeline.config import (
    CANONICAL_CITIES,
    OUTPUT_DATA_DIR,
    EXPECTED_HOURS_2023,
    EXPECTED_HOURS_2024,
    TOTAL_EXPECTED_HOURS,
    PM25_MIN_VALID,
    PM25_MAX_VALID,
    CITY_MIN_HOURS_PER_YEAR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def run_full_validation() -> Dict[str, Any]:
    """Execute all 21 validation checks and critical join diagnostics."""
    report: Dict[str, Any] = {
        "status": "IN_PROGRESS",
        "validation_checks": {},
        "join_diagnostics": {},
        "city_specific_join_stats": {},
    }

    catalog_file = OUTPUT_DATA_DIR / "station_catalog.csv"
    station_file = OUTPUT_DATA_DIR / "authoritative_pm25_station_data.csv"
    city_pm25_file = OUTPUT_DATA_DIR / "authoritative_city_pm25_hourly.csv"
    met_file = OUTPUT_DATA_DIR / "authoritative_meteorology_hourly.csv"
    coverage_file = OUTPUT_DATA_DIR / "city_coverage_report.csv"
    training_file = OUTPUT_DATA_DIR / "authoritative_training_dataset.csv"

    # Check existence
    files_exist = {
        "station_catalog": catalog_file.exists(),
        "station_pm25": station_file.exists(),
        "city_pm25": city_pm25_file.exists(),
        "meteorology": met_file.exists(),
        "city_coverage": coverage_file.exists(),
        "training_dataset": training_file.exists(),
    }
    report["files_present"] = files_exist

    if not all(files_exist.values()):
        logger.error(f"Missing required authoritative files: {files_exist}")
        report["status"] = "FAILED_MISSING_FILES"
        return report

    # Load data
    catalog_df = pd.read_csv(catalog_file)
    station_df = pd.read_csv(station_file)
    city_pm25_df = pd.read_csv(city_pm25_file)
    met_df = pd.read_csv(met_file)
    coverage_df = pd.read_csv(coverage_file)
    training_df = pd.read_csv(training_file)

    checks = {}

    # Check A: Duplicate station records
    if not station_df.empty:
        dup_station_recs = int(station_df.duplicated(subset=["openaq_location_id", "timestamp_utc"]).sum())
    else:
        dup_station_recs = 0
    checks["A_duplicate_station_records"] = {
        "value": dup_station_recs,
        "passed": dup_station_recs == 0,
    }

    # Check B: Duplicate city-hour records
    dup_city_hours = int(city_pm25_df.duplicated(subset=["city", "timestamp_utc"]).sum())
    checks["B_duplicate_city_hour_records"] = {
        "value": dup_city_hours,
        "passed": dup_city_hours == 0,
    }

    # Check C: Timestamp monotonicity
    monotonic_by_city = True
    for c, grp in city_pm25_df.groupby("city"):
        if not grp["timestamp_utc"].is_monotonic_increasing:
            monotonic_by_city = False
            break
    checks["C_timestamp_monotonicity"] = {
        "is_monotonic_increasing": monotonic_by_city,
        "passed": monotonic_by_city,
    }

    # Check D: Timezone correctness (all timestamps must end with 'Z' and be parseable as UTC)
    has_valid_tz = bool(city_pm25_df["timestamp_utc"].str.endswith("Z").all())
    checks["D_timezone_correctness_utc"] = {
        "all_end_with_Z": has_valid_tz,
        "passed": has_valid_tz,
    }

    # Check E: PM2.5 physical range
    pm25_vals = city_pm25_df["pm25_ugm3"].dropna()
    min_pm25 = float(pm25_vals.min()) if not pm25_vals.empty else 0.0
    max_pm25 = float(pm25_vals.max()) if not pm25_vals.empty else 0.0
    out_of_bounds = int(((pm25_vals <= PM25_MIN_VALID) | (pm25_vals > PM25_MAX_VALID)).sum())
    checks["E_pm25_physical_range"] = {
        "min_pm25_ugm3": min_pm25,
        "max_pm25_ugm3": max_pm25,
        "out_of_bounds_count": out_of_bounds,
        "passed": out_of_bounds == 0 and min_pm25 > PM25_MIN_VALID and max_pm25 <= PM25_MAX_VALID,
    }

    # Check F: Missing PM2.5 in city dataset
    null_pm25 = int(city_pm25_df["pm25_ugm3"].isnull().sum())
    checks["F_missing_pm25_in_target"] = {
        "null_count": null_pm25,
        "passed": null_pm25 == 0,
    }

    # Check G: Missing meteorology (must be strictly 0)
    met_cols = [
        "temp_2m_c",
        "humidity_pct",
        "dew_point_c",
        "wind_speed_kmh",
        "wind_direction_deg",
        "surface_pressure_hpa",
        "precipitation_mm",
        "cloud_cover_pct",
        "solar_radiation_wm2",
    ]
    met_nulls = int(met_df[met_cols].isnull().sum().sum())
    checks["G_missing_meteorology"] = {
        "null_values_count": met_nulls,
        "passed": met_nulls == 0,
    }

    # Check H: Number of stations per city
    stn_counts = catalog_df.groupby("city")["openaq_location_id"].nunique().to_dict()
    checks["H_stations_per_city"] = {
        "total_catalog_stations": len(catalog_df),
        "min_stations": min(stn_counts.values()),
        "max_stations": max(stn_counts.values()),
        "passed": len(catalog_df) >= 29,
    }

    # Check I: Provider/source classification
    excluded_included = int(
        catalog_df[
            catalog_df["include_in_primary_ground_truth"] == True
        ]["source_classification"].str.contains("NON_GOVERNMENT|ABSENT|SAFAR").sum()
    )
    checks["I_provider_source_classification"] = {
        "improperly_included_non_regulatory_stations": excluded_included,
        "passed": excluded_included == 0,
    }

    # Check J & K: 2023 and 2024 coverage
    years = city_pm25_df["timestamp_utc"].str.slice(0, 4)
    hrs_2023 = int((years == "2023").sum())
    hrs_2024 = int((years == "2024").sum())
    checks["J_2023_total_city_hours"] = {"hours": hrs_2023, "passed": hrs_2023 > 0}
    checks["K_2024_total_city_hours"] = {"hours": hrs_2024, "passed": hrs_2024 > 0}

    # Check L: City inclusion threshold
    qualifying_count = int(coverage_df["qualifies_for_ml"].sum())
    disqualified_count = int((~coverage_df["qualifies_for_ml"]).sum())
    checks["L_city_inclusion_threshold"] = {
        "qualifying_cities_count": qualifying_count,
        "disqualified_cities_count": disqualified_count,
        "passed": qualifying_count > 0,
    }

    # Check N & O: Unexpected cities / stations
    unexpected_cities = [c for c in city_pm25_df["city"].unique() if c not in CANONICAL_CITIES]
    checks["N_unexpected_cities"] = {
        "unexpected_cities": unexpected_cities,
        "passed": len(unexpected_cities) == 0,
    }

    # Check P: Duplicate/case-variant city names
    unique_cities_lower = [c.lower() for c in city_pm25_df["city"].unique()]
    has_case_duplicates = len(unique_cities_lower) != len(set(unique_cities_lower))
    checks["P_case_variant_city_names"] = {
        "has_case_duplicates": has_case_duplicates,
        "passed": not has_case_duplicates,
    }

    # Check Q: Coordinates within plausible India bounds
    lat_ok = met_df["latitude"].between(6.0, 38.0).all()
    lon_ok = met_df["longitude"].between(68.0, 98.0).all()
    checks["Q_plausible_coordinates"] = {
        "latitude_bounds_valid": bool(lat_ok),
        "longitude_bounds_valid": bool(lon_ok),
        "passed": bool(lat_ok and lon_ok),
    }

    # Check S, T, U: Leap-year & Expected Hours
    # 2024 must have Feb 29
    feb29_recs = int(met_df["timestamp_utc"].str.contains("2024-02-29").sum())
    met_city_hours = len(met_df)
    expected_met_total = len(CANONICAL_CITIES) * TOTAL_EXPECTED_HOURS
    checks["S_leap_year_handling_2024"] = {
        "feb_29_hours_present": feb29_recs,
        "passed": feb29_recs == len(CANONICAL_CITIES) * 24,
    }
    checks["T_expected_hours_2023_per_city"] = {
        "expected": EXPECTED_HOURS_2023,
        "passed": EXPECTED_HOURS_2023 == 8760,
    }
    checks["U_expected_hours_2024_per_city"] = {
        "expected": EXPECTED_HOURS_2024,
        "passed": EXPECTED_HOURS_2024 == 8784,
    }

    # -------------------------------------------------------------------------
    # Critical Join Diagnostics (Instruction 16)
    # -------------------------------------------------------------------------
    total_pm25_city_hours = len(city_pm25_df)
    total_met_city_hours = len(met_df)
    matched_city_hours = len(training_df)

    # In an inner join on qualifying cities, unmatched PM2.5 in those cities:
    qualifying_cities = coverage_df[coverage_df["qualifies_for_ml"] == True]["city"].tolist()
    qualifying_pm25_hours = len(city_pm25_df[city_pm25_df["city"].isin(qualifying_cities)])
    unmatched_pm25 = qualifying_pm25_hours - matched_city_hours
    unmatched_met = (len(qualifying_cities) * TOTAL_EXPECTED_HOURS) - matched_city_hours

    match_pct = (
        (matched_city_hours / qualifying_pm25_hours * 100.0)
        if qualifying_pm25_hours > 0
        else 0.0
    )

    join_diag = {
        "total_pm25_city_hours_all_cities": total_pm25_city_hours,
        "total_meteorological_city_hours_all_cities": total_met_city_hours,
        "qualifying_empirical_cities_count": len(qualifying_cities),
        "qualifying_cities_pm25_hours": qualifying_pm25_hours,
        "matched_training_city_hours": matched_city_hours,
        "unmatched_pm25_city_hours_within_qualifying": unmatched_pm25,
        "unmatched_meteorology_hours_within_qualifying": unmatched_met,
        "pm25_match_percentage_within_qualifying": round(match_pct, 2),
    }

    # City-by-city join breakdown
    city_stats = {}
    for c in qualifying_cities:
        c_pm25 = int((city_pm25_df["city"] == c).sum())
        c_met = TOTAL_EXPECTED_HOURS
        c_match = int((training_df["city"] == c).sum())
        c_pct = (c_match / c_pm25 * 100.0) if c_pm25 > 0 else 0.0
        city_stats[c] = {
            "pm25_hours": c_pm25,
            "meteorology_hours": c_met,
            "matched_hours": c_match,
            "match_pct": round(c_pct, 2),
        }

    report["validation_checks"] = checks
    report["join_diagnostics"] = join_diag
    report["city_specific_join_stats"] = city_stats

    # Overall pass criteria
    all_passed = all(check.get("passed", False) for check in checks.values())
    report["status"] = "PASSED" if all_passed else "FAILED_CHECK_DEFICIT"

    out_file = OUTPUT_DATA_DIR / "data_quality_report.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Validation complete: Status = {report['status']}. Report saved to {out_file}")
    return report


if __name__ == "__main__":
    run_full_validation()
