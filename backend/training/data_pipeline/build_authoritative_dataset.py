"""
VAAYU D3 Data Pipeline - Dataset Builder and Join Engine.

Implements:
1. Station-to-city aggregation (arithmetic mean across valid reporting stations, active_station_count).
2. Deterministic exact-key join: [canonical_city, timestamp_utc] between ground PM2.5 and ERA5 meteorology.
3. VAAYU empirical city inclusion rule (>= 4,000 valid hours in 2023 AND 2024).
4. Generates authoritative data products and coverage reports.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import pandas as pd
import numpy as np

from backend.training.data_pipeline.config import (
    CANONICAL_CITIES,
    OUTPUT_DATA_DIR,
    EXPECTED_HOURS_2023,
    EXPECTED_HOURS_2024,
    CITY_MIN_HOURS_PER_YEAR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def aggregate_station_to_city_pm25(
    station_df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Aggregate station-level PM2.5 readings to city-level hourly means.
    Computes arithmetic mean, min, max, std, and active_station_count.
    """
    if output_path is None:
        output_path = OUTPUT_DATA_DIR / "authoritative_city_pm25_hourly.csv"

    if station_df.empty:
        logger.warning("Empty station DataFrame passed for aggregation.")
        empty_df = pd.DataFrame(
            columns=[
                "city",
                "state",
                "timestamp_utc",
                "pm25_ugm3",
                "active_station_count",
                "pm25_min",
                "pm25_max",
                "pm25_std",
            ]
        )
        empty_df.to_csv(output_path, index=False)
        return empty_df

    # Group by city and timestamp_utc
    agg = (
        station_df.groupby(["city", "timestamp_utc"])
        .agg(
            state=("state", "first"),
            pm25_ugm3=("pm25_ugm3", "mean"),
            active_station_count=("openaq_location_id", "nunique"),
            pm25_min=("pm25_ugm3", "min"),
            pm25_max=("pm25_ugm3", "max"),
            pm25_std=("pm25_ugm3", lambda s: float(np.std(s, ddof=0)) if len(s) > 1 else 0.0),
        )
        .reset_index()
    )

    # Reorder columns
    cols = [
        "city",
        "state",
        "timestamp_utc",
        "pm25_ugm3",
        "active_station_count",
        "pm25_min",
        "pm25_max",
        "pm25_std",
    ]
    agg = agg[cols].sort_values(["city", "timestamp_utc"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(output_path, index=False)
    logger.info(
        f"Saved city-level PM2.5 to {output_path} "
        f"({len(agg):,} city-hours across {agg['city'].nunique()} cities)"
    )
    return agg


def evaluate_city_coverage(
    city_pm25_df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, list]:
    """
    Evaluate actual city data completeness against the VAAYU minimum-data rule:
    >= 4,000 valid hours in 2023 AND >= 4,000 valid hours in 2024.
    """
    if output_path is None:
        output_path = OUTPUT_DATA_DIR / "city_coverage_report.csv"

    rows = []
    qualifying_cities = []

    for city_name, meta in CANONICAL_CITIES.items():
        city_sub = (
            city_pm25_df[city_pm25_df["city"] == city_name]
            if not city_pm25_df.empty
            else pd.DataFrame()
        )

        if not city_sub.empty:
            # Parse year from timestamp_utc
            years = city_sub["timestamp_utc"].str.slice(0, 4)
            count_2023 = int((years == "2023").sum())
            count_2024 = int((years == "2024").sum())
            avg_stations = float(city_sub["active_station_count"].mean())
        else:
            count_2023 = 0
            count_2024 = 0
            avg_stations = 0.0

        pct_2023 = (count_2023 / EXPECTED_HOURS_2023) * 100.0
        pct_2024 = (count_2024 / EXPECTED_HOURS_2024) * 100.0

        qualifies = (
            count_2023 >= CITY_MIN_HOURS_PER_YEAR and count_2024 >= CITY_MIN_HOURS_PER_YEAR
        )
        if qualifies:
            qualifying_cities.append(city_name)

        exclusion_reason = ""
        if not qualifies:
            if count_2023 == 0 and count_2024 == 0:
                exclusion_reason = "ZERO_OPENAQ_DATA_RECORDS"
            elif count_2023 < CITY_MIN_HOURS_PER_YEAR and count_2024 < CITY_MIN_HOURS_PER_YEAR:
                exclusion_reason = "BELOW_4000_HOURS_IN_BOTH_YEARS"
            elif count_2023 < CITY_MIN_HOURS_PER_YEAR:
                exclusion_reason = "BELOW_4000_HOURS_IN_2023"
            else:
                exclusion_reason = "BELOW_4000_HOURS_IN_2024"

        rows.append(
            {
                "city": city_name,
                "state": meta["state"],
                "has_openaq_coverage": meta["has_openaq_coverage"],
                "expected_hours_2023": EXPECTED_HOURS_2023,
                "valid_hours_2023": count_2023,
                "coverage_pct_2023": round(pct_2023, 2),
                "expected_hours_2024": EXPECTED_HOURS_2024,
                "valid_hours_2024": count_2024,
                "coverage_pct_2024": round(pct_2024, 2),
                "total_valid_hours": count_2023 + count_2024,
                "avg_active_stations": round(avg_stations, 2),
                "qualifies_for_ml": qualifies,
                "exclusion_reason": exclusion_reason,
            }
        )

    coverage_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    coverage_df.to_csv(output_path, index=False)

    logger.info(
        f"City coverage evaluated: {len(qualifying_cities)}/{len(CANONICAL_CITIES)} cities qualify for ML. "
        f"Saved report to {output_path}"
    )
    return coverage_df, qualifying_cities


def build_authoritative_training_dataset(
    city_pm25_df: pd.DataFrame,
    meteorology_df: pd.DataFrame,
    qualifying_cities: list,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Perform deterministic exact-key join on [city, timestamp_utc].
    Filters to qualifying empirical cities and writes authoritative_training_dataset.csv.
    """
    if output_path is None:
        output_path = OUTPUT_DATA_DIR / "authoritative_training_dataset.csv"

    if city_pm25_df.empty or meteorology_df.empty:
        logger.warning("One or both input DataFrames are empty. Cannot perform join.")
        empty_df = pd.DataFrame()
        empty_df.to_csv(output_path, index=False)
        return empty_df

    # Filter to qualifying cities first
    filtered_pm25 = city_pm25_df[city_pm25_df["city"].isin(qualifying_cities)].copy()
    filtered_met = meteorology_df[meteorology_df["city"].isin(qualifying_cities)].copy()

    # Deterministic exact-key inner join
    merged = pd.merge(
        filtered_pm25,
        filtered_met,
        on=["city", "timestamp_utc"],
        how="inner",
        suffixes=("", "_met"),
    )

    # Reorganize column schema
    final_cols = [
        "city",
        "state",
        "latitude",
        "longitude",
        "timestamp_utc",
        "pm25_ugm3",
        "active_station_count",
        "pm25_min",
        "pm25_max",
        "pm25_std",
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
    available_cols = [c for c in final_cols if c in merged.columns]
    merged = merged[available_cols].sort_values(["city", "timestamp_utc"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)

    logger.info(
        f"Saved authoritative training dataset to {output_path} "
        f"({len(merged):,} rows across {merged['city'].nunique()} empirical cities)"
    )
    return merged


def execute_build_pipeline() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute the full aggregation, coverage evaluation, and join workflow."""
    station_file = OUTPUT_DATA_DIR / "authoritative_pm25_station_data.csv"
    met_file = OUTPUT_DATA_DIR / "authoritative_meteorology_hourly.csv"

    if not station_file.exists():
        raise FileNotFoundError(f"Missing required station file: {station_file}")
    if not met_file.exists():
        raise FileNotFoundError(f"Missing required meteorology file: {met_file}")

    logger.info("Loading station PM2.5 and meteorology tables...")
    station_df = pd.read_csv(station_file)
    met_df = pd.read_csv(met_file)

    city_pm25 = aggregate_station_to_city_pm25(station_df)
    coverage_df, qualifying_cities = evaluate_city_coverage(city_pm25)
    training_df = build_authoritative_training_dataset(
        city_pm25, met_df, qualifying_cities
    )
    return city_pm25, coverage_df, training_df


if __name__ == "__main__":
    execute_build_pipeline()
