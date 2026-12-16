"""
VAAYU D3 Data Pipeline - Meteorology Fetcher Module.

Fetches and archives hourly ECMWF ERA5 / ERA5-Land reanalysis meteorology
from the Open-Meteo Historical Weather API using the frozen D2 configuration:
- models=era5_seamless
- timezone=UTC
- 2023-01-01 to 2024-12-31
- 9 verified physical variables
"""

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional
import urllib.request
import urllib.error

import pandas as pd

from backend.training.data_pipeline.config import (
    CANONICAL_CITIES,
    OPEN_METEO_ENDPOINT,
    OPEN_METEO_MODEL,
    OPEN_METEO_HOURLY_VARIABLES,
    OPEN_METEO_PARAMS,
    START_DATE,
    END_DATE,
    TIMEZONE,
    EXPECTED_HOURS_2023,
    EXPECTED_HOURS_2024,
    TOTAL_EXPECTED_HOURS,
    RAW_METEOROLOGY_DIR,
    OUTPUT_DATA_DIR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def build_open_meteo_url(lat: float, lon: float) -> str:
    """Construct the exact parameterized Open-Meteo Archive API URL."""
    hourly_str = ",".join(OPEN_METEO_HOURLY_VARIABLES)
    params = [
        f"latitude={lat:.4f}",
        f"longitude={lon:.4f}",
        f"start_date={START_DATE}",
        f"end_date={END_DATE}",
        f"models={OPEN_METEO_MODEL}",
        f"timezone={TIMEZONE}",
        f"temperature_unit={OPEN_METEO_PARAMS['temperature_unit']}",
        f"wind_speed_unit={OPEN_METEO_PARAMS['wind_speed_unit']}",
        f"precipitation_unit={OPEN_METEO_PARAMS['precipitation_unit']}",
        f"hourly={hourly_str}",
    ]
    return f"{OPEN_METEO_ENDPOINT}?{'&'.join(params)}"


def fetch_city_meteorology(city: str, force_download: bool = False) -> Dict[str, Any]:
    """
    Retrieve meteorology for a single canonical city.
    Checks local cache first; queries API if not cached.
    Archives the raw JSON response locally for permanent auditability.
    """
    meta = CANONICAL_CITIES[city]
    lat, lon = meta["lat"], meta["lon"]
    cache_file = RAW_METEOROLOGY_DIR / f"{city.lower()}_era5_seamless_raw.json"

    if cache_file.exists() and not force_download:
        logger.info(f"Loading cached meteorology for {city} from {cache_file.name}")
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    url = build_open_meteo_url(lat, lon)
    logger.info(f"Querying Open-Meteo API for {city} ({lat}, {lon})...")
    logger.info(f"  URL: {url}")

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "VAAYU-Research-Downscaler/1.0 (Atmospheric Data Pipeline)"},
    )

    max_retries = 6
    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw_text = resp.read().decode("utf-8")
                data = json.loads(raw_text)

            # Attach retrieval metadata to archived payload
            archive_payload = {
                "retrieval_metadata": {
                    "city": city,
                    "canonical_lat": lat,
                    "canonical_lon": lon,
                    "request_url": url,
                    "retrieval_timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "model_frozen": OPEN_METEO_MODEL,
                    "timezone_frozen": TIMEZONE,
                    "start_date": START_DATE,
                    "end_date": END_DATE,
                },
                "api_response": data,
            }

            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(archive_payload, f, indent=2)

            logger.info(f"Successfully retrieved and archived meteorology for {city}")
            return archive_payload

        except urllib.error.HTTPError as e:
            if e.code == 429:
                backoff = 15 * (2 ** (attempt - 1))  # 15s, 30s, 60s, 120s, 240s, 480s
                logger.warning(
                    f"Rate-limited (429) fetching {city} (attempt {attempt}/{max_retries}). "
                    f"Backing off {backoff}s..."
                )
                time.sleep(backoff)
                if attempt == max_retries:
                    raise RuntimeError(f"Open-Meteo fetch failed for {city} after {max_retries} retries: rate-limited")
            else:
                logger.error(f"HTTP {e.code} fetching meteorology for {city}: {e}")
                raise RuntimeError(f"Open-Meteo fetch failed for {city}: {e}")
        except urllib.error.URLError as e:
            logger.error(f"Failed to fetch meteorology for {city}: {e}")
            raise RuntimeError(f"Open-Meteo fetch failed for {city}: {e}")


def parse_meteorology_payload(payload: Dict[str, Any], city: str) -> pd.DataFrame:
    """Parse raw Open-Meteo response into standardized hourly DataFrame."""
    api_data = payload.get("api_response", payload)
    hourly = api_data.get("hourly", {})

    times = hourly.get("time", [])
    if not times:
        raise ValueError(f"Empty hourly time series returned for {city}")

    df = pd.DataFrame(
        {
            "city": city,
            "latitude": CANONICAL_CITIES[city]["lat"],
            "longitude": CANONICAL_CITIES[city]["lon"],
            "timestamp_utc": [f"{t}:00Z" if not t.endswith("Z") else t for t in times],
            "temp_2m_c": hourly.get("temperature_2m"),
            "humidity_pct": hourly.get("relative_humidity_2m"),
            "dew_point_c": hourly.get("dew_point_2m"),
            "wind_speed_kmh": hourly.get("wind_speed_10m"),
            "wind_direction_deg": hourly.get("wind_direction_10m"),
            "surface_pressure_hpa": hourly.get("surface_pressure"),
            "precipitation_mm": hourly.get("precipitation"),
            "cloud_cover_pct": hourly.get("cloud_cover"),
            "solar_radiation_wm2": hourly.get("shortwave_radiation"),
        }
    )

    # Validate exact expected row count
    if len(df) != TOTAL_EXPECTED_HOURS:
        logger.warning(
            f"{city} meteorology has {len(df)} rows; expected {TOTAL_EXPECTED_HOURS}"
        )

    # Check for NaN values
    null_counts = df.isnull().sum()
    if null_counts.sum() > 0:
        logger.warning(f"{city} meteorology contains nulls: {null_counts.to_dict()}")

    return df


def fetch_all_canonical_meteorology(
    force_download: bool = False, output_file: Optional[Path] = None
) -> pd.DataFrame:
    """
    Orchestrate meteorology retrieval for all 29 canonical cities.
    Writes combined table to authoritative_meteorology_hourly.csv.
    """
    if output_file is None:
        output_file = OUTPUT_DATA_DIR / "authoritative_meteorology_hourly.csv"

    city_dfs = []
    for idx, city in enumerate(CANONICAL_CITIES.keys(), 1):
        logger.info(f"[{idx}/29] Processing meteorology for {city}...")
        try:
            payload = fetch_city_meteorology(city, force_download=force_download)
            df = parse_meteorology_payload(payload, city)
            city_dfs.append(df)
            # Polite API rate limiting: pause briefly between requests
            time.sleep(0.5)
        except Exception as e:
            logger.error(f"Error fetching meteorology for {city}: {e}")
            raise

    combined_df = pd.concat(city_dfs, ignore_index=True)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(output_file, index=False)

    logger.info(
        f"Saved authoritative meteorology for {len(CANONICAL_CITIES)} cities "
        f"to {output_file} ({len(combined_df):,} rows)"
    )
    return combined_df


if __name__ == "__main__":
    fetch_all_canonical_meteorology()
