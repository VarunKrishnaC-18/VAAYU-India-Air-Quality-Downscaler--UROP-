"""
VAAYU D3 Data Pipeline - OpenAQ Ground PM2.5 Ingestion Module.

Discovers and ingests ground truth regulatory PM2.5 observations from OpenAQ
for eligible government monitoring stations (CPCB, SPCBs, PCCs) across the 29 cities
for the frozen study period (2023-01-01 00:00:00 to 2024-12-31 23:00:00 UTC).

Strictly enforces:
- ZERO synthetic imputation
- ZERO cross-city infilling
- Physical validity bounds: 0.0 < PM2.5 <= 1000.0 µg/m³
- Explicit exclusion of non-government and unverified networks
- Full pagination: retrieves all available pages per station per year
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
import urllib.parse

import pandas as pd
import numpy as np

from backend.training.data_pipeline.config import (
    START_DATE,
    END_DATE,
    PM25_MIN_VALID,
    PM25_MAX_VALID,
    RAW_OPENAQ_DIR,
    OUTPUT_DATA_DIR,
)
from backend.training.data_pipeline.station_catalog import build_station_catalog

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

OPENAQ_API_BASE = "https://api.openaq.org/v3"
# Max records per page allowed by OpenAQ v3 (documented limit is 1000)
OPENAQ_PAGE_LIMIT = 1000
# Seconds to wait between API pages to respect rate limits
OPENAQ_PAGE_DELAY = 0.5
# Seconds backoff when 429 received
OPENAQ_BACKOFF_BASE = 15


def get_openaq_headers() -> Dict[str, str]:
    """Construct request headers with optional API key from environment."""
    api_key = os.getenv("OPENAQ_API_KEY")
    headers = {
        "User-Agent": "VAAYU-Research-Downscaler/1.0 (Indian Air Quality Study)",
        "Accept": "application/json",
    }
    if api_key:
        headers["X-API-Key"] = api_key
        logger.debug("Using OPENAQ_API_KEY from environment.")
    else:
        logger.warning(
            "OPENAQ_API_KEY not set. OpenAQ v3 now requires an API key for all requests. "
            "Register at https://explore.openaq.org/ and set OPENAQ_API_KEY."
        )
    return headers


def _openaq_get(url: str, headers: Dict[str, str], max_retries: int = 5) -> Dict[str, Any]:
    """
    Perform a single GET to the OpenAQ v3 API with retry/backoff on 429.
    Returns parsed JSON dict. Raises RuntimeError on unrecoverable failure.
    """
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                backoff = OPENAQ_BACKOFF_BASE * (2 ** (attempt - 1))
                logger.warning(f"OpenAQ 429 rate-limit (attempt {attempt}/{max_retries}). Backing off {backoff}s...")
                time.sleep(backoff)
                if attempt == max_retries:
                    raise RuntimeError(f"OpenAQ API rate-limited after {max_retries} retries: {url}")
            elif e.code == 401:
                raise RuntimeError(
                    f"OpenAQ API returned 401 Unauthorized. "
                    f"Set the OPENAQ_API_KEY environment variable and retry. URL: {url}"
                )
            elif e.code == 404:
                logger.warning(f"OpenAQ 404 Not Found for: {url} — location may not exist in v3.")
                return {"results": [], "meta": {"found": 0}}
            else:
                raise RuntimeError(f"OpenAQ HTTP error {e.code}: {url}")
        except urllib.error.URLError as e:
            logger.error(f"Network error fetching {url}: {e}")
            raise RuntimeError(f"OpenAQ network error: {e}")


def fetch_openaq_station_measurements_paginated(
    location_id: str, city: str, force_download: bool = False
) -> Dict[str, Any]:
    """
    Retrieve ALL PM2.5 measurements for an individual OpenAQ location via full pagination.
    OpenAQ v3 returns at most OPENAQ_PAGE_LIMIT records per response; this function
    iterates all pages to retrieve the complete 2023–2024 archive.

    Saves a single merged raw archive JSON per station in RAW_OPENAQ_DIR.
    """
    if location_id in ("NOT_AVAILABLE", "NONE", ""):
        return {"results": []}

    cache_file = RAW_OPENAQ_DIR / f"openaq_loc_{location_id}_raw.json"
    if cache_file.exists() and not force_download:
        logger.info(f"Loading cached OpenAQ records for location {location_id} ({city})")
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    headers = get_openaq_headers()
    all_results: List[Dict] = []
    page = 1
    total_found = None

    while True:
        # OpenAQ v3 measurements endpoint parameters
        params = urllib.parse.urlencode({
            "date_from": f"{START_DATE}T00:00:00Z",
            "date_to": f"{END_DATE}T23:59:59Z",
            "limit": OPENAQ_PAGE_LIMIT,
            "page": page,
        })
        url = f"{OPENAQ_API_BASE}/locations/{location_id}/measurements?{params}"

        logger.info(f"  Querying OpenAQ page {page} for location {location_id} ({city})...")
        data = _openaq_get(url, headers)

        results = data.get("results", [])
        meta = data.get("meta", {})

        if total_found is None:
            total_found = meta.get("found", 0)
            logger.info(f"  Location {location_id}: {total_found} total records reported by API.")

        all_results.extend(results)
        logger.info(f"  Page {page}: retrieved {len(results)} records (cumulative: {len(all_results)})")

        # Stop if this page returned fewer records than the page limit (last page)
        if len(results) < OPENAQ_PAGE_LIMIT:
            break

        page += 1
        time.sleep(OPENAQ_PAGE_DELAY)

    archive_payload = {
        "retrieval_metadata": {
            "location_id": location_id,
            "city": city,
            "total_pages_fetched": page,
            "total_records_retrieved": len(all_results),
            "api_reported_total": total_found,
            "retrieval_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "start_date": START_DATE,
            "end_date": END_DATE,
        },
        "api_response": {"results": all_results, "meta": {"found": total_found}},
    }

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(archive_payload, f, indent=2)

    logger.info(
        f"  Archived {len(all_results):,} records for location {location_id} ({city}) → {cache_file.name}"
    )
    return archive_payload


def parse_openaq_measurements(
    payload: Dict[str, Any], station_meta: Dict[str, Any]
) -> pd.DataFrame:
    """
    Extract, standardize, and physically filter PM2.5 measurements from payload.
    """
    api_data = payload.get("api_response", payload)
    results = api_data.get("results", [])

    empty_cols = [
        "openaq_location_id", "station_name", "city", "state",
        "station_latitude", "station_longitude", "provider", "owner",
        "timestamp_utc", "pm25_ugm3", "unit", "qc_status",
    ]

    if not results:
        return pd.DataFrame(columns=empty_cols)

    records = []
    for item in results:
        # OpenAQ v3 measurements: each item has a "parameter" object and "value"
        # The parameter may be identified by name or id
        param = item.get("parameter", {})
        if isinstance(param, dict):
            param_name = param.get("name", "")
            param_id = str(param.get("id", ""))
        else:
            param_name = str(param)
            param_id = ""

        # Accept pm25 in various representations
        if param_name.lower() not in ("pm25", "pm2.5") and param_id not in ("2", "pm25"):
            continue

        raw_val = item.get("value")
        if raw_val is None:
            continue
        try:
            val = float(raw_val)
        except (ValueError, TypeError):
            continue

        # Extract timestamp from OpenAQ v3 "period" object
        period = item.get("period", {})
        if isinstance(period, dict):
            # "datetimeTo" marks the end of the averaging period
            dt_obj = period.get("datetimeTo") or period.get("datetimeFrom") or {}
            if isinstance(dt_obj, dict):
                dt_str = dt_obj.get("utc") or dt_obj.get("local")
            else:
                dt_str = str(dt_obj)
        else:
            # Fallback for flattened structures
            dt_str = item.get("datetime") or item.get("date")

        if not dt_str:
            continue

        try:
            dt = pd.to_datetime(dt_str)
            if dt.tzinfo is None:
                dt = dt.tz_localize("UTC")
            else:
                dt = dt.tz_convert("UTC")
            hour_utc_str = dt.strftime("%Y-%m-%dT%H:00:00Z")
        except Exception:
            continue

        # Physical QC Filter
        if val > PM25_MIN_VALID and val <= PM25_MAX_VALID:
            qc_status = "VALID"
        else:
            qc_status = "INVALID_PHYSICAL_RANGE"

        records.append({
            "openaq_location_id": str(station_meta["openaq_location_id"]),
            "station_name": station_meta["station_name"],
            "city": station_meta["city"],
            "state": station_meta["state"],
            "station_latitude": station_meta["station_latitude"],
            "station_longitude": station_meta["station_longitude"],
            "provider": station_meta["provider"],
            "owner": station_meta["owner"],
            "timestamp_utc": hour_utc_str,
            "pm25_ugm3": val,
            "unit": item.get("unit", "µg/m³"),
            "qc_status": qc_status,
        })

    df = pd.DataFrame(records)
    if df.empty:
        return df

    # Deduplicate within station and timestamp: average sub-hourly readings if present
    valid_df = df[df["qc_status"] == "VALID"].copy()
    if valid_df.empty:
        return valid_df

    dedup = (
        valid_df.groupby(
            ["openaq_location_id", "station_name", "city", "state", "timestamp_utc"]
        )
        .agg(
            pm25_ugm3=("pm25_ugm3", "mean"),
            station_latitude=("station_latitude", "first"),
            station_longitude=("station_longitude", "first"),
            provider=("provider", "first"),
            owner=("owner", "first"),
            unit=("unit", "first"),
            qc_status=("qc_status", "first"),
        )
        .reset_index()
    )
    return dedup


def fetch_all_eligible_ground_pm25(
    force_download: bool = False, output_file: Optional[Path] = None
) -> pd.DataFrame:
    """
    Orchestrate OpenAQ PM2.5 ingestion across all eligible government stations.
    Writes authoritative_pm25_station_data.csv.
    """
    if output_file is None:
        output_file = OUTPUT_DATA_DIR / "authoritative_pm25_station_data.csv"

    catalog = build_station_catalog()
    eligible_stations = catalog[catalog["include_in_primary_ground_truth"] == True].copy()

    logger.info(
        f"Ingesting PM2.5 for {len(eligible_stations)} eligible government stations "
        f"across {eligible_stations['city'].nunique()} cities..."
    )

    station_dfs = []
    for idx, (_, station_meta) in enumerate(eligible_stations.iterrows(), 1):
        loc_id = str(station_meta["openaq_location_id"])
        city = station_meta["city"]
        name = station_meta["station_name"]

        logger.info(f"[{idx}/{len(eligible_stations)}] Station: {name} (Loc ID: {loc_id}, City: {city})")
        try:
            payload = fetch_openaq_station_measurements_paginated(
                loc_id, city, force_download=force_download
            )
            df = parse_openaq_measurements(payload, station_meta.to_dict())

            if not df.empty:
                logger.info(f"  → {len(df):,} valid hourly records ingested for {name}")
                station_dfs.append(df)
            else:
                logger.warning(f"  → 0 valid records ingested for {name} (location may not have pm25 data)")
        except RuntimeError as e:
            logger.error(f"  → FAILED to fetch {name}: {e}")
            # Continue with remaining stations rather than aborting the whole run
            continue

        time.sleep(OPENAQ_PAGE_DELAY)

    if station_dfs:
        combined_df = pd.concat(station_dfs, ignore_index=True)
    else:
        logger.warning("No station records returned from live API/cache.")
        combined_df = pd.DataFrame(
            columns=[
                "openaq_location_id", "station_name", "city", "state",
                "station_latitude", "station_longitude", "provider", "owner",
                "timestamp_utc", "pm25_ugm3", "unit", "qc_status",
            ]
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(output_file, index=False)
    logger.info(
        f"Saved authoritative station PM2.5 data to {output_file} "
        f"({len(combined_df):,} rows across "
        f"{combined_df['city'].nunique() if not combined_df.empty else 0} cities)"
    )
    return combined_df


if __name__ == "__main__":
    fetch_all_eligible_ground_pm25()
