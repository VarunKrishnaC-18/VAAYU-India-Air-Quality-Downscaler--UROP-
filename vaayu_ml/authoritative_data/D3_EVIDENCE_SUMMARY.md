# VAAYU D3 — Evidence Summary

**Generated:** 2026-09-21
**Investigation Status:** PM2.5 BLOCKED — Meteorology COMPLETE
**Purpose:** Faculty research/patent feasibility record for D3 data pipeline audit

---

## Data — Verified Numbers

### Station Catalog
- **59 total station entries** catalogued across 29 canonical cities
- **51 entries classified as eligible** primary government-board stations
- **8 entries classified as excluded** (3 diplomatic non-regulatory, 2 IITM/SAFAR research, 3 absent from OpenAQ)
- **0 stations independently verified** against OpenAQ S3 archive as genuinely Indian CPCB/SPCB stations
  - ALL 56 unique location IDs in station_catalog.csv resolve to non-Indian stations worldwide when verified against the OpenAQ S3 archive CSV data
  - The numeric IDs 7001-8213 are OpenAQ v2 legacy IDs that no longer correspond to Indian regulatory stations in v3

### PM2.5 Observations (2023-2024)
- **0 PM2.5 observations acquired** for 2023-2024
- **0 raw archive files downloaded** to raw_openaq/
- **OpenAQ S3 archive confirmed accessible** (HTTP 200, anonymous HTTPS, no credentials)
- **221 Indian government station IDs scanned** (provider=caaqm: 182, provider=cpcb: 36, provider=ogd-india: 3)
- **0 of 221 stations have year=2023 or year=2024 data** in the public S3 archive
- Archive data for Indian regulatory stations ends at 2022 and resumes at 2025/2026 for some stations

### Cities with Usable PM2.5 (for ML)
- **0 cities have any 2023-2024 PM2.5 observations**
- **0 cities qualify** under the >= 4,000 hours/year rule
- **26 cities blocked** (no valid data acquirable via public S3 archive)
- **3 cities documented absent** from OpenAQ (Itanagar, Kohima, Shillong)

### Training Dataset
- **0 training rows** (no PM2.5 data to join with meteorology)
- **authoritative_training_dataset.csv:** NOT GENERATED

---

## Meteorology — Verified Numbers

- **29 cities covered** (all 29 canonical cities, complete)
- **29 raw JSON files preserved** in raw_meteorology/ (verified, total ~75 MB)
- **508,776 data rows** in authoritative_meteorology_hourly.csv (43 MB)
- **Row count check:** 29 cities x 17,544 hours (8,760 in 2023 + 8,784 in 2024) = 508,776 (exact match)
- **Missing values:** 0 null values in any column
- **Source:** Open-Meteo Historical Archive API, model=era5_seamless, timezone=UTC
- **Date range:** 2023-01-01 00:00:00 UTC to 2024-12-31 23:00:00 UTC
- **Variables (9):** temperature_2m, relative_humidity_2m, dew_point_2m, wind_speed_10m, wind_direction_10m, surface_pressure, precipitation, cloud_cover, shortwave_radiation

---

## Join Statistics
- **Matched rows:** 0 (no PM2.5 data available)
- **Unmatched PM2.5 rows:** N/A
- **Unmatched meteorology rows:** 508,776 (all)
- **Match percentage:** 0%

---

## Quality Checks

### Meteorology Quality
- Duplicate city-hour records: 0
- Missing values across 9 variables: 0
- Timestamp monotonicity: verified (hourly UTC, no gaps)
- Expected hours 2023: 8,760 (non-leap year) — confirmed exact match per city
- Expected hours 2024: 8,784 (leap year) — confirmed exact match per city

### PM2.5 Quality
- Not applicable — no data acquired
- Physical bounds filter implemented in pipeline: 0 < PM2.5 <= 1000 ug/m3
- No imputation of any kind applied

---

## Provenance

### Meteorology (Complete)
- **Source:** Open-Meteo Historical Archive API
- **Endpoint:** https://archive-api.open-meteo.com/v1/archive
- **Model frozen:** era5_seamless
- **Timezone frozen:** UTC
- **Date range frozen:** 2023-01-01 to 2024-12-31
- **Raw files:** 29 JSON files in vaayu_ml/authoritative_data/raw_meteorology/
- **Verified acquisition:** 2026-09-20

### PM2.5 (Blocked)
- **Intended source:** OpenAQ public AWS S3 archive (s3://openaq-data-archive/)
- **Archive accessible:** YES (HTTP 200, anonymous HTTPS)
- **Indian regulatory station data 2023-2024:** NOT AVAILABLE IN ARCHIVE
- **Alternate path needed:** OpenAQ API key + CPCB direct portal scraper

---

## Pipeline Code Verification

### Files Implemented (backend/training/data_pipeline/)
- config.py — all constants, canonical coordinates, date windows (328 lines)
- station_catalog.py — master STATION_REGISTRY, catalog builder (867 lines)
- fetch_meteorology.py — Open-Meteo ingestion with caching (210 lines)
- fetch_openaq.py — OpenAQ v3 API + S3 archive ingestion (362 lines)
- build_authoritative_dataset.py — aggregation, join, coverage (267 lines)
- validate_authoritative_dataset.py — 21 validation checks (286 lines)
- provenance_manifest.py — SHA-256 hashes, versions, endpoints (262 lines)
- __init__.py — module exports (262 bytes)

### Test Results (2026-09-20)
```
tests/test_data_pipeline.py       58/58 PASSED
  - City name canonicalization (6 tests)
  - UTC timestamp normalization (6 tests)
  - PM2.5 physical range filter (6 tests)
  - Provider eligibility filter (6 tests)
  - Station-to-city aggregation (6 tests)
  - Duplicate detection (6 tests)
  - Expected-hours constants (6 tests)
  - VAAYU 4000-hour city inclusion rule (6 tests)
  - No-imputation assertion (6 tests)
  - Config integrity checks (4 tests)

tests/test_model_metrics.py       11/11 PASSED (PYTHONPATH=.)
tests/test_feature_engineering.py 28/28 PASSED

TOTAL: 97/97 PASSED
```

---

## Limitations

### Critical (Blocking)
1. **All 56 OpenAQ location IDs in station_catalog.csv are unverified/wrong** — they resolve to non-Indian stations worldwide in the S3 archive. Station IDs need to be rediscovered using the OpenAQ API (requires API key) or by scanning the caaqm/cpcb provider-structured archive.

2. **OpenAQ S3 archive has no Indian regulatory CPCB/SPCB station data for 2023-2024** — this is a confirmed archive gap covering the entire study period. 221 Indian government monitoring station IDs were scanned; none have year=2023 or year=2024 data. This requires an alternative data source (CPCB direct portal, IQAir API, or OpenAQ API if measurements were collected but not archived).

### Secondary
3. **Itanagar, Kohima, Shillong** — confirmed absent from OpenAQ database (no monitoring station), reducing the potential city pool from 29 to 26 regardless of PM2.5 data availability.

4. **AWS CLI and boto3 not installed** — S3 access relies on anonymous HTTPS REST API calls. AWS CLI would enable more efficient bulk downloads but is not required.

5. **OPENAQ_API_KEY not set** — OpenAQ REST API returns 401 without a key. Key is free at https://explore.openaq.org/

---

*This document contains actual verified numbers only. No estimated or placeholder values are used.*
*Investigation performed: 2026-09-20. Files verified on local filesystem and via live S3 queries.*
