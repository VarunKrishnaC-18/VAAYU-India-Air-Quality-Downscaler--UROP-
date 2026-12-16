"""
VAAYU D3 Data Pipeline - Provenance Manifest Generator.

Computes SHA-256 hashes of all final output files, records Python and package
versions, captures all API endpoint URLs and frozen query parameters, and
writes a structured JSON manifest to:

    vaayu_ml/authoritative_data/provenance_manifest.json

This file is the single authoritative chain-of-custody record for the D3
dataset. It must be regenerated any time the output files are updated.
"""

import hashlib
import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from backend.training.data_pipeline.config import (
    CANONICAL_CITIES,
    CITY_MIN_HOURS_PER_YEAR,
    END_DATE,
    EXCLUDED_PROVIDERS,
    EXPECTED_HOURS_2023,
    EXPECTED_HOURS_2024,
    OPEN_METEO_ENDPOINT,
    OPEN_METEO_HOURLY_VARIABLES,
    OPEN_METEO_MODEL,
    OPEN_METEO_PARAMS,
    OUTPUT_DATA_DIR,
    PERMITTED_PROVIDERS,
    PM25_MAX_VALID,
    PM25_MIN_VALID,
    SEPARATED_PROVIDERS,
    START_DATE,
    TIMEZONE,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Files that are part of the authoritative D3 output (relative to OUTPUT_DATA_DIR)
AUTHORITATIVE_OUTPUT_FILES = [
    "station_catalog.csv",
    "authoritative_pm25_raw.csv",
    "authoritative_meteorology.csv",
    "authoritative_training_dataset.csv",
    "city_coverage_report.json",
    "data_quality_report.json",
]


def _sha256_file(path: Path) -> Optional[str]:
    """Return the SHA-256 hex digest of a file, or None if it does not exist."""
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_stats(path: Path) -> Dict[str, Any]:
    """Return size and modification timestamp for a file."""
    if not path.is_file():
        return {"exists": False, "size_bytes": None, "mtime_utc": None, "sha256": None}
    stat = path.stat()
    return {
        "exists": True,
        "size_bytes": stat.st_size,
        "mtime_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        "sha256": _sha256_file(path),
    }


def _package_version(pkg: str) -> str:
    """Return the installed version string of a package, or 'unavailable'."""
    try:
        import importlib.metadata as im
        return im.version(pkg)
    except Exception:
        try:
            mod = __import__(pkg)
            return getattr(mod, "__version__", "unknown")
        except Exception:
            return "unavailable"


def build_provenance_manifest() -> Dict[str, Any]:
    """Build the full provenance manifest dictionary."""

    generation_ts = datetime.now(tz=timezone.utc).isoformat()

    # --- Runtime environment ---
    environment: Dict[str, Any] = {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": {
            pkg: _package_version(pkg)
            for pkg in ["pandas", "numpy", "requests", "pytest"]
        },
        "manifest_generated_utc": generation_ts,
    }

    # --- Frozen methodological rules ---
    methodology: Dict[str, Any] = {
        "project": "VAAYU – AI-Powered High-Resolution PM2.5 Estimation and Air Quality Mapping Using Ensemble Machine Learning",
        "data_phase": "D3 – Authoritative Data Pipeline",
        "temporal_scope": {
            "start_date": START_DATE,
            "end_date": END_DATE,
            "timezone": TIMEZONE,
            "expected_hours_2023": EXPECTED_HOURS_2023,
            "expected_hours_2024": EXPECTED_HOURS_2024,
            "total_expected_hours": EXPECTED_HOURS_2023 + EXPECTED_HOURS_2024,
        },
        "pm25_quality_filter": {
            "rule": "retain observations where PM25_MIN_VALID < PM2.5 <= PM25_MAX_VALID",
            "pm25_min_valid_exclusive": PM25_MIN_VALID,
            "pm25_max_valid_inclusive": PM25_MAX_VALID,
            "note": "Zero and negative values rejected as instrument error; >1000 µg/m³ rejected as implausible.",
        },
        "city_inclusion_rule": {
            "rule": "VAAYU empirical hourly ML inclusion rule — NOT an official CPCB/EPA standard",
            "min_valid_hours_per_year": CITY_MIN_HOURS_PER_YEAR,
            "applies_to_2023": True,
            "applies_to_2024": True,
            "description": (
                "A city must have >= 4,000 valid observed PM2.5 hours in 2023 "
                "AND >= 4,000 valid observed PM2.5 hours in 2024 to participate "
                "in ML training. Cities that fail in either year are excluded."
            ),
        },
        "aod_exclusion": {
            "decision": "AOD entirely excluded from D3 dataset",
            "rationale": (
                "MODIS MCD19A2 v6.1 product exhibits persistent retrieval gaps during "
                "monsoon season (June–September) and over bright surfaces in India. "
                "The correlation between satellite AOD and surface PM2.5 is highly "
                "variable with season and geography. No AOD proxy or reconstruction "
                "is used in VAAYU D3."
            ),
        },
        "imputation_policy": {
            "pm25": "NO imputation of any kind — not KNN, not forward-fill, not cross-city",
            "meteorology": "Open-Meteo ERA5-Seamless provides complete hourly coverage; no imputation needed",
        },
        "provider_policy": {
            "primary_include": PERMITTED_PROVIDERS,
            "exclude": EXCLUDED_PROVIDERS,
            "track_separately_exclude_from_primary": SEPARATED_PROVIDERS,
            "source": "D2 frozen decision — CPCB/SPCB/PCC regulatory network only",
        },
        "canonical_cities_count": len(CANONICAL_CITIES),
        "cities_without_openaq_coverage": [
            name for name, meta in CANONICAL_CITIES.items()
            if not meta.get("has_openaq_coverage", True)
        ],
    }

    # --- Data source registry ---
    data_sources: Dict[str, Any] = {
        "pm25_ground_truth": {
            "name": "OpenAQ API v3 / OpenAQ AWS S3 Archive",
            "api_endpoint": "https://api.openaq.org/v3",
            "s3_bucket": "s3://openaq-data-archive/",
            "license": "Government Open Data License – India (GODL India)",
            "authentication": "X-API-Key header (OpenAQ API v3 only)",
            "rate_limit": "60 requests per minute",
            "parameter_queried": "pm25",
            "unit": "µg/m³",
            "station_selection": "Government regulatory monitors (CPCB/SPCB/PCC) only",
        },
        "meteorology": {
            "name": "Open-Meteo Historical Weather API",
            "api_endpoint": OPEN_METEO_ENDPOINT,
            "model": OPEN_METEO_MODEL,
            "model_note": (
                "ERA5-Seamless combines ERA5T (near-real-time preliminary) and final ERA5 "
                "reanalysis. Near-real-time data (ERA5T) may be revised retroactively. "
                "This pipeline treats data as authoritative at fetch time."
            ),
            "frozen_query_parameters": OPEN_METEO_PARAMS,
            "hourly_variables": OPEN_METEO_HOURLY_VARIABLES,
            "temporal_resolution": "hourly",
            "license": "CC BY 4.0 (Copernicus CDS data)",
        },
        "legacy_kaggle_datasets": {
            "status": "QUARANTINED — non-authoritative",
            "files": [
                "vaayu_ml/raw_kaggle/vaayu_kaggle_air_quality/INDIA_AQI_COMPLETE_20251126.csv",
                "vaayu_ml/raw_kaggle/vaayu_kaggle_air_quality/aqi_india_38cols_knn_final.csv",
            ],
            "reason": (
                "Forensic audit (D1–D1.6) revealed unknown provenance, KNN-imputed PM2.5 "
                "values, non-null AOD proxy values inconsistent with satellite retrieval "
                "physics, and ambiguous station attribution. These datasets must NOT be "
                "used for model training, validation, or publication."
            ),
        },
    }

    # --- Output file manifest with SHA-256 hashes ---
    output_files: Dict[str, Any] = {}
    for filename in AUTHORITATIVE_OUTPUT_FILES:
        path = OUTPUT_DATA_DIR / filename
        output_files[filename] = _file_stats(path)

    # Also hash this manifest file itself (will be None at write time; updated if re-run)
    manifest_path = OUTPUT_DATA_DIR / "provenance_manifest.json"
    output_files["provenance_manifest.json"] = _file_stats(manifest_path)

    manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "environment": environment,
        "methodology": methodology,
        "data_sources": data_sources,
        "output_files": output_files,
    }

    return manifest


def write_provenance_manifest() -> Path:
    """Generate and write the provenance manifest JSON to disk."""
    OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Building provenance manifest …")
    manifest = build_provenance_manifest()

    manifest_path = OUTPUT_DATA_DIR / "provenance_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)

    logger.info("Provenance manifest written → %s", manifest_path)

    # Summarise which output files already exist
    output_files = manifest.get("output_files", {})
    existing = [f for f, stats in output_files.items() if stats.get("exists")]
    missing = [f for f, stats in output_files.items() if not stats.get("exists")]

    logger.info("Output files present  (%d): %s", len(existing), existing)
    if missing:
        logger.warning(
            "Output files MISSING (%d): %s — pipeline has not been fully executed yet.",
            len(missing),
            missing,
        )

    return manifest_path


if __name__ == "__main__":
    path = write_provenance_manifest()
    print(f"Manifest written to: {path}")
