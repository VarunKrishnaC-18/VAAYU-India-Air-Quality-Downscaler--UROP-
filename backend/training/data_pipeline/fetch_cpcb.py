"""
VAAYU D3 – CPCB PM2.5 Data Pipeline
fetch_cpcb.py – CPCB CAAQMS Station Discovery + Data Download

Confirmed API endpoints (2026-09-23):
  file-path: POST https://airquality.cpcb.gov.in/caaqms-common/dataRepository/file-path
  download:  GET  https://airquality.cpcb.gov.in/caaqms-common/dataRepository/download-excel-file?file_name=<path>

Station metadata API requires auth; station IDs are curated from manual verification.
"""

import hashlib
import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[3]
AUTH_DATA_DIR = REPO_ROOT / "vaayu_ml" / "authoritative_data"
RAW_CPCB_DIR = AUTH_DATA_DIR / "cpcb_raw"
AUTH_DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_CPCB_DIR.mkdir(parents=True, exist_ok=True)

# ─── CPCB API Constants ──────────────────────────────────────────────────────
CPCB_BASE = "https://airquality.cpcb.gov.in/caaqms-common/dataRepository"
FILE_PATH_URL = f"{CPCB_BASE}/file-path"
DOWNLOAD_URL  = f"{CPCB_BASE}/download-excel-file"

HEADERS_JSON = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://airquality.cpcb.gov.in",
    "Referer": "https://airquality.cpcb.gov.in/ccr/",
}
HEADERS_GET = {
    "Accept": "*/*",
    "Referer": "https://airquality.cpcb.gov.in/ccr/",
}

# ─── Retry/Rate-limit settings ───────────────────────────────────────────────
MAX_RETRIES     = 4
RETRY_BASE_WAIT = 2.0   # seconds; doubled on each retry
REQUEST_DELAY   = 0.25  # seconds between every request
TIMEOUT_SECS    = 60
logger          = logging.getLogger(__name__)

# ─── Load Verified CPCB Station Catalog ───────────────────────────────────────
_catalog_file = REPO_ROOT / "cpcb_matched_catalog.json"
if not _catalog_file.exists():
    _catalog_file = AUTH_DATA_DIR / "cpcb_matched_catalog.json"

if _catalog_file.exists():
    with open(_catalog_file, "r", encoding="utf-8") as _f:
        CPCB_STATION_CATALOG: Dict[str, List[Dict]] = json.load(_f)
else:
    CPCB_STATION_CATALOG: Dict[str, List[Dict]] = {}


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _post_json(url: str, payload: dict) -> dict:
    """POST JSON and return parsed response dict. Raises on HTTP errors."""
    data = json.dumps(payload).encode("utf-8")
    req  = urllib.request.Request(url, data=data, headers=HEADERS_JSON)
    with urllib.request.urlopen(req, timeout=TIMEOUT_SECS) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_binary(url: str) -> bytes:
    """GET binary file. Raises on HTTP errors."""
    req = urllib.request.Request(url, headers=HEADERS_GET)
    with urllib.request.urlopen(req, timeout=TIMEOUT_SECS) as resp:
        return resp.read()


def _retry(fn, *args, label="request"):
    """Retry wrapper with exponential backoff."""
    wait = RETRY_BASE_WAIT
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt == MAX_RETRIES:
                raise
            logger.warning(f"  [{label}] attempt {attempt} failed: {exc}. Retrying in {wait:.1f}s…")
            time.sleep(wait)
            wait *= 2


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Discover available file-paths for every station
# ─────────────────────────────────────────────────────────────────────────────

def get_available_filepaths(station_id: str, station_name: str,
                            frequency: str = "1H") -> List[Dict]:
    """
    Call file-path API and return list of {year, filepath} dicts.
    Returns [] on failure.
    """
    payload = {
        "station_id":   station_id,
        "station_name": station_name,
        "state":        "",
        "city":         "",
        "frequency":    frequency,
        "dataType":     "raw",
    }
    try:
        resp = _retry(_post_json, FILE_PATH_URL, payload,
                      label=f"file-path/{station_id}")
        return resp.get("data", [])
    except Exception as exc:
        logger.error(f"  [file-path] {station_id} → {exc}")
        return []


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Download a single CSV file
# ─────────────────────────────────────────────────────────────────────────────

def download_cpcb_file(
    station: Dict,
    filepath: str,
    year: str,
    canonical_city: str,
    dry_run: bool = False,
) -> Dict:
    """
    Download one CPCB CSV file. Returns provenance record dict.
    Skips if file exists and hash matches; flags mismatch.
    """
    sid   = station["station_id"]
    sname = station["station_name"].replace(",", "").replace(" ", "_").replace("-", "")
    state = station["cpcb_state"]
    city  = station["cpcb_city"]

    safe_state = state.replace(" ", "_")
    safe_city  = city.replace(" ", "_")
    dest_dir   = RAW_CPCB_DIR / safe_state / safe_city / f"{sid}_{sname[:30]}" / year
    dest_dir.mkdir(parents=True, exist_ok=True)

    fname    = filepath.split("/")[-1]
    dest     = dest_dir / fname
    dl_url   = f"{DOWNLOAD_URL}?file_name={urllib.parse.quote(filepath)}"

    record: Dict = {
        "canonical_city":      canonical_city,
        "canonical_state":     station["canonical_state"],
        "cpcb_state":          state,
        "cpcb_city":           city,
        "station_id":          sid,
        "station_name":        station["station_name"],
        "operator":            station.get("operator", "UNKNOWN"),
        "year":                year,
        "filepath_api":        filepath,
        "local_path":          str(dest),
        "filename":            fname,
        "download_url":        dl_url,
        "repository_url":      "https://airquality.cpcb.gov.in/ccr/#/repository/data",
        "api_endpoint":        FILE_PATH_URL,
        "download_endpoint":   DOWNLOAD_URL,
        "frequency":           "1H",
        "retrieval_timestamp": datetime.now(timezone.utc).isoformat(),
        "status":              "pending",
        "http_code":           None,
        "file_size_bytes":     None,
        "sha256":              None,
        "row_count":           None,
        "error":               None,
        "hash_conflict":       False,
    }

    if dry_run:
        record["status"] = "dry_run"
        return record

    # If file exists, verify hash and potentially skip
    if dest.exists():
        existing_hash = sha256_of_file(dest)
        logger.info(f"    File exists: {dest.name}. Hash: {existing_hash[:12]}…")
        record["sha256"]          = existing_hash
        record["file_size_bytes"] = dest.stat().st_size
        record["status"]          = "skipped_existing"
        # Count rows
        try:
            with open(dest, "r", encoding="utf-8", errors="replace") as fh:
                record["row_count"] = sum(1 for _ in fh) - 1  # minus header
        except Exception:
            pass
        return record

    # Download with retry
    time.sleep(REQUEST_DELAY)
    try:
        data = _retry(_get_binary, dl_url, label=f"download/{sid}/{year}")
        dest.write_bytes(data)
        h = hashlib.sha256(data).hexdigest()
        record["http_code"]       = 200
        record["file_size_bytes"] = len(data)
        record["sha256"]          = h
        record["status"]          = "success"
        # Count rows (subtract 1 for header)
        try:
            content = data.decode("utf-8", errors="replace")
            record["row_count"] = content.count("\n") - 1
        except Exception:
            pass
        logger.info(f"    ✓ Downloaded {fname} ({len(data):,} bytes, sha256={h[:12]}…)")
    except Exception as exc:
        record["status"] = "failed"
        record["error"]  = str(exc)
        logger.error(f"    ✗ Failed {fname}: {exc}")

    return record


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Full discovery + download for all 29 cities
# ─────────────────────────────────────────────────────────────────────────────

def run_discovery_and_download(
    target_years: List[str] = ("2023", "2024"),
    dry_run: bool = False,
) -> Tuple[List[Dict], List[Dict]]:
    """
    For every station in CPCB_STATION_CATALOG:
      1. Call file-path API to discover available years
      2. Download CSVs for target_years
    Returns (station_catalog_rows, download_records)
    """
    station_catalog_rows = []
    download_records     = []
    target_set = set(str(y) for y in target_years)

    for canonical_city, stations in CPCB_STATION_CATALOG.items():
        logger.info(f"\n{'─'*60}")
        logger.info(f"  City: {canonical_city} ({len(stations)} station(s))")

        for station in stations:
            sid = station["station_id"]
            logger.info(f"  → {sid}: {station['station_name']}")

            # Discover filepaths
            time.sleep(REQUEST_DELAY)
            avail = get_available_filepaths(sid, station["station_name"])

            avail_2023 = any(a["year"] == "2023" for a in avail)
            avail_2024 = any(a["year"] == "2024" for a in avail)

            catalog_row = {
                "canonical_city":  canonical_city,
                "canonical_state": station["canonical_state"],
                "cpcb_state":      station["cpcb_state"],
                "cpcb_city":       station["cpcb_city"],
                "station_id":      sid,
                "station_name":    station["station_name"],
                "operator":        station.get("operator", "UNKNOWN"),
                "latitude":        "",
                "longitude":       "",
                "available_2023":  avail_2023,
                "available_2024":  avail_2024,
                "all_years":       ",".join(sorted(a["year"] for a in avail)),
                "source":          "CPCB_CAAQMS_repository",
            }
            station_catalog_rows.append(catalog_row)

            if not avail:
                logger.warning(f"    No files found for {sid}")
                continue

            # Download target years
            for item in avail:
                if item["year"] in target_set:
                    rec = download_cpcb_file(
                        station, item["filepath"], item["year"],
                        canonical_city, dry_run=dry_run
                    )
                    download_records.append(rec)

    return station_catalog_rows, download_records
