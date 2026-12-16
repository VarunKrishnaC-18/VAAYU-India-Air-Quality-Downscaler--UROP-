"""
VAAYU D3 Data Pipeline - Configuration and Constants.

Freezes all parameters, canonical reference coordinates, date windows,
API configurations, and data quality thresholds.
"""

from pathlib import Path
from typing import Dict, Any

# Root repository and output paths
REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DATA_DIR = REPO_ROOT / "vaayu_ml" / "authoritative_data"
RAW_OPENAQ_DIR = OUTPUT_DATA_DIR / "raw_openaq"
RAW_METEOROLOGY_DIR = OUTPUT_DATA_DIR / "raw_meteorology"

# Legacy directory (quarantined)
LEGACY_KAGGLE_DIR = REPO_ROOT / "vaayu_ml" / "raw_kaggle"

# Ensure output directories exist
OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_OPENAQ_DIR.mkdir(parents=True, exist_ok=True)
RAW_METEOROLOGY_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Canonical 29 Cities Framework
# WGS-84 Canonical City Reference Coordinates
# -----------------------------------------------------------------------------
CANONICAL_CITIES: Dict[str, Dict[str, Any]] = {
    "Agartala": {
        "state": "Tripura",
        "lat": 23.8315,
        "lon": 91.2868,
        "zone": "North-East",
        "has_openaq_coverage": True,
    },
    "Ahmedabad": {
        "state": "Gujarat",
        "lat": 23.0225,
        "lon": 72.5714,
        "zone": "West",
        "has_openaq_coverage": True,
    },
    "Aizawl": {
        "state": "Mizoram",
        "lat": 23.7271,
        "lon": 92.7176,
        "zone": "North-East",
        "has_openaq_coverage": True,
    },
    "Bengaluru": {
        "state": "Karnataka",
        "lat": 12.9716,
        "lon": 77.5946,
        "zone": "South",
        "has_openaq_coverage": True,
    },
    "Bhopal": {
        "state": "Madhya Pradesh",
        "lat": 23.2599,
        "lon": 77.4126,
        "zone": "Central",
        "has_openaq_coverage": True,
    },
    "Bhubaneswar": {
        "state": "Odisha",
        "lat": 20.2961,
        "lon": 85.8245,
        "zone": "East",
        "has_openaq_coverage": True,
    },
    "Chandigarh": {
        "state": "Chandigarh",
        "lat": 30.7333,
        "lon": 76.7794,
        "zone": "North",
        "has_openaq_coverage": True,
    },
    "Chennai": {
        "state": "Tamil Nadu",
        "lat": 13.0827,
        "lon": 80.2707,
        "zone": "South",
        "has_openaq_coverage": True,
    },
    "Dehradun": {
        "state": "Uttarakhand",
        "lat": 30.3165,
        "lon": 78.0322,
        "zone": "North",
        "has_openaq_coverage": True,
    },
    "Delhi": {
        "state": "Delhi",
        "lat": 28.6139,
        "lon": 77.2090,
        "zone": "North",
        "has_openaq_coverage": True,
    },
    "Gangtok": {
        "state": "Sikkim",
        "lat": 27.3389,
        "lon": 88.6065,
        "zone": "North-East",
        "has_openaq_coverage": True,
    },
    "Gurugram": {
        "state": "Haryana",
        "lat": 28.4595,
        "lon": 77.0266,
        "zone": "North",
        "has_openaq_coverage": True,
    },
    "Guwahati": {
        "state": "Assam",
        "lat": 26.1445,
        "lon": 91.7362,
        "zone": "North-East",
        "has_openaq_coverage": True,
    },
    "Hyderabad": {
        "state": "Telangana",
        "lat": 17.3850,
        "lon": 78.4867,
        "zone": "South",
        "has_openaq_coverage": True,
    },
    "Imphal": {
        "state": "Manipur",
        "lat": 24.8170,
        "lon": 93.9368,
        "zone": "North-East",
        "has_openaq_coverage": True,
    },
    "Itanagar": {
        "state": "Arunachal Pradesh",
        "lat": 27.0844,
        "lon": 93.6053,
        "zone": "North-East",
        "has_openaq_coverage": False,  # Absence documented in D2
    },
    "Jaipur": {
        "state": "Rajasthan",
        "lat": 26.9124,
        "lon": 75.7873,
        "zone": "West",
        "has_openaq_coverage": True,
    },
    "Kohima": {
        "state": "Nagaland",
        "lat": 25.6751,
        "lon": 94.1086,
        "zone": "North-East",
        "has_openaq_coverage": False,  # Absence documented in D2
    },
    "Kolkata": {
        "state": "West Bengal",
        "lat": 22.5726,
        "lon": 88.3639,
        "zone": "East",
        "has_openaq_coverage": True,
    },
    "Lucknow": {
        "state": "Uttar Pradesh",
        "lat": 26.8467,
        "lon": 80.9462,
        "zone": "North",
        "has_openaq_coverage": True,
    },
    "Mumbai": {
        "state": "Maharashtra",
        "lat": 19.0760,
        "lon": 72.8777,
        "zone": "West",
        "has_openaq_coverage": True,
    },
    "Panaji": {
        "state": "Goa",
        "lat": 15.4909,
        "lon": 73.8278,
        "zone": "West",
        "has_openaq_coverage": True,
    },
    "Patna": {
        "state": "Bihar",
        "lat": 25.5941,
        "lon": 85.1376,
        "zone": "North",
        "has_openaq_coverage": True,
    },
    "Raipur": {
        "state": "Chhattisgarh",
        "lat": 21.2514,
        "lon": 81.6296,
        "zone": "Central",
        "has_openaq_coverage": True,
    },
    "Ranchi": {
        "state": "Jharkhand",
        "lat": 23.3441,
        "lon": 85.3096,
        "zone": "East",
        "has_openaq_coverage": True,
    },
    "Shillong": {
        "state": "Meghalaya",
        "lat": 25.5788,
        "lon": 91.8933,
        "zone": "North-East",
        "has_openaq_coverage": False,  # Absence documented in D2
    },
    "Shimla": {
        "state": "Himachal Pradesh",
        "lat": 31.1048,
        "lon": 77.1734,
        "zone": "North",
        "has_openaq_coverage": True,
    },
    "Thiruvananthapuram": {
        "state": "Kerala",
        "lat": 8.5241,
        "lon": 76.9366,
        "zone": "South",
        "has_openaq_coverage": True,
    },
    "Visakhapatnam": {
        "state": "Andhra Pradesh",
        "lat": 17.6868,
        "lon": 83.2185,
        "zone": "South",
        "has_openaq_coverage": True,
    },
}

# -----------------------------------------------------------------------------
# Temporal Scope & Resolution
# -----------------------------------------------------------------------------
START_DATE = "2023-01-01"
END_DATE = "2024-12-31"
TIMEZONE = "UTC"

EXPECTED_HOURS_2023 = 365 * 24  # 8,760 hours (non-leap year)
EXPECTED_HOURS_2024 = 366 * 24  # 8,784 hours (leap year)
TOTAL_EXPECTED_HOURS = EXPECTED_HOURS_2023 + EXPECTED_HOURS_2024  # 17,544 hours

# -----------------------------------------------------------------------------
# Open-Meteo Frozen Configuration
# -----------------------------------------------------------------------------
OPEN_METEO_ENDPOINT = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_MODEL = "era5_seamless"
OPEN_METEO_HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "precipitation",
    "cloud_cover",
    "shortwave_radiation",
]
OPEN_METEO_PARAMS = {
    "models": OPEN_METEO_MODEL,
    "timezone": TIMEZONE,
    "temperature_unit": "celsius",
    "wind_speed_unit": "kmh",
    "precipitation_unit": "mm",
}

# -----------------------------------------------------------------------------
# Quality Control and Inclusion Thresholds
# -----------------------------------------------------------------------------
# Physical PM2.5 bounds in µg/m³
PM25_MIN_VALID = 0.0  # strictly positive: PM2.5 > 0.0
PM25_MAX_VALID = 1000.0  # plausible upper bound: PM2.5 <= 1000.0

# VAAYU empirical city inclusion rule for hourly ML
# City must have >= 4,000 valid hours in 2023 AND >= 4,000 valid hours in 2024
CITY_MIN_HOURS_PER_YEAR = 4000

# Permitted source network types for primary ground truth
PERMITTED_PROVIDERS = [
    "cpcb",
    "spcb",
    "pcc",
    "delhi pollution control committee",
    "maharashtra pollution control board",
    "karnataka state pollution control board",
    "tamil nadu pollution control board",
    "west bengal pollution control board",
    "rajasthan state pollution control board",
    "gujarat pollution control board",
    "uttar pradesh pollution control board",
    "bihar state pollution control board",
    "telangana state pollution control board",
    "andhra pradesh pollution control board",
    "madhya pradesh pollution control board",
    "odisha state pollution control board",
    "chandigarh pollution control committee",
    "uttarakhand environment protection and pollution control board",
    "kerala state pollution control board",
    "chhattisgarh environment conservation board",
    "jharkhand state pollution control board",
    "pollution control board assam",
    "tripura state pollution control board",
    "mizoram pollution control board",
    "sikkim state pollution control board",
    "manipur state pollution control board",
    "goa state pollution control board",
    "himachal pradesh state pollution control board",
]

# Specifically excluded non-regulatory providers
EXCLUDED_PROVIDERS = [
    "us department of state",
    "airnow",
    "purpleair",
    "clarity",
    "airvisual",
    "iqair",
]

# Separate classification (SAFAR is government, but segregated from regulatory SPCB/CPCB target)
SEPARATED_PROVIDERS = [
    "iitm",
    "safar",
]
