"""
VAAYU D5 — Configuration & Provenance Guardrails
================================================
Defines frozen model paths, SHA-256 integrity hashes, prediction grid domains,
and strict isolation safeguards against legacy and synthetic data.
"""
from pathlib import Path
import hashlib

REPO_ROOT = Path(__file__).parent.parent.parent.parent.resolve()

# ── Cryptographic Hashes ─────────────────────────────────────────────────────
D3_DATASET = REPO_ROOT / "vaayu_ml" / "authoritative_data" / "vaayu_authoritative_joined_dataset.csv"
D3_EXPECTED_HASH = "98fb8d606b7695c52e713c54493523182596bee81f1271ace1fc6389654281d1"

D42_MODEL_PATH = REPO_ROOT / "vaayu_ml" / "d4_2" / "models" / "final_model.pkl"
D42_EXPECTED_HASH = "9fcfe538253eda41626a5153c5fdb84eaaef3e93520d045ea3ce59b08536d2cb"

D4_ROOT = REPO_ROOT / "vaayu_ml" / "d4"
D41_ROOT = REPO_ROOT / "vaayu_ml" / "d4_1"
D42_ROOT = REPO_ROOT / "vaayu_ml" / "d4_2"

# ── D5 Directory Structure ───────────────────────────────────────────────────
D5_ROOT = REPO_ROOT / "vaayu_ml" / "d5"
D5_CONFIGS = D5_ROOT / "configs"
D5_REPORTS = D5_ROOT / "reports"
D5_CITY_PRED = D5_ROOT / "city_predictions"
D5_SPATIAL = D5_ROOT / "spatial_outputs"
D5_FIGURES = D5_ROOT / "figures"
D5_PAPER_FIGURES = D5_ROOT / "paper_figures"

for d in [D5_ROOT, D5_CONFIGS, D5_REPORTS, D5_CITY_PRED, D5_SPATIAL, D5_FIGURES, D5_PAPER_FIGURES]:
    d.mkdir(parents=True, exist_ok=True)

# ── Feature Specification (Frozen 23 Features) ───────────────────────────────
FEATURE_NAMES = [
    "temp_2m_c", "humidity_pct", "dew_point_c", "wind_speed_kmh",
    "surface_pressure_hpa", "precipitation_mm", "cloud_cover_pct",
    "solar_radiation_wm2",
    "wind_dir_sin", "wind_dir_cos",
    "dew_point_depression",
    "latitude", "longitude",
    "hour", "day_of_week", "month", "day_of_year", "is_weekend", "season",
    "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos",
]

FORBIDDEN_FEATURES = {
    "pm25_city_mean", "pm25_city_median", "pm25_city_std",
    "pm25_city_p25", "pm25_city_p75", "pm25_city_p95",
    "active_station_count", "pm25_min", "pm25_max",
    "pm10", "no", "no2", "nox", "nh3", "so2", "co", "o3",
    "benzene", "toluene", "xylene",
    "aod", "aerosol", "optical_depth", "optical_thickness",
}

TARGET = "pm25_city_mean"
TARGET_UNIT = "µg/m³"

# ── Spatial Prediction Domain ────────────────────────────────────────────────
GRID_CRS = "EPSG:4326 (WGS 84)"
LAT_MIN = 8.5
LAT_MAX = 35.5
LON_MIN = 68.5
LON_MAX = 95.5
GRID_SPACING_DEG = 0.50  # ~55 km physical spacing; ERA5 native ~28 km

# Representative Synoptic Inference Timestamp (Post-monsoon pollution peak)
TARGET_TIMESTAMP_UTC = "2024-11-15T06:30:00Z"
TARGET_TIMESTAMP_IST = "2024-11-15T12:00:00+05:30"

# ── Canonical 22 Cities ─────────────────────────────────────────────────────
CANONICAL_CITIES = {
    "Agartala":           {"lat": 23.8315, "lon": 91.2868, "state": "Tripura"},
    "Ahmedabad":          {"lat": 23.0225, "lon": 72.5714, "state": "Gujarat"},
    "Bengaluru":          {"lat": 12.9716, "lon": 77.5946, "state": "Karnataka"},
    "Bhopal":             {"lat": 23.2599, "lon": 77.4126, "state": "Madhya Pradesh"},
    "Bhubaneswar":        {"lat": 20.2961, "lon": 85.8245, "state": "Odisha"},
    "Chandigarh":         {"lat": 30.7333, "lon": 76.7794, "state": "Chandigarh"},
    "Chennai":            {"lat": 13.0827, "lon": 80.2707, "state": "Tamil Nadu"},
    "Dehradun":           {"lat": 30.3165, "lon": 78.0322, "state": "Uttarakhand"},
    "Delhi":              {"lat": 28.6139, "lon": 77.2090, "state": "Delhi"},
    "Gangtok":            {"lat": 27.3389, "lon": 88.6065, "state": "Sikkim"},
    "Gurugram":           {"lat": 28.4595, "lon": 77.0266, "state": "Haryana"},
    "Guwahati":           {"lat": 26.1445, "lon": 91.7362, "state": "Assam"},
    "Hyderabad":          {"lat": 17.3850, "lon": 78.4867, "state": "Telangana"},
    "Jaipur":             {"lat": 26.9124, "lon": 75.7873, "state": "Rajasthan"},
    "Kolkata":            {"lat": 22.5726, "lon": 88.3639, "state": "West Bengal"},
    "Lucknow":            {"lat": 26.8467, "lon": 80.9462, "state": "Uttar Pradesh"},
    "Mumbai":             {"lat": 19.0760, "lon": 72.8777, "state": "Maharashtra"},
    "Patna":              {"lat": 25.5941, "lon": 85.1376, "state": "Bihar"},
    "Raipur":             {"lat": 21.2514, "lon": 81.6296, "state": "Chhattisgarh"},
    "Shillong":           {"lat": 25.5788, "lon": 91.8933, "state": "Meghalaya"},
    "Thiruvananthapuram": {"lat":  8.5241, "lon": 76.9366, "state": "Kerala"},
    "Visakhapatnam":      {"lat": 17.6868, "lon": 83.2185, "state": "Andhra Pradesh"},
}

def verify_file_hash(path: Path, expected_hash: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected_hash:
        raise RuntimeError(
            f"FILE INTEGRITY VIOLATION for {path.name}!\nExpected: {expected_hash}\nActual:   {actual}"
        )
    return actual
