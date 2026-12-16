"""
VAAYU D4.2 — Configuration
===========================
Explicit paths, cryptographic hashes, random seeds, and constants.
Strictly isolated from legacy artifacts.
"""
from pathlib import Path
import hashlib

REPO_ROOT = Path(__file__).parent.parent.parent.parent.resolve()

# ── Authoritative Data (READ-ONLY) ───────────────────────────────────────────
D3_DATASET = REPO_ROOT / "vaayu_ml" / "authoritative_data" / "vaayu_authoritative_joined_dataset.csv"
D3_EXPECTED_CHECKSUM = "98fb8d606b7695c52e713c54493523182596bee81f1271ace1fc6389654281d1"

# ── Prior Frozen Baselines (READ-ONLY) ───────────────────────────────────────
D4_ROOT = REPO_ROOT / "vaayu_ml" / "d4"
D4_FINAL_MODEL_HASH = "af071b8bc090be90847ed4d116cc8512811a15a66c0709811f533c137f50009b"

D41_ROOT = REPO_ROOT / "vaayu_ml" / "d4_1"
D41_FINAL_MODEL = D41_ROOT / "models" / "final_model_d4_1.pkl"

# ── D4.2 Output Directories ──────────────────────────────────────────────────
D42_ROOT       = REPO_ROOT / "vaayu_ml" / "d4_2"
D42_MODELS     = D42_ROOT / "models"
D42_METRICS    = D42_ROOT / "metrics"
D42_FIGURES    = D42_ROOT / "figures"
D42_SHAP       = D42_ROOT / "shap"
D42_REPORTS    = D42_ROOT / "reports"
D42_CONFIGS    = D42_ROOT / "configs"
D42_VALIDATION = D42_ROOT / "validation"

# ── Temporal Split ───────────────────────────────────────────────────────────
TRAIN_YEAR = 2023
TEST_YEAR  = 2024

# ── Spatial GroupKFold ───────────────────────────────────────────────────────
N_FOLDS   = 5
GROUP_COL = "canonical_city"

# ── Random Seeds ────────────────────────────────────────────────────────────
SEED_GLOBAL = 42
SEED_LGB    = 42
SEED_XGB    = 42
SEED_RF     = 42
SEED_SEARCH = 42

# ── Target Variable ──────────────────────────────────────────────────────────
TARGET = "pm25_city_mean"
TARGET_UNIT = "µg/m³"

# ── Explicitly Forbidden Predictors ──────────────────────────────────────────
FORBIDDEN_FEATURES = {
    "pm25_city_mean", "pm25_city_median", "pm25_city_std",
    "pm25_city_p25", "pm25_city_p75", "pm25_city_p95",
    "active_station_count", "pm25_min", "pm25_max",
    "pm10", "no", "no2", "nox", "nh3", "so2", "co", "o3",
    "benzene", "toluene", "xylene",
    "aod", "aerosol", "optical_depth", "optical_thickness",
}

# ── City Coordinates (22 Canonical Indian Cities) ────────────────────────────
CITY_COORDS = {
    "Agartala":           {"lat": 23.8315, "lon": 91.2868},
    "Ahmedabad":          {"lat": 23.0225, "lon": 72.5714},
    "Bengaluru":          {"lat": 12.9716, "lon": 77.5946},
    "Bhopal":             {"lat": 23.2599, "lon": 77.4126},
    "Bhubaneswar":        {"lat": 20.2961, "lon": 85.8245},
    "Chandigarh":         {"lat": 30.7333, "lon": 76.7794},
    "Chennai":            {"lat": 13.0827, "lon": 80.2707},
    "Dehradun":           {"lat": 30.3165, "lon": 78.0322},
    "Delhi":              {"lat": 28.6139, "lon": 77.2090},
    "Gangtok":            {"lat": 27.3389, "lon": 88.6065},
    "Gurugram":           {"lat": 28.4595, "lon": 77.0266},
    "Guwahati":           {"lat": 26.1445, "lon": 91.7362},
    "Hyderabad":          {"lat": 17.3850, "lon": 78.4867},
    "Jaipur":             {"lat": 26.9124, "lon": 75.7873},
    "Kolkata":            {"lat": 22.5726, "lon": 88.3639},
    "Lucknow":            {"lat": 26.8467, "lon": 80.9462},
    "Mumbai":             {"lat": 19.0760, "lon": 72.8777},
    "Patna":              {"lat": 25.5941, "lon": 85.1376},
    "Raipur":             {"lat": 21.2514, "lon": 81.6296},
    "Shillong":           {"lat": 25.5788, "lon": 91.8933},
    "Thiruvananthapuram": {"lat":  8.5241, "lon": 76.9366},
    "Visakhapatnam":      {"lat": 17.6868, "lon": 83.2185},
}

def verify_d3_checksum() -> str:
    h = hashlib.sha256()
    with open(D3_DATASET, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != D3_EXPECTED_CHECKSUM:
        raise RuntimeError(
            f"D3 CHECKSUM VIOLATION!\nExpected: {D3_EXPECTED_CHECKSUM}\nActual:   {actual}"
        )
    return actual
