"""
VAAYU D4.1 — Configuration
===========================
All paths, seeds, and constants are explicit.
D4.1 NEVER scans the repository recursively.
"""
from pathlib import Path
import hashlib

REPO_ROOT = Path(__file__).parent.parent.parent.parent.resolve()

# ── Authoritative Input (READ-ONLY) ──────────────────────────────────────────
D3_DATASET = REPO_ROOT / "vaayu_ml" / "authoritative_data" / "vaayu_authoritative_joined_dataset.csv"
D3_EXPECTED_CHECKSUM = "98fb8d606b7695c52e713c54493523182596bee81f1271ace1fc6389654281d1"

# ── D4 Baseline (READ-ONLY, must not be modified) ─────────────────────────────
D4_ROOT       = REPO_ROOT / "vaayu_ml" / "d4"
D4_FINAL_MODEL_HASH = "af071b8bc090be90847ed4d116cc8512811a15a66c0709811f533c137f50009b"

# ── D4.1 Output Root ──────────────────────────────────────────────────────────
D41_ROOT      = REPO_ROOT / "vaayu_ml" / "d4_1"
D41_DATA      = D41_ROOT / "data"
D41_MODELS    = D41_ROOT / "models"
D41_METRICS   = D41_ROOT / "metrics"
D41_FIGURES   = D41_ROOT / "figures"
D41_SHAP      = D41_ROOT / "shap"
D41_REPORTS   = D41_ROOT / "reports"
D41_CONFIGS   = D41_ROOT / "configs"
D41_VALIDATION = D41_ROOT / "validation"
D41_PROVENANCE = D41_ROOT / "provenance"

# ── BLH data file (written by data_enrichment.py) ────────────────────────────
BLH_DATA_FILE = D41_DATA / "blh_openmeteo_era5.csv"
BLH_PROVENANCE_FILE = D41_PROVENANCE / "blh_provenance.json"

# ── Temporal Split ────────────────────────────────────────────────────────────
TRAIN_YEAR = 2023
TEST_YEAR  = 2024

# ── Spatial GroupKFold ────────────────────────────────────────────────────────
N_FOLDS       = 5
INNER_N_FOLDS = 3        # inner CV for hyperparameter search (faster)
GROUP_COL     = "canonical_city"

# ── Random Seeds ─────────────────────────────────────────────────────────────
SEED_GLOBAL = 42
SEED_XGB    = 42
SEED_LGB    = 42
SEED_RF     = 42
SEED_SEARCH = 42

# ── Target ────────────────────────────────────────────────────────────────────
TARGET = "pm25_city_mean"

# ── Explicitly Forbidden Features ────────────────────────────────────────────
FORBIDDEN_FEATURES = {
    "pm25_city_mean", "pm25_city_median", "pm25_city_std",
    "pm25_city_p25", "pm25_city_p75", "pm25_city_p95",
    "active_station_count",
    "pm10", "no", "no2", "nox", "nh3", "so2", "co", "o3",
    "benzene", "toluene", "xylene",
    "aod", "aerosol", "optical_depth", "optical_thickness",
}

# ── Open-Meteo API config ─────────────────────────────────────────────────────
OPENMETEO_BASE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPENMETEO_BLH_VARIABLE = "boundary_layer_height"
OPENMETEO_START_DATE = "2023-01-01"
OPENMETEO_END_DATE   = "2024-12-31"
OPENMETEO_TIMEZONE   = "UTC"

# ── City coordinates (from D3 canonical lat/lon) ──────────────────────────────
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

def verify_d3_unchanged() -> str:
    """Verify D3 dataset has not been modified."""
    h = hashlib.sha256()
    with open(D3_DATASET, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != D3_EXPECTED_CHECKSUM:
        raise RuntimeError(
            f"D3 CHECKSUM MISMATCH — D3 dataset may have been modified!\n"
            f"  Expected: {D3_EXPECTED_CHECKSUM}\n"
            f"  Actual:   {actual}"
        )
    return actual

def verify_d4_model_unchanged() -> bool:
    """Verify D4 final model has not been overwritten."""
    d4_model = D4_ROOT / "models" / "final_model.pkl"
    if not d4_model.exists():
        return False
    h = hashlib.sha256()
    with open(d4_model, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == D4_FINAL_MODEL_HASH
