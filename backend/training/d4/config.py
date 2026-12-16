"""
VAAYU D4 — Configuration and Path Registry
==========================================
All D4 input/output paths are EXPLICITLY defined here.
D4 NEVER recursively searches the repository.
"""
from pathlib import Path
import hashlib

REPO_ROOT = Path(__file__).parent.parent.parent.parent.resolve()

# ── D3 Authoritative Input (READ-ONLY) ────────────────────────────────────────
D3_DATASET = REPO_ROOT / "vaayu_ml" / "authoritative_data" / "vaayu_authoritative_joined_dataset.csv"

# ── D4 Output Root ─────────────────────────────────────────────────────────────
D4_ROOT       = REPO_ROOT / "vaayu_ml" / "d4"
D4_FEATURES   = D4_ROOT / "features"
D4_MODELS     = D4_ROOT / "models"
D4_METRICS    = D4_ROOT / "metrics"
D4_FIGURES    = D4_ROOT / "figures"
D4_SHAP       = D4_ROOT / "shap"
D4_REPORTS    = D4_ROOT / "reports"
D4_CONFIGS    = D4_ROOT / "configs"
D4_VALIDATION = D4_ROOT / "validation"

# ── Legacy Path (must never be imported by D4 logic) ─────────────────────────
LEGACY_ROOT = REPO_ROOT / "legacy"

# ── Temporal Split ─────────────────────────────────────────────────────────────
TRAIN_YEAR = 2023
TEST_YEAR  = 2024

# ── Spatial GroupKFold ─────────────────────────────────────────────────────────
N_FOLDS = 5          # 22 cities ÷ 5 folds → ~4-5 cities per fold

# ── Random Seeds ──────────────────────────────────────────────────────────────
SEED_GLOBAL = 42
SEED_XGB    = 42
SEED_LGB    = 42
SEED_RF     = 42

# ── Target Column ─────────────────────────────────────────────────────────────
TARGET = "pm25_city_mean"

# ── Explicitly Forbidden Features ─────────────────────────────────────────────
# These must never appear in the feature list
FORBIDDEN_FEATURES = {
    # PM2.5-derived (leakage)
    "pm25_city_mean", "pm25_city_median", "pm25_city_std", "pm25_city_p25",
    "pm25_city_p75", "pm25_city_p95", "active_station_count",
    # Other pollutants
    "pm10", "no", "no2", "nox", "nh3", "so2", "co", "o3",
    "benzene", "toluene", "xylene",
    # AOD / aerosol
    "aod", "aerosol", "optical_depth", "optical_thickness",
    # Legacy paths (string match on column names)
}

def d3_checksum() -> str:
    """Compute SHA-256 of the D3 dataset for reproducibility."""
    h = hashlib.sha256()
    with open(D3_DATASET, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
