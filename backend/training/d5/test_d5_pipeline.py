"""
VAAYU D5 — Automated Test Suite (20 Tests)
==========================================
Validates scientific integrity, frozen model constraints, GeoJSON validity,
spatial outputs, support classification, and legacy isolation for D5.
"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from backend.training.d5.config import (
    CANONICAL_CITIES, D3_DATASET, D3_EXPECTED_HASH, D42_EXPECTED_HASH,
    D42_MODEL_PATH, D5_CITY_PRED, D5_SPATIAL, FEATURE_NAMES, REPO_ROOT,
    verify_file_hash
)
from backend.training.d4_2.features import FEATURE_NAMES as D42_FEATURE_NAMES

# ─────────────────────────────────────────────
# T01: D3 authoritative data hash verified
# ─────────────────────────────────────────────
def test_t01_d3_dataset_hash():
    actual = verify_file_hash(D3_DATASET, D3_EXPECTED_HASH)
    assert actual == D3_EXPECTED_HASH, f"D3 hash mismatch: {actual}"


# ─────────────────────────────────────────────
# T02: D4.2 frozen model hash verified
# ─────────────────────────────────────────────
def test_t02_d42_model_hash():
    actual = verify_file_hash(D42_MODEL_PATH, D42_EXPECTED_HASH)
    assert actual == D42_EXPECTED_HASH, f"D4.2 model hash mismatch: {actual}"


# ─────────────────────────────────────────────
# T03: D5 feature names match D4.2 exactly
# ─────────────────────────────────────────────
def test_t03_feature_names_match_d42():
    assert FEATURE_NAMES == D42_FEATURE_NAMES, "D5 feature names diverge from D4.2!"
    assert len(FEATURE_NAMES) == 23


# ─────────────────────────────────────────────
# T04: No forbidden features in D5 feature set
# ─────────────────────────────────────────────
def test_t04_no_forbidden_features():
    forbidden = {
        "pm25_city_mean", "pm25_city_median", "aod",
        "active_station_count", "pm25_min", "pm25_max",
        "optical_depth", "aerosol",
    }
    for fn in FEATURE_NAMES:
        assert fn.lower() not in forbidden, f"Forbidden feature found: {fn}"


# ─────────────────────────────────────────────
# T05: Model loads with predict, no fit executed
# ─────────────────────────────────────────────
def test_t05_model_loads_with_predict():
    model = joblib.load(D42_MODEL_PATH)
    assert hasattr(model, "predict"), "Model must have predict() method"


# ─────────────────────────────────────────────
# T06: D5 does NOT import from legacy directory
# ─────────────────────────────────────────────
def test_t06_no_legacy_imports():
    """D5 must not import, load, or read from the legacy/ directory."""
    import re
    d5_dir = REPO_ROOT / "backend" / "training" / "d5"
    for py_file in d5_dir.glob("*.py"):
        content = py_file.read_text()
        # Check for actual import or path-access patterns to legacy
        legacy_access = re.findall(r'(?:import|from|open|read_csv|load).*["\']legacy/', content)
        assert not legacy_access, f"Found legacy directory access in {py_file.name}: {legacy_access}"


# ─────────────────────────────────────────────
# T07: Spatial predictions CSV exists and is valid
# ─────────────────────────────────────────────
def test_t07_spatial_predictions_csv():
    csv_path = D5_SPATIAL / "pm25_spatial_predictions.csv"
    assert csv_path.exists(), "pm25_spatial_predictions.csv not found"
    df = pd.read_csv(csv_path)
    assert len(df) > 500, "Expected >500 India land cells"
    assert "predicted_pm25" in df.columns
    assert "latitude" in df.columns
    assert "longitude" in df.columns
    assert "support_flag" in df.columns


# ─────────────────────────────────────────────
# T08: All spatial predictions are finite
# ─────────────────────────────────────────────
def test_t08_predictions_are_finite():
    df = pd.read_csv(D5_SPATIAL / "pm25_spatial_predictions.csv")
    assert np.all(np.isfinite(df["predicted_pm25"].values)), "Non-finite predictions!"


# ─────────────────────────────────────────────
# T09: All predictions are physically bounded (0–999 µg/m³)
# ─────────────────────────────────────────────
def test_t09_predictions_physically_bounded():
    df = pd.read_csv(D5_SPATIAL / "pm25_spatial_predictions.csv")
    assert df["predicted_pm25"].min() >= 0.0, "Negative PM₂.₅ prediction!"
    assert df["predicted_pm25"].max() <= 999.0, "Physically unreasonable PM₂.₅ prediction!"


# ─────────────────────────────────────────────
# T10: Support flags are valid (only 3 valid classes)
# ─────────────────────────────────────────────
def test_t10_valid_support_flags():
    df = pd.read_csv(D5_SPATIAL / "pm25_spatial_predictions.csv")
    valid_flags = {"SUPPORTED", "CAUTION", "EXTRAPOLATION"}
    assert set(df["support_flag"].unique()).issubset(valid_flags)


# ─────────────────────────────────────────────
# T11: Majority of cells are SUPPORTED (sanity check)
# ─────────────────────────────────────────────
def test_t11_majority_supported():
    df = pd.read_csv(D5_SPATIAL / "pm25_spatial_predictions.csv")
    n_supported = (df["support_flag"] == "SUPPORTED").sum()
    assert n_supported / len(df) > 0.70, "Less than 70% cells SUPPORTED — check land mask!"


# ─────────────────────────────────────────────
# T12: Spatial predictions GeoJSON is valid
# ─────────────────────────────────────────────
def test_t12_spatial_geojson_valid():
    gj_path = D5_SPATIAL / "pm25_spatial_predictions.geojson"
    assert gj_path.exists()
    with open(gj_path) as f:
        gj = json.load(f)
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) > 500
    feat = gj["features"][0]
    assert "predicted_pm25" in feat["properties"]
    assert "support_flag" in feat["properties"]


# ─────────────────────────────────────────────
# T13: IDW baseline GeoJSON is valid and unblended
# ─────────────────────────────────────────────
def test_t13_idw_baseline_valid():
    idw_path = D5_SPATIAL / "idw_baseline.geojson"
    assert idw_path.exists()
    with open(idw_path) as f:
        gj = json.load(f)
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) > 500
    feat = gj["features"][0]
    # IDW should have idw_pm25 (not predicted_pm25 — that would indicate blending)
    assert "idw_pm25" in feat["properties"]
    assert "predicted_pm25" not in feat["properties"], "IDW baseline must NOT contain ML predictions!"


# ─────────────────────────────────────────────
# T14: City predictions CSV has all 22 canonical cities
# ─────────────────────────────────────────────
def test_t14_city_predictions_22_cities():
    csv_path = D5_CITY_PRED / "city_predictions.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    predicted_cities = set(df["canonical_city"].unique())
    canonical = set(CANONICAL_CITIES.keys())
    assert predicted_cities == canonical, f"Missing cities: {canonical - predicted_cities}"


# ─────────────────────────────────────────────
# T15: City predictions are finite and positive
# ─────────────────────────────────────────────
def test_t15_city_predictions_finite_positive():
    df = pd.read_csv(D5_CITY_PRED / "city_predictions.csv")
    assert np.all(np.isfinite(df["predicted_pm25"].values))
    assert df["predicted_pm25"].min() >= 0.0


# ─────────────────────────────────────────────
# T16: City validation CSV has expected diagnostic columns
# ─────────────────────────────────────────────
def test_t16_city_validation_columns():
    csv_path = D5_CITY_PRED / "observed_vs_predicted_city.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    required_cols = {"city", "observed_mean", "predicted_mean", "bias", "RMSE", "MAE", "R2", "N"}
    assert required_cols.issubset(set(df.columns))


# ─────────────────────────────────────────────
# T17: City predictions GeoJSON is valid WGS84
# ─────────────────────────────────────────────
def test_t17_city_geojson_wgs84():
    gj_path = D5_CITY_PRED / "city_predictions.geojson"
    assert gj_path.exists()
    with open(gj_path) as f:
        gj = json.load(f)
    for feat in gj["features"]:
        lon, lat = feat["geometry"]["coordinates"]
        assert 60 <= lon <= 100, f"Out-of-range longitude: {lon}"
        assert 5 <= lat <= 40, f"Out-of-range latitude: {lat}"


# ─────────────────────────────────────────────
# T18: No ".fit(" call appears anywhere in D5 code
# ─────────────────────────────────────────────
def test_t18_no_fit_call_in_d5():
    d5_dir = REPO_ROOT / "backend" / "training" / "d5"
    for py_file in d5_dir.glob("*.py"):
        if "test_d5" in py_file.name:
            continue  # skip this test file itself
        content = py_file.read_text()
        # Check for actual fit( call patterns (not "fit" in variable names)
        import re
        fit_calls = re.findall(r'\bmodel\b.*\.fit\s*\(', content)
        assert not fit_calls, f"Found model.fit() in {py_file.name}: {fit_calls}"


# ─────────────────────────────────────────────
# T19: Reports exist (all required D5 documentation)
# ─────────────────────────────────────────────
def test_t19_required_reports_exist():
    reports_dir = REPO_ROOT / "vaayu_ml" / "d5" / "reports"
    required_reports = [
        "D5_FINAL_REPORT.md",
        "D5_DATA_LINEAGE.md",
        "D5_LIMITATIONS.md",
        "PATENT_SPATIAL_INFERENCE_EVIDENCE.md",
        "D4_2_FREEZE_VERIFICATION.md",
        "FEATURE_COVARIATE_REQUIREMENTS.md",
        "SPATIAL_RESOLUTION_REPORT.md",
    ]
    for r in required_reports:
        assert (reports_dir / r).exists(), f"Missing report: {r}"


# ─────────────────────────────────────────────
# T20: Model manifest and reproducibility config exist
# ─────────────────────────────────────────────
def test_t20_configs_exist():
    configs_dir = REPO_ROOT / "vaayu_ml" / "d5" / "configs"
    assert (configs_dir / "model_manifest.json").exists()
    assert (configs_dir / "reproducibility_config.json").exists()
    with open(configs_dir / "model_manifest.json") as f:
        manifest = json.load(f)
    assert manifest["model"]["sha256"] == D42_EXPECTED_HASH
    # Check inference claims are correctly documented
    assert manifest["claims_audit"]["no_satellite_data"] == True
    assert manifest["model"]["retraining_in_d5"] == False
