"""
Unit and Integration Tests for VAAYU D4.1 Pipeline
===================================================
Tests configuration, feature transformations, leakage safeguards,
BLH data integrity, and spatial CV partition disjointness.
"""
import hashlib
import numpy as np
import pandas as pd
import pytest

from backend.training.d4_1.config import (
    CITY_COORDS, D3_DATASET, D3_EXPECTED_CHECKSUM, FORBIDDEN_FEATURES,
    N_FOLDS, TARGET, verify_d3_unchanged
)
from backend.training.d4_1.data_enrichment import validate_blh
from backend.training.d4_1.features import (
    EXPERIMENT_FEATURES, _specific_humidity, build_features, leakage_audit
)


def test_d3_checksum():
    """Verify D3 authoritative dataset has not been modified."""
    h = verify_d3_unchanged()
    assert h == D3_EXPECTED_CHECKSUM


def test_city_coords_count():
    """Ensure all 22 canonical cities are defined with valid lat/lons."""
    assert len(CITY_COORDS) == 22
    for city, coords in CITY_COORDS.items():
        assert 6.0 <= coords["lat"] <= 38.0
        assert 68.0 <= coords["lon"] <= 98.0


def test_specific_humidity_physics():
    """Test thermodynamic specific humidity formula."""
    td = pd.Series([10.0, 20.0, 25.0])
    p = pd.Series([1013.25, 1000.0, 950.0])
    q = _specific_humidity(td, p)

    # Specific humidity in temperate/tropical conditions is typically 5-25 g/kg
    assert len(q) == 3
    assert not q.isna().any()
    assert (q > 0.0).all()
    assert (q < 40.0).all()
    # Higher dew point must produce higher specific humidity
    assert q.iloc[2] > q.iloc[0]


def test_blh_validation_logic():
    """Test BLH validator catches invalid ranges and duplicates."""
    df_good = pd.DataFrame({
        "timestamp_utc": pd.date_range("2023-01-01", periods=10, freq="h", tz="UTC"),
        "canonical_city": ["Delhi"] * 10,
        "boundary_layer_height_m": [150.0] * 10,
    })
    res_good = validate_blh(df_good)
    assert res_good["status"] == "FAIL"  # Should fail year coverage check because only 10 hours in 2023

    # Check negative values trigger issue
    df_bad = df_good.copy()
    df_bad["boundary_layer_height_m"] = -10.0
    res_bad = validate_blh(df_bad)
    assert any("negative" in issue for issue in res_bad["issues"])


def test_experiment_feature_counts():
    """Verify feature counts for all D4.1 experiments."""
    assert len(EXPERIMENT_FEATURES["BASE"]) == 23
    assert len(EXPERIMENT_FEATURES["A"]) == 23
    assert len(EXPERIMENT_FEATURES["B"]) == 24
    assert len(EXPERIMENT_FEATURES["C"]) == 23
    assert len(EXPERIMENT_FEATURES["D"]) == 24

    assert "boundary_layer_height_m" in EXPERIMENT_FEATURES["B"]
    assert "boundary_layer_height_m" in EXPERIMENT_FEATURES["D"]
    assert "specific_humidity_gkg" in EXPERIMENT_FEATURES["C"]
    assert "specific_humidity_gkg" in EXPERIMENT_FEATURES["D"]
    assert "dew_point_depression" not in EXPERIMENT_FEATURES["C"]
    assert "dew_point_depression" not in EXPERIMENT_FEATURES["D"]


def test_leakage_audit_catches_target():
    """Verify leakage audit raises RuntimeError when target or forbidden feature leaks."""
    df_leak = pd.DataFrame({
        "temp_2m_c": [25.0, 26.0],
        "pm25_city_mean": [55.0, 60.0],  # Forbidden column
    })
    target = pd.Series([55.0, 60.0])

    with pytest.raises(RuntimeError):
        leakage_audit(df_leak, target, "TEST")


def test_spatial_groupkfold_disjointness():
    """Verify that train and validation folds never share cities."""
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    cities = np.array(["Delhi", "Mumbai", "Bengaluru", "Kolkata", "Chennai"] * 20)
    X = np.zeros((100, 2))
    y = np.zeros(100)

    for trn_idx, val_idx in gkf.split(X, y, groups=cities):
        trn_cities = set(cities[trn_idx])
        val_cities = set(cities[val_idx])
        assert trn_cities.isdisjoint(val_cities)
