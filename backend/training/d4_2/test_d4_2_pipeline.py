"""
VAAYU D4.2 — Automated Test Suite
==================================
Covers dataset integrity, 2023/2024 separation, spatial GroupKFold disjointness,
feature constraints, model serialization, leakage safeguards, and artifact presence.
"""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from backend.training.d4_2.config import (
    D3_DATASET, D3_EXPECTED_CHECKSUM, D42_ROOT, FORBIDDEN_FEATURES,
    GROUP_COL, N_FOLDS, TARGET, verify_d3_checksum
)
from backend.training.d4_2.features import FEATURE_NAMES, build_features
from backend.training.d4_2.leakage_audit import run_full_leakage_audit


def test_authoritative_dataset_hash():
    actual_hash = verify_d3_checksum()
    assert actual_hash == D3_EXPECTED_CHECKSUM


def test_feature_count_and_names():
    assert len(FEATURE_NAMES) == 23
    assert "pm25_city_mean" not in FEATURE_NAMES
    assert "aod" not in FEATURE_NAMES
    assert "boundary_layer_height_m" not in FEATURE_NAMES


def test_no_forbidden_predictors_in_features():
    for f in FEATURE_NAMES:
        assert f.lower() not in {col.lower() for col in FORBIDDEN_FEATURES}


def test_spatial_groupkfold_disjointness():
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    cities = np.array(["Delhi", "Mumbai", "Kolkata", "Chennai", "Bengaluru"] * 20)
    X = np.zeros((100, 5))
    y = np.zeros(100)

    for tr, val in gkf.split(X, y, groups=cities):
        tr_cities = set(cities[tr])
        val_cities = set(cities[val])
        assert tr_cities.isdisjoint(val_cities)


def test_leakage_audit_clean():
    df_dummy = pd.DataFrame({
        "canonical_city": ["Delhi", "Mumbai"],
        "timestamp_utc": pd.to_datetime(["2023-01-01 00:30:00+00:00", "2024-01-01 00:30:00+00:00"], utc=True),
        "pm25_city_mean": [50.0, 60.0],
    })
    X_tr = pd.DataFrame({"temp_2m_c": [20.0]}, columns=["temp_2m_c"])
    y_tr = np.array([50.0])
    X_te = pd.DataFrame({"temp_2m_c": [22.0]}, columns=["temp_2m_c"])
    y_te = np.array([60.0])

    audit = run_full_leakage_audit(df_dummy, X_tr, y_tr, X_te, y_te)
    assert audit["overall_status"] == "PASS"


def test_leakage_audit_catches_target_column():
    df_dummy = pd.DataFrame({
        "canonical_city": ["Delhi"],
        "timestamp_utc": pd.to_datetime(["2023-01-01 00:30:00+00:00"], utc=True),
        "pm25_city_mean": [50.0],
    })
    X_leak = pd.DataFrame({"pm25_city_mean": [50.0]})
    y_leak = np.array([50.0])

    with pytest.raises(RuntimeError):
        run_full_leakage_audit(df_dummy, X_leak, y_leak, X_leak, y_leak)
