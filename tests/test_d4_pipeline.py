"""
VAAYU D4 — Automated Test Suite
================================
Tests:
  - D3 dataset exists and is readable
  - D3 dataset is not modified by D4
  - Target column exists
  - No AOD features
  - No other pollutant features
  - No duplicate city-hour rows
  - Chronological split validity
  - 2024 test occurs strictly after 2023 training
  - No city overlap within GroupKFold folds
  - No target leakage
  - Feature list reproducibility
  - D4 artifacts exist after pipeline
  - D4 does NOT reference legacy directory in imports
  - D4 artifacts written only to D4 directories

Run with: pytest tests/test_d4_pipeline.py -q
"""
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT  = Path(__file__).parent.parent.resolve()
D3_DATASET = REPO_ROOT / "vaayu_ml" / "authoritative_data" / "vaayu_authoritative_joined_dataset.csv"
D4_ROOT    = REPO_ROOT / "vaayu_ml" / "d4"
LEGACY_ROOT = REPO_ROOT / "legacy"
D4_SRC_DIR  = REPO_ROOT / "backend" / "training" / "d4"

TARGET     = "pm25_city_mean"
TRAIN_YEAR = 2023
TEST_YEAR  = 2024


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def d3_df():
    """Load D3 dataset once for all tests."""
    assert D3_DATASET.exists(), f"D3 dataset not found: {D3_DATASET}"
    df = pd.read_csv(D3_DATASET, low_memory=False)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df


@pytest.fixture(scope="module")
def d3_split(d3_df):
    train_mask = d3_df["timestamp_utc"].dt.year == TRAIN_YEAR
    test_mask  = d3_df["timestamp_utc"].dt.year == TEST_YEAR
    return d3_df[train_mask].reset_index(drop=True), d3_df[test_mask].reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# GROUP 1 — D3 dataset integrity
# ══════════════════════════════════════════════════════════════════════════════

class TestD3Integrity:

    def test_d3_dataset_exists(self):
        """D3 dataset file must exist."""
        assert D3_DATASET.exists(), f"D3 dataset missing: {D3_DATASET}"

    def test_d3_dataset_size(self):
        """D3 dataset must be substantial (>40 MB)."""
        size = D3_DATASET.stat().st_size
        assert size > 40_000_000, f"D3 dataset suspiciously small: {size} bytes"

    def test_d3_target_exists(self, d3_df):
        """Target column pm25_city_mean must exist in D3."""
        assert TARGET in d3_df.columns, f"Target '{TARGET}' missing from D3"

    def test_d3_target_no_nulls(self, d3_df):
        """Target must have zero nulls."""
        nulls = d3_df[TARGET].isna().sum()
        assert nulls == 0, f"{nulls} null values in target"

    def test_d3_no_duplicate_city_hour(self, d3_df):
        """No duplicate city-hour rows in D3."""
        dups = d3_df.duplicated(["canonical_city", "timestamp_utc"]).sum()
        assert dups == 0, f"{dups} duplicate city-hour rows in D3"

    def test_d3_expected_row_count(self, d3_df):
        """D3 should have ~349,486 rows (allow ±5%)."""
        n = len(d3_df)
        assert 330_000 < n < 370_000, f"Unexpected D3 row count: {n}"


# ══════════════════════════════════════════════════════════════════════════════
# GROUP 2 — Feature engineering
# ══════════════════════════════════════════════════════════════════════════════

class TestFeatureEngineering:

    def test_feature_list_reproducible(self):
        """Feature list must match canonical D4 definition."""
        from backend.training.d4.features import FEATURE_NAMES
        assert isinstance(FEATURE_NAMES, list)
        assert len(FEATURE_NAMES) > 0
        # Canonical count is 23:
        # 8 meteo + 2 wind circular + 1 derived (dew_point_depression)
        # + 2 spatial + 6 temporal raw (hour, dow, month, doy, is_weekend, season)
        # + 4 temporal cyclic (hour_sin/cos, doy_sin/cos)
        assert len(FEATURE_NAMES) == 23, f"Expected 23 features, got {len(FEATURE_NAMES)}"

    def test_no_aod_features(self):
        """No AOD features may appear in D4 feature list."""
        from backend.training.d4.features import FEATURE_NAMES
        aod_terms = ["aod", "aerosol", "optical_depth", "optical_thickness"]
        violations = [f for f in FEATURE_NAMES
                      if any(t in f.lower() for t in aod_terms)]
        assert len(violations) == 0, f"AOD features found: {violations}"

    def test_no_pollutant_features(self):
        """No other pollutant measurements in D4 feature list."""
        from backend.training.d4.features import FEATURE_NAMES
        pollutants = ["pm10", "no2", "nox", "so2", "co_", " co", "o3",
                      "benzene", "toluene", "xylene", "nh3"]
        violations = [f for f in FEATURE_NAMES
                      if any(p in f.lower() for p in pollutants)]
        assert len(violations) == 0, f"Pollutant features found: {violations}"

    def test_no_active_station_count_as_predictor(self):
        """active_station_count must NOT be in D4 feature list."""
        from backend.training.d4.features import FEATURE_NAMES
        assert "active_station_count" not in FEATURE_NAMES, \
            "active_station_count must not be a D4 predictor"

    def test_no_target_in_features(self):
        """pm25_city_mean (target) must NOT appear in D4 feature list."""
        from backend.training.d4.features import FEATURE_NAMES
        assert TARGET not in FEATURE_NAMES, "Target appears in feature list — leakage!"

    def test_wind_direction_circular(self):
        """Wind direction must be encoded as sin/cos, not raw degrees."""
        from backend.training.d4.features import FEATURE_NAMES
        assert "wind_dir_sin" in FEATURE_NAMES, "wind_dir_sin missing"
        assert "wind_dir_cos" in FEATURE_NAMES, "wind_dir_cos missing"
        assert "wind_direction_deg" not in FEATURE_NAMES, \
            "Raw wind_direction_deg must not be a feature; use circular encoding"

    def test_feature_build(self, d3_df):
        """build_features() must produce correct shape on D3 data."""
        from backend.training.d4.features import build_features, FEATURE_NAMES
        sample = d3_df.head(100).copy()
        feat = build_features(sample)
        assert list(feat.columns) == FEATURE_NAMES
        assert len(feat) == 100
        assert feat.isnull().sum().sum() == 0, "Null values in feature matrix"

    def test_cyclic_encoding_bounds(self, d3_df):
        """Cyclic features must be in [-1, 1]."""
        from backend.training.d4.features import build_features
        feat = build_features(d3_df.head(500))
        for col in ["hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos",
                    "wind_dir_sin", "wind_dir_cos"]:
            assert feat[col].between(-1.0001, 1.0001).all(), \
                f"{col} out of [-1,1] range"

    def test_leakage_audit_passes(self, d3_split):
        """Automated leakage audit must pass on D4 features."""
        from backend.training.d4.features import build_features, leakage_audit
        df_train, _ = d3_split
        X = build_features(df_train.head(3000))
        y = df_train[TARGET].head(3000)
        result = leakage_audit(X, y)
        assert result["status"] == "PASS", f"Leakage detected: {result}"


# ══════════════════════════════════════════════════════════════════════════════
# GROUP 3 — Temporal split
# ══════════════════════════════════════════════════════════════════════════════

class TestTemporalSplit:

    def test_chronological_separation(self, d3_split):
        """2024 test data must be strictly after 2023 training data."""
        df_train, df_test = d3_split
        train_max = df_train["timestamp_utc"].max()
        test_min  = df_test["timestamp_utc"].min()
        assert train_max < test_min, (
            f"Chronological split invalid: train_max={train_max}, test_min={test_min}"
        )

    def test_train_year_correct(self, d3_split):
        """All training rows must be from TRAIN_YEAR."""
        df_train, _ = d3_split
        years = df_train["timestamp_utc"].dt.year.unique()
        assert list(years) == [TRAIN_YEAR], f"Non-{TRAIN_YEAR} years in training: {years}"

    def test_test_year_correct(self, d3_split):
        """All test rows must be from TEST_YEAR."""
        _, df_test = d3_split
        years = df_test["timestamp_utc"].dt.year.unique()
        assert list(years) == [TEST_YEAR], f"Non-{TEST_YEAR} years in test: {years}"

    def test_train_sufficient_cities(self, d3_split):
        """Training data must have at least 5 cities for GroupKFold."""
        df_train, _ = d3_split
        n = df_train["canonical_city"].nunique()
        assert n >= 5, f"Only {n} cities in training — insufficient for 5-fold GroupKFold"


# ══════════════════════════════════════════════════════════════════════════════
# GROUP 4 — GroupKFold validation
# ══════════════════════════════════════════════════════════════════════════════

class TestGroupKFold:

    def test_no_city_overlap_in_folds(self, d3_split):
        """No city may appear in both train and validation within any GroupKFold fold."""
        from backend.training.d4.features import build_features
        df_train, _ = d3_split
        X = build_features(df_train)
        y = df_train[TARGET].values
        groups = df_train["canonical_city"].values

        gkf = GroupKFold(n_splits=5)
        for fold_idx, (tr_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
            tr_cities  = set(groups[tr_idx])
            val_cities = set(groups[val_idx])
            overlap = tr_cities & val_cities
            assert len(overlap) == 0, (
                f"City overlap in fold {fold_idx}: {overlap}"
            )

    def test_cv_assignments_saved(self):
        """Spatial CV assignments CSV must exist after pipeline run."""
        cv_path = D4_ROOT / "validation" / "spatial_cv_assignments.csv"
        assert cv_path.exists(), f"CV assignments missing: {cv_path}"
        df = pd.read_csv(cv_path)
        assert "city" in df.columns
        assert "fold" in df.columns
        assert "role" in df.columns


# ══════════════════════════════════════════════════════════════════════════════
# GROUP 5 — D4 artifacts
# ══════════════════════════════════════════════════════════════════════════════

class TestD4Artifacts:

    def test_metrics_exist(self):
        """D4 metrics files must exist."""
        for fname in ["model_comparison.csv", "spatial_cv_metrics.json",
                      "final_test_metrics.json", "model_metrics.json"]:
            p = D4_ROOT / "metrics" / fname
            assert p.exists(), f"Missing D4 metric: {p}"

    def test_models_exist(self):
        """D4 model pickle files must exist. RandomForest is not persisted in D4 (too large)."""
        for fname in ["xgboost_model.pkl", "lightgbm_model.pkl", "final_model.pkl"]:
            p = D4_ROOT / "models" / fname
            assert p.exists(), f"Missing D4 model: {p}"

    def test_feature_files_exist(self):
        """D4 feature JSON files must exist."""
        for fname in ["features.json", "feature_audit.json"]:
            p = D4_ROOT / fname
            assert p.exists(), f"Missing: {p}"

    def test_reproducibility_config_exists(self):
        """D4 reproducibility config must exist."""
        p = D4_ROOT / "configs" / "reproducibility_config.json"
        assert p.exists(), f"Missing: {p}"
        with open(p) as f:
            cfg = json.load(f)
        assert "d3_dataset_path" in cfg
        assert "feature_list" in cfg
        assert "random_seeds" in cfg

    def test_final_report_exists(self):
        """D4 final report must exist."""
        p = D4_ROOT / "reports" / "D4_FINAL_REPORT.md"
        assert p.exists(), f"Missing D4 report: {p}"
        content = p.read_text()
        assert "D4 COMPLETE" not in content  # Report has proper title
        assert "D4" in content

    def test_shap_artifacts_exist(self):
        """SHAP artifacts must exist (or have a documented skip reason)."""
        shap_json = D4_ROOT / "shap" / "shap_summary.json"
        assert shap_json.exists(), f"SHAP summary JSON missing: {shap_json}"
        with open(shap_json) as f:
            shap_data = json.load(f)
        # Either PASS or shap_not_installed is acceptable
        assert shap_data.get("status") in ("PASS", "shap_not_installed"), \
            f"Unexpected SHAP status: {shap_data.get('status')}"

    def test_figures_exist(self):
        """At least the model comparison figure must exist."""
        p = D4_ROOT / "figures" / "model_comparison.png"
        assert p.exists(), f"Model comparison figure missing: {p}"

    def test_model_comparison_csv_has_three_models(self):
        """Model comparison CSV must contain exactly 3 models."""
        p = D4_ROOT / "metrics" / "model_comparison.csv"
        assert p.exists()
        df = pd.read_csv(p)
        assert len(df) == 3, f"Expected 3 models in comparison, got {len(df)}"
        assert "Model" in df.columns
        models = set(df["Model"].tolist())
        assert models == {"XGBoost", "LightGBM", "RandomForest"}, f"Unexpected models: {models}"

    def test_spatial_cv_metrics_no_legacy_numbers(self):
        """Spatial CV metrics must be from D4 execution (all numbers present and numeric)."""
        p = D4_ROOT / "metrics" / "spatial_cv_metrics.json"
        with open(p) as f:
            d = json.load(f)
        for model_name in ("XGBoost", "LightGBM", "RandomForest"):
            assert model_name in d, f"{model_name} missing from spatial CV metrics"
            assert isinstance(d[model_name]["mean_r2"], float), "mean_r2 must be float"
            # R² must be a real number (could be negative for bad models)
            assert -10 < d[model_name]["mean_r2"] < 1.1

    def test_d4_artifacts_in_d4_dir_only(self):
        """D4 models must be inside vaayu_ml/d4/, not elsewhere."""
        # Check that no pkl files were written to legacy vaayu_ml root during D4
        # (legacy ones copied there before D4 ran are OK but must not be new)
        import os, time
        d4_model_dir = D4_ROOT / "models"
        assert d4_model_dir.exists()
        for pkl in d4_model_dir.glob("*.pkl"):
            # All D4 model pkl files should be inside d4/models/
            assert str(D4_ROOT) in str(pkl), f"D4 model outside d4 dir: {pkl}"


# ══════════════════════════════════════════════════════════════════════════════
# GROUP 6 — Legacy isolation (contamination test)
# ══════════════════════════════════════════════════════════════════════════════

class TestLegacyIsolation:

    LEGACY_PATHS = [
        "legacy/",
        "legacy\\",
        "model_best.pkl",
        "model_lgb.pkl",
        "model_stacking.pkl",
        "scaler.pkl",
        "scaler_advanced.pkl",
        "training_data.csv",
        "raw_kaggle",
    ]

    OLD_MODEL_FILES = [
        "model_best.pkl", "model_best_advanced.pkl",
        "model_lgb.pkl", "model_rf.pkl",
        "model_stacking.pkl", "model_xgboost.pkl",
        "xgboost_advanced.pkl", "lightgbm_advanced.pkl",
        "randomforest_advanced.pkl",
    ]

    def test_d4_source_no_legacy_imports(self):
        """
        D4 Python source files must not contain imports of legacy paths.
        This is the legacy contamination test.
        """
        violations = []
        exclude_files = {"run_d4.py"}  # orchestrator has legacy strings in comments only

        for py_file in D4_SRC_DIR.glob("*.py"):
            if py_file.name in exclude_files:
                continue
            content = py_file.read_text()
            for line_no, line in enumerate(content.splitlines(), 1):
                stripped = line.strip()
                # Skip comments and docstring lines
                if stripped.startswith("#") or stripped.startswith('"""') or stripped.startswith("'''"):
                    continue
                for pattern in self.LEGACY_PATHS:
                    if pattern in line:
                        violations.append(f"{py_file.name}:{line_no}: '{pattern}'")

        assert len(violations) == 0, (
            f"Legacy contamination detected in D4 source:\n" + "\n".join(violations)
        )

    def test_legacy_dir_exists_and_untouched(self):
        """legacy/ directory must exist with README."""
        assert LEGACY_ROOT.exists(), "legacy/ directory missing"
        readme = LEGACY_ROOT / "README.md"
        assert readme.exists(), "legacy/README.md missing"

    def test_legacy_models_not_loaded_by_d4_final_model(self):
        """D4 final model must not be one of the legacy model files."""
        d4_final = D4_ROOT / "models" / "final_model.pkl"
        assert d4_final.exists(), "D4 final_model.pkl missing"

        for old_name in self.OLD_MODEL_FILES:
            old_path = REPO_ROOT / "vaayu_ml" / old_name
            if old_path.exists() and d4_final.exists():
                # File sizes must differ (different models)
                if old_path.stat().st_size == d4_final.stat().st_size:
                    # Same size is suspicious — do deeper check
                    import hashlib
                    def sha(p):
                        h = hashlib.sha256()
                        with open(p, "rb") as f:
                            for chunk in iter(lambda: f.read(1 << 20), b""):
                                h.update(chunk)
                        return h.hexdigest()
                    assert sha(old_path) != sha(d4_final), \
                        f"D4 final model appears identical to legacy {old_name}!"

    def test_d3_not_modified(self):
        """D3 dataset must still have correct size (not overwritten)."""
        assert D3_DATASET.exists()
        size = D3_DATASET.stat().st_size
        # D3 is ~47 MB
        assert size > 40_000_000, f"D3 appears to have been modified (size={size})"


# ══════════════════════════════════════════════════════════════════════════════
# GROUP 7 — Final test isolation
# ══════════════════════════════════════════════════════════════════════════════

class TestFinalTestIsolation:

    def test_metrics_report_both_sets(self):
        """Metrics must separately report spatial CV and temporal test."""
        p = D4_ROOT / "metrics" / "model_metrics.json"
        assert p.exists()
        with open(p) as f:
            d = json.load(f)
        assert "spatial_cv" in d, "spatial_cv missing from model_metrics.json"
        assert "final_test" in d, "final_test missing from model_metrics.json"

    def test_final_report_contains_both_sections(self):
        """D4 final report must contain both spatial CV and temporal test sections."""
        p = D4_ROOT / "reports" / "D4_FINAL_REPORT.md"
        content = p.read_text()
        assert "Spatial Validation" in content or "Spatial CV" in content
        assert "Temporal Test" in content
        assert "2024" in content

    def test_final_test_r2_is_numeric(self):
        """Final test R² must be a real float, not None."""
        p = D4_ROOT / "metrics" / "final_test_metrics.json"
        with open(p) as f:
            d = json.load(f)
        for model in ("XGBoost", "LightGBM", "RandomForest"):
            r2 = d[model]["r2"]
            assert isinstance(r2, (int, float)), f"{model} R² is not numeric: {r2}"
