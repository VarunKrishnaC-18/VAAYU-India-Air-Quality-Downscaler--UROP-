"""Contract tests for VAAYU D4.2 model artifacts and provenance."""

import json
import math
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
ML_DIR = ROOT / 'vaayu_ml'
D4_2_DIR = ML_DIR / 'd4_2'

# Authoritative D4.2 constants
EXPECTED_FEATURE_COUNT = 23
EXPECTED_MODEL_SHA256 = "9fcfe538253eda41626a5153c5fdb84eaaef3e93520d045ea3ce59b08536d2cb"
EXPECTED_SPATIAL_CV_R2 = 0.4819
EXPECTED_HOLDOUT_R2 = 0.5315
EXPECTED_HOLDOUT_RMSE = 30.92
EXPECTED_HOLDOUT_MAE = 18.70
EXPECTED_TOTAL_CELLS = 1095
EXPECTED_CITY_COUNT = 22


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


class TestFrozenModelArtifact:
    """Verify the D4.2 frozen LightGBM model loads correctly."""

    def test_model_loads(self):
        model_path = D4_2_DIR / 'models' / 'final_model.pkl'
        assert model_path.exists(), f"Frozen model not found at {model_path}"
        model = joblib.load(model_path)
        assert hasattr(model, 'predict')

    def test_model_is_lightgbm(self):
        model = joblib.load(D4_2_DIR / 'models' / 'final_model.pkl')
        assert type(model).__name__ == 'LGBMRegressor'

    def test_model_feature_count(self):
        model = joblib.load(D4_2_DIR / 'models' / 'final_model.pkl')
        features = list(getattr(model, 'feature_name_', []))
        assert len(features) == EXPECTED_FEATURE_COUNT, (
            f"Expected {EXPECTED_FEATURE_COUNT} features, got {len(features)}"
        )

    def test_model_sha256(self):
        import hashlib
        model_path = D4_2_DIR / 'models' / 'final_model.pkl'
        h = hashlib.sha256()
        with open(model_path, 'rb') as f:
            while chunk := f.read(8192):
                h.update(chunk)
        digest = h.hexdigest()
        assert digest == EXPECTED_MODEL_SHA256, (
            f"Model SHA-256 mismatch: got {digest}, expected {EXPECTED_MODEL_SHA256}"
        )

    def test_model_can_predict(self):
        import pandas as pd
        model = joblib.load(D4_2_DIR / 'models' / 'final_model.pkl')
        features = list(model.feature_name_)
        row = {f: 0.0 for f in features}
        # Use realistic values for key features
        row['temp_2m_c'] = 25.0
        row['humidity_pct'] = 60.0
        row['wind_speed_kmh'] = 10.0
        row['latitude'] = 28.6
        row['longitude'] = 77.2
        row['hour'] = 12
        row['month'] = 11
        df = pd.DataFrame([row], columns=features)
        pred = model.predict(df)
        assert len(pred) == 1
        assert math.isfinite(float(pred[0]))


class TestD42Metrics:
    """Verify D4.2 spatial CV and temporal holdout metrics."""

    def test_spatial_cv_metrics_exist(self):
        path = D4_2_DIR / 'metrics' / 'spatial_cv_metrics.json'
        assert path.exists()

    def test_spatial_cv_r2(self):
        metrics = load_json(D4_2_DIR / 'metrics' / 'spatial_cv_metrics.json')
        lgb = metrics['LightGBM']
        assert abs(lgb['mean_r2'] - EXPECTED_SPATIAL_CV_R2) < 0.001, (
            f"Spatial CV R² {lgb['mean_r2']} != expected {EXPECTED_SPATIAL_CV_R2}"
        )

    def test_holdout_metrics_exist(self):
        path = D4_2_DIR / 'metrics' / 'final_test_metrics.json'
        assert path.exists()

    def test_holdout_r2(self):
        metrics = load_json(D4_2_DIR / 'metrics' / 'final_test_metrics.json')
        assert abs(metrics['r2'] - EXPECTED_HOLDOUT_R2) < 0.001

    def test_holdout_rmse(self):
        metrics = load_json(D4_2_DIR / 'metrics' / 'final_test_metrics.json')
        assert abs(metrics['rmse'] - EXPECTED_HOLDOUT_RMSE) < 0.1

    def test_holdout_mae(self):
        metrics = load_json(D4_2_DIR / 'metrics' / 'final_test_metrics.json')
        assert abs(metrics['mae'] - EXPECTED_HOLDOUT_MAE) < 0.1

    def test_holdout_sample_count(self):
        metrics = load_json(D4_2_DIR / 'metrics' / 'final_test_metrics.json')
        assert metrics['n_samples'] == 173346

    def test_model_comparison_covers_three_algorithms(self):
        metrics = load_json(D4_2_DIR / 'metrics' / 'spatial_cv_metrics.json')
        assert 'LightGBM' in metrics
        assert 'XGBoost' in metrics
        assert 'RandomForest' in metrics

    def test_lightgbm_beats_xgboost_in_cv(self):
        metrics = load_json(D4_2_DIR / 'metrics' / 'spatial_cv_metrics.json')
        assert metrics['LightGBM']['mean_r2'] > metrics['XGBoost']['mean_r2']

    def test_lightgbm_beats_randomforest_in_cv(self):
        metrics = load_json(D4_2_DIR / 'metrics' / 'spatial_cv_metrics.json')
        assert metrics['LightGBM']['mean_r2'] > metrics['RandomForest']['mean_r2']


class TestD5SpatialArtifacts:
    """Verify D5 spatial inference outputs."""

    def test_geojson_exists(self):
        path = ML_DIR / 'd5' / 'spatial_outputs' / 'pm25_spatial_predictions.geojson'
        assert path.exists()

    def test_geojson_structure(self):
        path = ML_DIR / 'd5' / 'spatial_outputs' / 'pm25_spatial_predictions.geojson'
        geojson = load_json(path)
        assert geojson['type'] == 'FeatureCollection'
        assert 'features' in geojson

    def test_cell_count(self):
        path = ML_DIR / 'd5' / 'spatial_outputs' / 'pm25_spatial_predictions.geojson'
        geojson = load_json(path)
        assert len(geojson['features']) == EXPECTED_TOTAL_CELLS

    def test_every_cell_has_pm25(self):
        path = ML_DIR / 'd5' / 'spatial_outputs' / 'pm25_spatial_predictions.geojson'
        geojson = load_json(path)
        for feat in geojson['features']:
            # D5 uses 'predicted_pm25' as the field name
            pm25 = feat['properties'].get('predicted_pm25')
            assert pm25 is not None
            assert math.isfinite(float(pm25))
            assert float(pm25) >= 0

    def test_every_cell_has_support_flag(self):
        path = ML_DIR / 'd5' / 'spatial_outputs' / 'pm25_spatial_predictions.geojson'
        geojson = load_json(path)
        valid_flags = {'SUPPORTED', 'CAUTION', 'EXTRAPOLATION'}
        for feat in geojson['features']:
            flag = feat['properties'].get('support_flag')
            assert flag in valid_flags, f"Unknown support flag: {flag}"

    def test_support_counts(self):
        path = ML_DIR / 'd5' / 'spatial_outputs' / 'pm25_spatial_predictions.geojson'
        geojson = load_json(path)
        counts = {}
        for feat in geojson['features']:
            flag = feat['properties']['support_flag']
            counts[flag] = counts.get(flag, 0) + 1
        assert counts['SUPPORTED'] == 930
        assert counts['CAUTION'] == 143
        assert counts['EXTRAPOLATION'] == 22

    def test_city_predictions_exist(self):
        path = ML_DIR / 'd5' / 'city_predictions' / 'city_predictions.json'
        assert path.exists()

    def test_city_predictions_count(self):
        path = ML_DIR / 'd5' / 'city_predictions' / 'city_predictions.json'
        data = load_json(path)
        assert len(data) == EXPECTED_CITY_COUNT

    def test_city_predictions_fields(self):
        path = ML_DIR / 'd5' / 'city_predictions' / 'city_predictions.json'
        # D5 city predictions use 'canonical_city', 'predicted_pm25', 'observed_pm25'
        required = {'canonical_city', 'latitude', 'longitude', 'predicted_pm25'}
        for city in load_json(path):
            assert required <= city.keys()
            assert math.isfinite(float(city['predicted_pm25']))
            assert float(city['predicted_pm25']) >= 0


class TestStaticFrontendArtifacts:
    """Verify public/ JSON files served by the frontend are consistent."""

    def test_city_predictions_json_exists(self):
        path = ROOT / 'public' / 'vaayu_ml' / 'city_predictions.json'
        assert path.exists()

    def test_city_predictions_city_count(self):
        path = ROOT / 'public' / 'vaayu_ml' / 'city_predictions.json'
        data = load_json(path)
        assert len(data) == EXPECTED_CITY_COUNT

    def test_spatial_map_geojson_exists(self):
        path = ROOT / 'public' / 'vaayu_ml' / 'spatial_map.geojson'
        assert path.exists()

    def test_spatial_map_cell_count(self):
        path = ROOT / 'public' / 'vaayu_ml' / 'spatial_map.geojson'
        geojson = load_json(path)
        assert len(geojson['features']) == EXPECTED_TOTAL_CELLS

    def test_model_metrics_json_exists(self):
        path = ROOT / 'public' / 'vaayu_ml' / 'model_metrics.json'
        assert path.exists()

    def test_feature_importance_json_exists(self):
        path = ROOT / 'public' / 'vaayu_ml' / 'feature_importance.json'
        assert path.exists()


class TestApiRegistration:
    """Verify FastAPI backend registers the correct D4.2 endpoints."""

    def test_api_routes_registered(self):
        import backend.main as backend
        paths = {route.path for route in backend.app.routes}
        required = {'/predict', '/cities', '/map', '/metrics', '/api/health'}
        assert required <= paths

    def test_api_model_version(self):
        import backend.main as backend
        assert backend.MODEL_VERSION == 'D4.2-LightGBM'

    def test_api_expected_feature_count(self):
        import backend.main as backend
        assert backend.EXPECTED_FEATURE_COUNT == EXPECTED_FEATURE_COUNT

    def test_api_expected_sha256(self):
        import backend.main as backend
        assert backend.EXPECTED_MODEL_SHA256 == EXPECTED_MODEL_SHA256
