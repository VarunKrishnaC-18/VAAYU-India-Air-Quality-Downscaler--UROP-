"""Contract tests for current VAAYU artifacts and model provenance."""

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
ML_DIR = ROOT / 'vaayu_ml'
FEATURES = json.loads((ML_DIR / 'features.json').read_text())


def load_json(name: str):
    return json.loads((ML_DIR / name).read_text())


def assert_metric_block(metric_block: dict) -> None:
    for metric_name in ('r2', 'rmse', 'mae'):
        value = metric_block[metric_name]
        assert isinstance(value, (int, float))
        assert math.isfinite(value)
    assert metric_block['rmse'] >= 0
    assert metric_block['mae'] >= 0


class TestModelMetrics:
    def test_baseline_metrics_have_current_structure(self):
        metrics = load_json('model_metrics.json')
        assert metrics['best_model'] in metrics['models']
        assert set(metrics['models']) == {'XGBoost', 'LightGBM', 'RandomForest'}
        assert metrics['dataset']['n_features'] == len(FEATURES)
        for model_metrics in metrics['models'].values():
            assert_metric_block(model_metrics['train'])
            assert_metric_block(model_metrics['test'])

    def test_advanced_metrics_have_current_structure(self):
        metrics = load_json('advanced_model_metrics.json')
        assert metrics['best_model'] in metrics['models']
        assert metrics['dataset']['n_features'] == len(FEATURES)
        assert metrics['dataset']['spatial_groups'] > 1
        for model_metrics in metrics['models'].values():
            assert_metric_block(model_metrics['train'])
            assert_metric_block(model_metrics['test'])

    def test_best_model_selection_matches_test_r2(self):
        for filename in ('model_metrics.json', 'advanced_model_metrics.json'):
            metrics = load_json(filename)
            best_name = max(metrics['models'], key=lambda name: metrics['models'][name]['test']['r2'])
            assert metrics['best_model'] == best_name


class TestFeatureMetadata:
    def test_authoritative_feature_list(self):
        assert len(FEATURES) == 27
        assert len(set(FEATURES)) == len(FEATURES)
        scaler_features = joblib.load(ML_DIR / 'scaler_advanced.pkl').feature_names_in_.tolist()
        assert FEATURES == scaler_features


class TestSpatialArtifact:
    def test_current_spatial_metadata_and_features(self):
        geojson = load_json('spatial_map.geojson')
        assert geojson['type'] == 'FeatureCollection'
        assert geojson['metadata']['crs'] == 'EPSG:4326'
        assert geojson['metadata']['resolution_deg'] == 0.01
        assert geojson['metadata']['features'] == len(geojson['features'])
        assert len(geojson['features']) > 0

        for feature in geojson['features']:
            coordinates = feature['geometry']['coordinates']
            assert feature['geometry']['type'] == 'Point'
            assert len(coordinates) == 2
            assert all(math.isfinite(float(value)) for value in coordinates)
            pm25 = feature['properties']['pm25']
            assert math.isfinite(float(pm25))
            assert 0 <= pm25 <= 1000


class TestCityPredictions:
    def test_city_artifact_matches_training_cities(self):
        training = pd.read_csv(ML_DIR / 'training_data.csv')
        predictions = load_json('city_predictions.json')
        assert len(predictions) == training['city'].nunique()
        assert {row['city'] for row in predictions} == set(training['city'].unique())

    def test_city_prediction_fields_are_valid(self):
        required = {'city', 'lat', 'lon', 'pm25_predicted', 'aqi', 'category'}
        for prediction in load_json('city_predictions.json'):
            assert required <= prediction.keys()
            assert math.isfinite(float(prediction['pm25_predicted']))
            assert prediction['pm25_predicted'] >= 0


class TestDataIntegrity:
    def test_training_data_structure_and_targets(self):
        training = pd.read_csv(ML_DIR / 'training_data.csv')
        assert len(training) > 0
        assert training['city'].nunique() > 0
        assert pd.to_datetime(training['date'], errors='coerce').notna().all()
        assert training.duplicated(['city', 'date']).sum() == 0
        numeric = training.select_dtypes(include=[np.number]).to_numpy()
        assert not np.isinf(numeric).any()
        assert (training['pm25_mean'] >= 0).all()

    def test_unresolved_missing_columns_are_explicit(self):
        training = pd.read_csv(ML_DIR / 'training_data.csv')
        missing = training.isna().sum()
        assert set(missing[missing > 0].index) == {
            'aod', 'aod_wind_interact', 'aod_humidity', 'aod_clearsky', 'visibility'
        }
        assert missing.sum() > 0


class TestFinalModelProvenance:
    def test_final_model_and_scaler_are_advanced_xgboost(self):
        model = joblib.load(ML_DIR / 'model_best_advanced.pkl')
        scaler = joblib.load(ML_DIR / 'scaler_advanced.pkl')
        assert type(model).__name__ == 'XGBRegressor'
        assert model.n_features_in_ == len(FEATURES)
        assert scaler.n_features_in_ == len(FEATURES)

    def test_all_baseline_models_remain_available(self):
        for filename in ('model_xgboost.pkl', 'model_lgb.pkl', 'model_rf.pkl'):
            model = joblib.load(ML_DIR / filename)
            assert hasattr(model, 'predict')


class TestApiRegistration:
    def test_api_imports_and_registers_final_prediction_routes(self):
        import backend.main as backend

        paths = {route.path for route in backend.app.routes}
        assert {'/predict', '/cities', '/map', '/metrics', '/api/health'} <= paths
        assert backend.FINAL_MODEL_FILENAME == 'model_best_advanced.pkl'
        assert backend.FINAL_SCALER_FILENAME == 'scaler_advanced.pkl'
