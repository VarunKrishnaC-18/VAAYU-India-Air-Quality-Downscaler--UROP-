import pytest
from fastapi.testclient import TestClient
from backend.main import app, EXPECTED_MODEL_SHA256, MODEL_VERSION, EXPECTED_FEATURE_COUNT

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client

def test_backend_root_endpoint(client):
    res = client.get("/")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "VAAYU API is running"
    assert data["model_loaded"] is True
    assert data["model_version"] == MODEL_VERSION
    assert data["model_hash"] == EXPECTED_MODEL_SHA256
    assert data["features_count"] == EXPECTED_FEATURE_COUNT
    assert data["spatial_grid_cells"] == 1095
    assert data["cities_covered"] == 22

def test_backend_cities_endpoint(client):
    res = client.get("/cities")
    assert res.status_code == 200
    cities = res.json()
    assert len(cities) == 22
    delhi = next((c for c in cities if c.get("city") == "Delhi"), None)
    assert delhi is not None
    assert "pm25_predicted" in delhi
    assert "pm25_observed" in delhi

def test_backend_map_endpoint(client):
    res = client.get("/map")
    assert res.status_code == 200
    geo = res.json()
    assert geo["type"] == "FeatureCollection"
    assert len(geo["features"]) == 1095
    feat0 = geo["features"][0]
    assert feat0["geometry"]["type"] == "Point"
    assert "pm25" in feat0["properties"]
    assert "support_flag" in feat0["properties"]

def test_backend_metrics_endpoint(client):
    res = client.get("/metrics")
    assert res.status_code == 200
    metrics = res.json()
    assert metrics["temporal_holdout_2024"]["r2"] == 0.5315
    assert metrics["spatial_cv"]["mean_r2"] == 0.4819
    assert metrics["active_model"]["sha256"] == EXPECTED_MODEL_SHA256

def test_backend_predict_endpoint(client):
    payload = {
        "latitude": 28.6139,
        "longitude": 77.2090,
        "temp_2m_c": 28.5,
        "humidity_pct": 55.0,
        "wind_speed_kmh": 8.5,
        "surface_pressure_hpa": 1010.0,
        "precipitation_mm": 0.0,
        "cloud_cover_pct": 15.0,
        "solar_radiation_wm2": 450.0,
        "wind_direction_deg": 270.0
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "pm25" in data
    assert data["pm25"] > 0
    assert data["model_version"] == "D4.2-LightGBM"
    assert data["model_hash"] == EXPECTED_MODEL_SHA256
    assert data["features_used"] == 23
    assert data["support_status"] == "SUPPORTED"

def test_backend_predict_validation_error(client):
    # Incomplete request omitting meteorology must return 422
    payload = {
        "latitude": 28.6139,
        "longitude": 77.2090
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 422
