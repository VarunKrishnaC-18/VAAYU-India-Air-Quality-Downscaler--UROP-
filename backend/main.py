import json
import os
import math
import hashlib
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(
    title="VAAYU - AI-Powered PM2.5 Estimation & Spatial Mapping API",
    description="Scientific backend serving frozen D4.2 LightGBM model inference and D5 spatial mapping artifacts.",
    version="D4.2/D5-production"
)

# Allow CORS for local frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.join(BASE_DIR, "..", "vaayu_ml")

# Frozen final model specifications (VAAYU D4.2 / D5)
FROZEN_MODEL_PATH = os.path.join(ML_DIR, "d4_2", "models", "final_model.pkl")
EXPECTED_MODEL_SHA256 = "9fcfe538253eda41626a5153c5fdb84eaaef3e93520d045ea3ce59b08536d2cb"
MODEL_VERSION = "D4.2-LightGBM"
EXPECTED_FEATURE_COUNT = 23

# Global state for loaded model and scientific artifacts
model = None
model_sha256 = None
features_list = []
city_predictions = None
spatial_map = None
model_metrics = None
feature_importance_data = None


def compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def clamp(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def pm25_to_category(pm25: float) -> str:
    if pm25 <= 30:
        return "Good"
    if pm25 <= 60:
        return "Satisfactory"
    if pm25 <= 90:
        return "Moderate"
    if pm25 <= 120:
        return "Poor"
    if pm25 <= 250:
        return "Very Poor"
    return "Severe"


def pm25_to_color(pm25: float) -> str:
    if pm25 <= 30:
        return "#22c55e"
    if pm25 <= 60:
        return "#84cc16"
    if pm25 <= 90:
        return "#facc15"
    if pm25 <= 120:
        return "#f97316"
    if pm25 <= 250:
        return "#ff6b6b"
    return "#ef4444"


def pm25_to_aqi(pm25: float) -> int:
    """Calculate Indian NAQI based on 24-hr PM2.5 breakpoints."""
    if pm25 <= 30:
        return int(round(pm25 * 50 / 30))
    elif pm25 <= 60:
        return int(round(50 + (pm25 - 30) * 50 / 30))
    elif pm25 <= 90:
        return int(round(100 + (pm25 - 60) * 100 / 30))
    elif pm25 <= 120:
        return int(round(200 + (pm25 - 90) * 100 / 30))
    elif pm25 <= 250:
        return int(round(300 + (pm25 - 120) * 100 / 130))
    else:
        return int(round(min(500, 400 + (pm25 - 250) * 100 / 250)))


def classify_support(lat: float, lon: float) -> str:
    """Classify spatial extrapolation support according to D5 protocol."""
    if lat > 33.5:
        return "EXTRAPOLATION"
    if lat > 31.0 or lon > 92.5 or lon < 72.0:
        return "CAUTION"
    return "SUPPORTED"


@app.on_event("startup")
def load_assets():
    global model, model_sha256, features_list, city_predictions, spatial_map, model_metrics, feature_importance_data

    # 1. Load Frozen D4.2 LightGBM Model
    if os.path.exists(FROZEN_MODEL_PATH):
        model_sha256 = compute_sha256(FROZEN_MODEL_PATH)
        if model_sha256 != EXPECTED_MODEL_SHA256:
            print(f"⚠️ Warning: Model SHA-256 mismatch! Got {model_sha256}, expected {EXPECTED_MODEL_SHA256}")
        model = joblib.load(FROZEN_MODEL_PATH)
        features_list = list(getattr(model, "feature_name_", []))
        if len(features_list) != EXPECTED_FEATURE_COUNT:
            print(f"⚠️ Warning: Feature count {len(features_list)} != {EXPECTED_FEATURE_COUNT}")
        print(f"✅ Loaded frozen D4.2 LightGBM model ({len(features_list)} features, SHA-256: {model_sha256[:12]}...)")
    else:
        print(f"❌ Frozen model not found at {FROZEN_MODEL_PATH}")

    # 2. Load 22 CPCB City Predictions (D5)
    city_path = os.path.join(ML_DIR, "city_predictions.json")
    if not os.path.exists(city_path):
        city_path = os.path.join(ML_DIR, "d5", "city_predictions", "city_predictions.json")
    try:
        if os.path.exists(city_path):
            with open(city_path, "r") as f:
                city_predictions = json.load(f)
            print(f"✅ Loaded {len(city_predictions)} city predictions.")
    except Exception as e:
        print(f"⚠️ Error loading city predictions: {e}")

    # 3. Load D5 Spatial Map GeoJSON (1,095 cells, 0.50° grid)
    spatial_path = os.path.join(ML_DIR, "spatial_map.geojson")
    if not os.path.exists(spatial_path):
        spatial_path = os.path.join(ML_DIR, "d5", "spatial_outputs", "pm25_spatial_predictions.geojson")
    try:
        if os.path.exists(spatial_path):
            with open(spatial_path, "r") as f:
                spatial_map = json.load(f)
            print(f"✅ Loaded D5 spatial map ({len(spatial_map.get('features', []))} cells).")
    except Exception as e:
        print(f"⚠️ Error loading spatial map: {e}")

    # 4. Load Model Metrics
    metrics_path = os.path.join(ML_DIR, "model_metrics.json")
    try:
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                model_metrics = json.load(f)
            print("✅ Loaded model metrics.")
    except Exception as e:
        print(f"⚠️ Error loading model metrics: {e}")

    # 5. Load D4.2 SHAP Feature Importance
    feature_importance_path = os.path.join(ML_DIR, "feature_importance.json")
    if not os.path.exists(feature_importance_path):
        feature_importance_path = os.path.join(ML_DIR, "d4_2", "shap", "shap_summary.json")
    try:
        if os.path.exists(feature_importance_path):
            with open(feature_importance_path, "r") as f:
                feature_importance_data = json.load(f)
            print("✅ Loaded D4.2 SHAP feature importance.")
    except Exception as e:
        print(f"⚠️ Error loading feature importance: {e}")

    print("🚀 VAAYU scientific backend assets fully initialized.")


# Pydantic schema for live inference requests
class PredictionRequest(BaseModel):
    latitude: float = Field(..., ge=6.0, le=38.0, description="Latitude in decimal degrees")
    longitude: float = Field(..., ge=68.0, le=98.0, description="Longitude in decimal degrees")
    temp_2m_c: float | None = Field(default=None, description="2m Temperature in °C")
    humidity_pct: float | None = Field(default=None, ge=0.0, le=100.0, description="Relative humidity in %")
    dew_point_c: float | None = Field(default=None, description="Dew point temperature in °C")
    wind_speed_kmh: float | None = Field(default=None, ge=0.0, description="10m Wind speed in km/h")
    surface_pressure_hpa: float = Field(default=1013.25, description="Surface pressure in hPa")
    precipitation_mm: float = Field(default=0.0, ge=0.0, description="Precipitation in mm")
    cloud_cover_pct: float = Field(default=20.0, ge=0.0, le=100.0, description="Total cloud cover in %")
    solar_radiation_wm2: float = Field(default=300.0, ge=0.0, description="Surface solar radiation in W/m²")
    wind_direction_deg: float = Field(default=180.0, ge=0.0, le=360.0, description="Wind direction in degrees")
    timestamp: str | None = Field(default=None, description="ISO timestamp for temporal features")

    # Legacy field aliases for backwards compatibility
    lat: float | None = None
    lon: float | None = None
    temp: float | None = None
    humidity: float | None = None
    wind_speed: float | None = None


@app.get("/")
def read_root():
    return {
        "status": "VAAYU API is running",
        "model_loaded": model is not None,
        "model_version": MODEL_VERSION,
        "model_hash": model_sha256,
        "features_count": len(features_list),
        "spatial_grid_cells": len(spatial_map.get("features", [])) if spatial_map else 0,
        "cities_covered": len(city_predictions) if city_predictions else 0,
    }


@app.get("/cities")
def get_cities():
    if not city_predictions:
        raise HTTPException(status_code=404, detail="City predictions data not found")
    return city_predictions


@app.get("/map")
def get_map(
    city: str | None = Query(default=None, description="Optional city filter"),
):
    if not spatial_map:
        raise HTTPException(status_code=404, detail="D5 spatial prediction map not found")

    if not city:
        return spatial_map

    # Return city-filtered view of D5 continuous spatial map
    target_city = city.strip().lower()
    city_entry = next(
        (c for c in (city_predictions or []) if str(c.get("city", "")).strip().lower() == target_city),
        None
    )
    if not city_entry:
        return spatial_map

    c_lat = float(city_entry.get("lat", city_entry.get("latitude", 0)))
    c_lon = float(city_entry.get("lon", city_entry.get("longitude", 0)))
    radius_deg = 2.5

    features = [
        f for f in spatial_map.get("features", [])
        if math.hypot(f["geometry"]["coordinates"][1] - c_lat, f["geometry"]["coordinates"][0] - c_lon) <= radius_deg
    ]

    return {
        "type": "FeatureCollection",
        "metadata": {
            **spatial_map.get("metadata", {}),
            "city_focus": city,
            "features_in_window": len(features),
        },
        "features": features,
    }


@app.get("/metrics")
def get_metrics():
    if not model_metrics:
        raise HTTPException(status_code=404, detail="Model metrics data not found")
    return model_metrics


@app.post("/predict")
def predict_pm25(req: PredictionRequest):
    if model is None or not features_list:
        raise HTTPException(status_code=500, detail="Frozen D4.2 LightGBM model is not loaded")

    # Resolve input aliases
    latitude = req.latitude if req.latitude is not None else (req.lat if req.lat is not None else None)
    longitude = req.longitude if req.longitude is not None else (req.lon if req.lon is not None else None)
    temp_c = req.temp_2m_c if req.temp_2m_c is not None else (req.temp if req.temp is not None else None)
    humidity = req.humidity_pct if req.humidity_pct is not None else (req.humidity if req.humidity is not None else None)
    wind_kmh = req.wind_speed_kmh if req.wind_speed_kmh is not None else (req.wind_speed if req.wind_speed is not None else None)

    if latitude is None or longitude is None:
        raise HTTPException(status_code=422, detail="Coordinates (latitude, longitude) are required")

    # If meteorological inputs are omitted, return explicit validation error
    if temp_c is None or humidity is None or wind_kmh is None:
        raise HTTPException(
            status_code=422,
            detail="Meteorological variables (temp_2m_c, humidity_pct, wind_speed_kmh) are required for scientific ML inference."
        )

    # Compute dew point if not supplied (Magnus formula)
    if req.dew_point_c is not None:
        dew_point_c = req.dew_point_c
    else:
        a, b = 17.27, 237.7
        alpha = ((a * temp_c) / (b + temp_c)) + math.log(max(1.0, min(100.0, humidity)) / 100.0)
        dew_point_c = (b * alpha) / (a - alpha)

    dew_point_depression = temp_c - dew_point_c

    # Parse temporal components
    dt = datetime.now(timezone.utc)
    if req.timestamp:
        try:
            dt = datetime.fromisoformat(req.timestamp.replace("Z", "+00:00"))
        except Exception:
            pass

    hour = dt.hour
    day_of_week = dt.weekday()
    month = dt.month
    day_of_year = dt.timetuple().tm_yday
    is_weekend = 1 if day_of_week >= 5 else 0

    # Season encoding matching D4.2: 1=Winter, 2=Summer, 3=Monsoon, 4=Post-Monsoon
    if month in (12, 1, 2):
        season = 1
    elif month in (3, 4, 5):
        season = 2
    elif month in (6, 7, 8, 9):
        season = 3
    else:
        season = 4

    wind_rad = math.radians(req.wind_direction_deg)
    wind_dir_sin = math.sin(wind_rad)
    wind_dir_cos = math.cos(wind_rad)

    hour_sin = math.sin(2 * math.pi * hour / 24.0)
    hour_cos = math.cos(2 * math.pi * hour / 24.0)
    doy_sin = math.sin(2 * math.pi * day_of_year / 365.25)
    doy_cos = math.cos(2 * math.pi * day_of_year / 365.25)

    feature_map = {
        "temp_2m_c": temp_c,
        "humidity_pct": humidity,
        "dew_point_c": dew_point_c,
        "wind_speed_kmh": wind_kmh,
        "surface_pressure_hpa": req.surface_pressure_hpa,
        "precipitation_mm": req.precipitation_mm,
        "cloud_cover_pct": req.cloud_cover_pct,
        "solar_radiation_wm2": req.solar_radiation_wm2,
        "wind_dir_sin": wind_dir_sin,
        "wind_dir_cos": wind_dir_cos,
        "dew_point_depression": dew_point_depression,
        "latitude": latitude,
        "longitude": longitude,
        "hour": hour,
        "day_of_week": day_of_week,
        "month": month,
        "day_of_year": day_of_year,
        "is_weekend": is_weekend,
        "season": season,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "day_of_year_sin": doy_sin,
        "day_of_year_cos": doy_cos,
    }

    try:
        df = pd.DataFrame([[feature_map[f] for f in features_list]], columns=features_list)
        pred = float(model.predict(df)[0])
        predicted_pm25 = max(0.0, pred)
        support = classify_support(latitude, longitude)

        return {
            "pm25": round(predicted_pm25, 2),
            "aqi": pm25_to_aqi(predicted_pm25),
            "category": pm25_to_category(predicted_pm25),
            "color": pm25_to_color(predicted_pm25),
            "support_status": support,
            "model_version": MODEL_VERSION,
            "model_hash": model_sha256,
            "features_used": len(features_list),
            "timestamp": dt.isoformat(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {str(e)}")


@app.get("/api/health")
def health_check():
    """Health check endpoint for monitoring."""
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_loaded": model is not None,
        "model_version": MODEL_VERSION,
        "model_hash": model_sha256,
        "features_available": len(features_list),
        "city_predictions_available": city_predictions is not None,
        "spatial_map_cells": len(spatial_map.get("features", [])) if spatial_map else 0,
        "feature_importance_available": feature_importance_data is not None,
    }


@app.get("/api/model/metrics")
def api_model_metrics():
    """Get D4.2 final model performance metrics."""
    if not model_metrics:
        raise HTTPException(status_code=404, detail="Model metrics not found")
    return model_metrics


@app.get("/api/model/feature-importance")
def api_feature_importance():
    """Get SHAP-based feature importance rankings for D4.2 LightGBM model."""
    if not feature_importance_data:
        raise HTTPException(status_code=404, detail="Feature importance data not found")
    return feature_importance_data


@app.get("/api/predict/all-cities")
def predict_all_cities():
    """Get predictions for all 22 cities with AQI and category."""
    if not city_predictions:
        raise HTTPException(status_code=404, detail="City predictions not found")
    return {
        "cities": city_predictions,
        "total_cities": len(city_predictions),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/predict/city/{city_name}")
def predict_city(city_name: str):
    """Get prediction for a specific city."""
    if not city_predictions:
        raise HTTPException(status_code=404, detail="City predictions not found")

    city_data = next(
        (c for c in city_predictions if str(c.get("city", "")).strip().lower() == city_name.strip().lower()),
        None
    )
    if not city_data:
        raise HTTPException(status_code=404, detail=f"City '{city_name}' not found")

    return {
        "city": city_data,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/map/downscaled")
def map_downscaled():
    """Get full D5 spatial prediction map (0.50° grid, 1,095 cells)."""
    if not spatial_map:
        raise HTTPException(status_code=404, detail="Spatial map not found")
    return spatial_map


@app.get("/api/health-advisory")
def health_advisory(pm25: float = Query(..., ge=0, le=500, description="PM2.5 value in μg/m³")):
    """Get health advisory based on PM2.5 level (Indian NAQI standard)."""
    if pm25 <= 30:
        category = "Good"
        aqi_range = "0-50"
        color = "#22c55e"
        health_impact = "Minimal impact expected"
        recommendation = "Air quality is satisfactory. Suitable for outdoor activities."
        vulnerable_groups = []
        precautions = "None required"
    elif pm25 <= 60:
        category = "Satisfactory"
        aqi_range = "51-100"
        color = "#84cc16"
        health_impact = "Minor breathing discomfort to sensitive people"
        recommendation = "Outdoor activities suitable for most. Unusually sensitive individuals should monitor symptoms."
        vulnerable_groups = ["Children", "Elderly", "Individuals with pre-existing respiratory conditions"]
        precautions = "Consider limiting prolonged heavy outdoor exertion if sensitive"
    elif pm25 <= 90:
        category = "Moderate"
        aqi_range = "101-200"
        color = "#facc15"
        health_impact = "Breathing discomfort to people with lung disease, heart disease, children and older adults"
        recommendation = "People with respiratory or cardiac conditions should reduce prolonged outdoor exertion."
        vulnerable_groups = ["Asthmatics", "Cardiac patients", "Children", "Elderly"]
        precautions = "Wear a well-fitting mask (N95) during high traffic hours if sensitive"
    elif pm25 <= 120:
        category = "Poor"
        aqi_range = "201-300"
        color = "#f97316"
        health_impact = "Breathing discomfort to most people on prolonged exposure"
        recommendation = "Everyone should reduce heavy outdoor exertion; sensitive groups should avoid outdoor exertion."
        vulnerable_groups = ["General population", "Especially children, elderly, and respiratory patients"]
        precautions = "Wear N95 masks outdoors; keep windows closed; avoid vigorous outdoor exercise"
    elif pm25 <= 250:
        category = "Very Poor"
        aqi_range = "301-400"
        color = "#ff6b6b"
        health_impact = "Respiratory illness on prolonged exposure; significant health hazard"
        recommendation = "Avoid outdoor activities. Keep doors and windows closed; use indoor HEPA filtration."
        vulnerable_groups = ["Entire population is vulnerable"]
        precautions = "Stay indoors; run air purifiers; wear N95/N99 respirators if travel is essential"
    else:
        category = "Severe"
        aqi_range = ">400"
        color = "#ef4444"
        health_impact = "Severe respiratory and cardiovascular effects across healthy population"
        recommendation = "Emergency conditions. Remain strictly indoors."
        vulnerable_groups = ["Entire population at acute risk"]
        precautions = "Mandatory indoor stay; avoid all physical exertion; seek medical care if experiencing respiratory distress"

    return {
        "pm25_value": pm25,
        "aqi": pm25_to_aqi(pm25),
        "aqi_range": aqi_range,
        "category": category,
        "color": color,
        "health_impact": health_impact,
        "recommendation": recommendation,
        "vulnerable_groups": vulnerable_groups,
        "precautions": precautions,
        "standard": "Indian CPCB NAQI",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
