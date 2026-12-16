# VAAYU API Endpoints

**Base URL:** `http://localhost:8000` (development)

The FastAPI backend serves the frozen D4.2 LightGBM model and D5 spatial inference artifacts.
Interactive documentation is available at `http://localhost:8000/docs` (Swagger UI).

---

## GET `/`

Service health and model status.

**Response:**
```json
{
  "status": "VAAYU API is running",
  "model_loaded": true,
  "model_version": "D4.2-LightGBM",
  "model_hash": "9fcfe538...",
  "features_count": 23,
  "spatial_grid_cells": 1095,
  "cities_covered": 22
}
```

---

## GET `/api/health`

Deep health check — reports status of each loaded asset.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-11-15T06:30:00Z",
  "model_loaded": true,
  "model_version": "D4.2-LightGBM",
  "model_hash": "9fcfe538253eda41626a5153c5fdb84eaaef3e93520d045ea3ce59b08536d2cb",
  "features_available": 23,
  "city_predictions_available": true,
  "spatial_map_cells": 1095,
  "feature_importance_available": true
}
```

---

## GET `/cities`

Returns synoptic PM₂.₅ predictions for all 22 CPCB training cities (D5 city diagnostic snapshot).

**Response:** Array of 22 city objects.
```json
[
  {
    "city": "Delhi",
    "state": "NCT of Delhi",
    "lat": 28.6139,
    "lon": 77.2090,
    "pm25_predicted": 226.96,
    "pm25_observed": 344.99,
    "aqi": 400,
    "category": "Very Poor"
  },
  ...
]
```

---

## GET `/map`

Returns the full D5 spatial prediction GeoJSON (1,095 cells, 0.50° grid).

**Query parameters:**
- `city` (optional) — Filter to cells within 2.5° radius of the named city.

**Response:** GeoJSON FeatureCollection.
```json
{
  "type": "FeatureCollection",
  "metadata": {
    "timestamp_utc": "2024-11-15T06:30:00Z",
    "grid_resolution_deg": 0.5,
    "total_cells": 1095
  },
  "features": [
    {
      "type": "Feature",
      "geometry": { "type": "Point", "coordinates": [77.0, 28.5] },
      "properties": {
        "pm25": 185.3,
        "aqi": 350,
        "category": "Very Poor",
        "support_flag": "SUPPORTED",
        "latitude": 28.5,
        "longitude": 77.0
      }
    }
  ]
}
```

---

## GET `/metrics`

D4.2 model performance metrics (spatial CV and 2024 temporal holdout).

**Response:**
```json
{
  "active_model": {
    "algorithm": "LightGBM",
    "sha256": "9fcfe538...",
    "n_estimators": 162
  },
  "spatial_cv": {
    "mean_r2": 0.4819,
    "std_r2": 0.103,
    "mean_rmse": 31.2,
    "mean_mae": 21.87
  },
  "temporal_holdout_2024": {
    "r2": 0.5315,
    "rmse": 30.92,
    "mae": 18.7,
    "n_samples": 173346
  }
}
```

---

## POST `/predict`

Live PM₂.₅ inference at a specific geographic location using the frozen D4.2 LightGBM model.

**Request body:**
```json
{
  "latitude": 28.6139,
  "longitude": 77.2090,
  "temp_2m_c": 28.5,
  "humidity_pct": 55.0,
  "wind_speed_kmh": 8.5,
  "surface_pressure_hpa": 1010.0,
  "precipitation_mm": 0.0,
  "cloud_cover_pct": 15.0,
  "solar_radiation_wm2": 450.0,
  "wind_direction_deg": 270.0,
  "timestamp": "2024-11-15T12:00:00+05:30"
}
```

Required fields: `latitude`, `longitude`, `temp_2m_c`, `humidity_pct`, `wind_speed_kmh`.
Remaining meteorological fields default to climatological values if omitted.

**Response:**
```json
{
  "pm25": 185.3,
  "aqi": 350,
  "category": "Very Poor",
  "color": "#ff6b6b",
  "support_status": "SUPPORTED",
  "model_version": "D4.2-LightGBM",
  "model_hash": "9fcfe538...",
  "features_used": 23,
  "timestamp": "2024-11-15T06:30:00+00:00"
}
```

**Support status values:**
- `SUPPORTED` — lat < 31°N, lon 72°–92.5°E (core training domain)
- `CAUTION` — adjacent regions with limited training analogues
- `EXTRAPOLATION` — lat > 33.5°N (outside training domain)

---

## GET `/api/model/metrics`

Equivalent to `GET /metrics`. Returns the same D4.2 performance metrics.

---

## GET `/api/model/feature-importance`

D4.2 TreeSHAP feature importance rankings.

**Response:**
```json
{
  "model": "LightGBM",
  "sample_size": 5000,
  "causality_disclaimer": "SHAP values describe statistical model attribution...",
  "feature_importance": [
    { "rank": 1, "feature": "day_of_year_cos", "mean_abs_shap": 10.7386 },
    { "rank": 2, "feature": "latitude", "mean_abs_shap": 7.6184 },
    ...
  ]
}
```

---

## GET `/api/predict/all-cities`

All 22 city predictions with AQI and category.

**Response:**
```json
{
  "cities": [...],
  "total_cities": 22,
  "timestamp": "2024-11-15T06:30:00Z"
}
```

---

## GET `/api/predict/city/{city_name}`

Prediction for a single named city (case-insensitive).

**Example:** `GET /api/predict/city/delhi`

---

## GET `/api/map/downscaled`

Equivalent to `GET /map`. Returns the full D5 GeoJSON.

---

## GET `/api/health-advisory`

CPCB NAQI health advisory for a given PM₂.₅ value.

**Query parameter:** `pm25` (float, 0–500)

**Example:** `GET /api/health-advisory?pm25=185`

**Response:**
```json
{
  "pm25_value": 185.0,
  "aqi": 350,
  "aqi_range": "301-400",
  "category": "Very Poor",
  "color": "#ff6b6b",
  "health_impact": "Respiratory illness on prolonged exposure",
  "recommendation": "Avoid outdoor activities...",
  "vulnerable_groups": ["Entire population is vulnerable"],
  "precautions": "Stay indoors; run air purifiers...",
  "standard": "Indian CPCB NAQI"
}
```

---

## AQI Categories (Indian NAQI)

| PM₂.₅ (µg/m³) | AQI Range | Category | Colour |
|:--|:--|:--|:--|
| 0–30 | 0–50 | Good | 🟢 |
| 31–60 | 51–100 | Satisfactory | 🟡 |
| 61–90 | 101–200 | Moderate | 🟡 |
| 91–120 | 201–300 | Poor | 🟠 |
| 121–250 | 301–400 | Very Poor | 🔴 |
| > 250 | > 400 | Severe | 🔴 |
