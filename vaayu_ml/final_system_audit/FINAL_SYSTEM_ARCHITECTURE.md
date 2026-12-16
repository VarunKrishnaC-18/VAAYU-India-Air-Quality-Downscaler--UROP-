# VAAYU — Final System Architecture Documentation

## 1. End-to-End System Architecture


```mermaid
graph TD
    User([End User / Evaluator]) -->|Interacts with UI| Frontend[React 18 + Vite Frontend]
    
    subgraph Frontend Layer
        Frontend --> Leaflet[SpatialLeafletMap.tsx]
        Frontend --> Dashboard[Dashboard Cards & Charts]
        Frontend --> Chatbot[Environmental Context Assistant]
        Frontend --> ApiClient[src/lib/api-client.ts]
    end

    ApiClient -->|HTTP REST /api| Backend[FastAPI Backend - backend/main.py]

    subgraph Backend Layer
        Backend --> Router{Endpoint Dispatcher}
        Router -->|/cities| CityHandler[City Predictions Provider]
        Router -->|/map| MapHandler[D5 GeoJSON Spatial Provider]
        Router -->|/metrics| MetricsHandler[D4.2 Frozen Metrics Provider]
        Router -->|/predict| InferenceEngine[Live ML Inference Engine]
        Router -->|/api/model/feature-importance| ShapHandler[D4.2 SHAP Provider]
    end

    subgraph ML & Data Engineering Layer
        CPCB[(CPCB CAAQMS PM2.5 Ground Truth)] -->|D3 Ingestion| D3[Authoritative Dataset]
        ERA5[(ECMWF ERA5 Atmospheric Reanalysis)] -->|Open-Meteo API| D3
        
        D3 -->|Spatial GroupKFold CV| D42[D4.2 Model Optimization & Freeze]
        D42 -->|Serializes final_model.pkl| ModelArtifact[vaayu_ml/d4_2/models/final_model.pkl]
        
        ModelArtifact -->|Direct Deserialization| InferenceEngine
        ModelArtifact -->|Batch Spatial Execution| D5[D5 Continuous Spatial Inference Engine]
        
        ERA5_Grid[(ERA5 0.25° Synoptic Grid 2024-11-15)] --> D5
        D5 --> SpatialArtifact[vaayu_ml/d5/spatial_outputs/pm25_spatial_predictions.geojson]
        D5 --> CityArtifact[vaayu_ml/d5/city_predictions/city_predictions.json]
    end

    SpatialArtifact --> MapHandler
    CityArtifact --> CityHandler
    
    MapHandler -->|GeoJSON FeatureCollection| Leaflet
    CityHandler -->|City JSON Array| Dashboard
    MetricsHandler -->|Spatial CV & Holdout Metrics| Dashboard
    InferenceEngine -->|Predicted PM2.5 + AQI + Support| ApiClient
```

---

## 2. Ingestion & Transformation Flow

1. **CPCB Ground Monitoring Stations:**
   - 22 Indian cities with continuous ambient air quality monitoring stations (CAAQMS).
   - Provides hourly ground truth PM₂.₅ concentration observations for 2023 (training) and 2024 (holdout).
2. **ECMWF ERA5 Atmospheric Reanalysis:**
   - Sourced at 0.25° native resolution (~28 km) via Open-Meteo Archive.
   - Provides physical boundary condition covariates: temperature, relative humidity, dew point, surface pressure, wind components, solar radiation, cloud cover, and precipitation.
3. **Feature Engineering (23 Features):**
   - Combines meteorological predictors with geographic coordinates (`latitude`, `longitude`) and cyclic temporal features (`hour_sin`, `hour_cos`, `day_of_year_sin`, `day_of_year_cos`, `is_weekend`, `season`).
4. **D4.2 Frozen Model:**
   - Selected algorithm: LightGBM Regressor (162 estimators).
   - Trained on 2023 data using 5-fold city-disjoint Spatial GroupKFold CV ($R^2=0.4819 \pm 0.1030$).
   - Validated on untouched 2024 temporal holdout ($R^2=0.5315, \text{RMSE}=30.92\ \mu\text{g/m}^3, N=173,346$).
5. **D5 Spatial Inference & Mapping:**
   - Predicts over a 0.50° regular grid across mainland India (1,095 land cells).
   - Applies spatial support boundaries (`SUPPORTED`: 930 cells, `CAUTION`: 143 cells, `EXTRAPOLATION`: 22 cells).
   - Serves as GeoJSON layers to Leaflet in the React frontend.
