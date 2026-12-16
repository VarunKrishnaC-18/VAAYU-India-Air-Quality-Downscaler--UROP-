**VAAYU Project Knowledge Base**

Purpose: A single-file knowledge base describing the VAAYU Air Quality Downscaler repository, its purpose, contents, how to run it, and per-file summaries sufficient for feeding to an LLM.

---

**Project Summary**
- **Name:** VAAYU — AI-Powered Downscaling of Satellite-Based Air Quality Maps
- **Goal:** Downscale coarse aerosol/satellite signals and sparse ground monitors to produce high-resolution (city/1km-scale) PM2.5 estimates for Indian urban centres.
- **Core novelty:** Physics-aware AOD proxy derived from visibility + humidity, engineered feature set (27 features), ensemble ML pipeline (XGBoost / LightGBM / RF), SHAP explainability, generation of spatial GeoJSON artifacts and an interactive React dashboard.
- **Main components:** Data pipeline (OpenAQ + ERA5), feature engineering, model training and advanced spatial validation, artifact generation (city & spatial maps), FastAPI backend, React frontend, Docker deploy.

---

**Quick Links (open files)**
- [README.md](README.md)
- [docs/SETUP.md](docs/SETUP.md)
- [docs/METHODOLOGY.md](docs/METHODOLOGY.md)
- [docs/API_ENDPOINTS.md](docs/API_ENDPOINTS.md)
- [backend/main.py](backend/main.py)
- [backend/training/feature_engineering.py](backend/training/feature_engineering.py)
- [backend/training/fetch_data.py](backend/training/fetch_data.py)
- [backend/training/train_models.py](backend/training/train_models.py)
- [backend/training/generate_artifacts.py](backend/training/generate_artifacts.py)
- [backend/training/advanced_validation.py](backend/training/advanced_validation.py)
- [vaayu_ml/model_metrics.json](vaayu_ml/model_metrics.json)
- [vaayu_ml/advanced_model_metrics.json](vaayu_ml/advanced_model_metrics.json)

---

**Repository file tree (top-level important files/folders)**
```
docker-compose.yml
Dockerfile
Dockerfile.frontend
.env.example
README.md
requirements.txt
environment.yml
server.ts
backend/
  main.py
  training/
    fetch_data.py
    feature_engineering.py
    train_models.py
    generate_artifacts.py
    advanced_validation.py
    raw_data/raw_data.csv
src/
  App.tsx
  main.tsx
  index.css
  components/
    SpatialLeafletMap.tsx
    PaperVisualizations.tsx
  lib/
    api-client.ts
    aq-service.ts
    utils.ts
vaayu_ml/
  training_data.csv
  model_xgboost.pkl
  model_lgb.pkl
  model_rf.pkl
  model_best.pkl
  model_best_advanced.pkl
  scaler.pkl
  scaler_advanced.pkl
  features.json
  model_metrics.json
  advanced_model_metrics.json
  spatial_map.geojson
  city_predictions.json
public/vaayu_ml/  (static assets used by frontend)
docs/
tests/
```

---

**How the project works (high level)**
- Data collection: `backend/training/fetch_data.py` collects ground PM2.5 from OpenAQ and meteorology from ERA5/Open-Meteo. It outputs `backend/training/raw_data/raw_data.csv`.
- Feature engineering: `backend/training/feature_engineering.py` builds 27 features (aerosol proxies, meteorology, derived physical, temporal/geographic) and writes `vaayu_ml/training_data.csv` and `vaayu_ml/features.json`.
- Model training: `backend/training/train_models.py` trains XGBoost, LightGBM, RandomForest on a temporally stratified split, scales features with StandardScaler, saves pickles into `vaayu_ml/` and `vaayu_ml/model_metrics.json`.
- Advanced validation and tuning: `backend/training/advanced_validation.py` performs spatial group CV (city-based) and optional stacking ensemble and saves `advanced_model_metrics.json`, spatial CV summaries and advanced pickles.
- Artifact generation: `backend/training/generate_artifacts.py` uses the selected model and scaler to produce a 0.5° spatial grid geojson (`vaayu_ml/spatial_map.geojson`) and `vaayu_ml/city_predictions.json`.
- Backend server: `backend/main.py` is a FastAPI app that loads model artifacts and serves endpoints (`/cities`, `/map`, `/metrics`, plus root). It also regenerates a higher-resolution spatial map on startup.
- Frontend: React app in `src/` with `server.ts` proxy; components consume `/api/*` endpoints; interactive map uses Leaflet and GeoJSON from `vaayu_ml`.

---

**Per-file summary and key functions**

- [backend/main.py](backend/main.py)
  - Purpose: FastAPI backend that serves predictions, spatial GeoJSON, model metrics and city predictions. Loads model artifacts from `vaayu_ml/` at startup and regenerates an application-resolution spatial map.
  - Key functions:
    - `clamp(value, low, high)`: numeric clamp helper.
    - `pm25_to_category(pm25)`, `pm25_to_color(pm25)`, `pm25_to_aqi(pm25)`: visualization helpers mapping PM2.5 to category/AQI/color.
    - `build_feature_row(lat, lon, base_pm25, aod, humidity, wind_speed)`: create synthetic feature dict matching engineered features.
    - `idw_base_pm25(lat, lon, city_rows, k=6)`: inverse-distance weighting interpolation of base PM2.5 from city points.
    - `model_pm25_prediction(lat, lon, city_rows)`: build features, scale and call ML model to predict PM2.5 (returns None if model unavailable).
    - `generate_spatial_geojson(city_name, step, lat_pad, lon_pad)`: produce a FeatureCollection of grid points using IDW + model blend for each point.
    - `load_assets()` (startup event): loads pickles/jsons (`model_xgboost.pkl`, `scaler.pkl`, `features.json`, `city_predictions.json`, `spatial_map.geojson`, `model_metrics.json`) and regenerates the spatial map at higher resolution.
    - FastAPI endpoints: `/` (status), `/cities`, `/map` (params: city, step, lat_pad, lon_pad), `/metrics`.

- [backend/training/fetch_data.py](backend/training/fetch_data.py)
  - Purpose: Fetch raw PM2.5 from OpenAQ and meteorology from Open-Meteo/ERA5 and merge into a daily table for feature engineering.
  - Key functions:
    - `fetch_openaq_pm25(city_name, lat, lon, start_date, end_date)`: paginated requests to OpenAQ measurements endpoint; aggregates daily mean/min/max/count.
    - `fetch_era5_meteorology(lat, lon, start_date, end_date)`: calls Open-Meteo archive API to obtain daily meteorological variables.
    - `merge_and_filter(pm25_df, era5_df, min_readings)`: inner-join on date & city and apply quality filters.
    - `main(start_date, end_date, dry_run)`: orchestrates fetch for all cities defined in `CITIES`, saves `raw_data.csv` in `backend/training/raw_data/`.

- [backend/training/feature_engineering.py](backend/training/feature_engineering.py)
  - Purpose: Implement the physics-inspired AOD proxy, ventilation and other derived variables; create 27 features used by models.
  - Key functions:
    - `compute_aod_proxy(visibility_km, humidity_pct, cloud_cover_pct)`: implements paper Equation 1 to approximate AOD from visibility, humidity and cloud cover.
    - `compute_ventilation_index(wind_speed_kmh, pressure_hpa)`: ventilation proxy.
    - `compute_inversion_risk(temp_c, wind_speed_kmh)`: binary inversion risk flag.
    - `compute_washout_flag(precip_mm)`: binary flag for precipitation washout.
    - `compute_dew_point_depression(temp_c, humidity_pct)`: dew depression proxy.
    - `compute_distance_from_igp(lat, lon)`: Euclidean distance from Indo-Gangetic Plain center.
    - `get_geographic_zone(lat, lon)`: coarse zone encoding.
    - `add_cyclical_encoding(df)`: month/day cyclical encodings.
    - `engineer_features(df)`: builds full 27-feature set and writes `vaayu_ml/features.json` and returns engineered table (saves `vaayu_ml/training_data.csv` in `main`).

- [backend/training/train_models.py](backend/training/train_models.py)
  - Purpose: Train the ML models using a temporally stratified split and save pickled models + metrics.
  - Key functions:
    - `load_features_list(features_json=None)`: load `features.json` or fallback list.
    - `temporal_train_test_split(df, test_size, random_state)`: sort by `date` and split chronologically to avoid leakage.
    - `prepare_features_target(df, features_list, target_col='pm25_mean')`: create X, y and `y_log = log1p(y)`.
    - `train_xgboost(...)`, `train_lightgbm(...)`, `train_random_forest(...)`: instantiate and fit each model.
    - `compute_metrics(y_true, y_pred, model_name, dataset)`: inverse log transform and compute R², RMSE, MAE.
    - `main(test_size, random_state)`: end-to-end training orchestration, saves `model_xgboost.pkl`, `model_lgb.pkl`, `model_rf.pkl`, `scaler.pkl`, `model_best.pkl`, and `model_metrics.json`.

- [backend/training/generate_artifacts.py](backend/training/generate_artifacts.py)
  - Purpose: Create spatial GeoJSON grid predictions (0.5°) and city-level predictions JSON using saved model and scaler.
  - Key functions:
    - `load_model_and_scaler()` and `load_features_list()` helpers.
    - `create_synthetic_features(lat, lon, features_list)`: create synthetic feature vector for grid point.
    - `generate_spatial_grid(model, scaler, features_list)`: runs grid over India bounds and writes `vaayu_ml/spatial_map.geojson`.
    - `generate_city_predictions(model, scaler, features_list)`: uses the latest row per city from training data to produce `vaayu_ml/city_predictions.json`.

- [backend/training/advanced_validation.py](backend/training/advanced_validation.py)
  - Purpose: Spatial (city-group) cross-validation, compact hyperparameter grid search, and optional stacking ensemble. Produces `advanced_model_metrics.json` and `spatial_cv_metrics.json` plus advanced pickles.
  - Key functions:
    - `build_candidate_grid()`: candidate hyperparameter sets.
    - `score_candidate_by_city_groups(...)`: GroupKFold evaluation per candidate.
    - `tune_with_spatial_cv(...)`: choose best candidate per model by mean R².
    - `fit_final_model(...)`, `fit_stacking_ensemble(...)`: refit and optionally stack.

- Frontend files (src/)
  - [server.ts](server.ts): Node/Express server used in development. Proxies `/api/openaq` and backend routes, mounts Vite in middleware mode.
  - [src/lib/api-client.ts](src/lib/api-client.ts): Fetch wrappers used by the app; fallbacks to static `public/vaayu_ml` assets when backend unavailable. Key functions: `getCitiesData()`, `getMapData()`, `getMetricsData()`, `predictAQI()`.
  - [src/lib/aq-service.ts](src/lib/aq-service.ts): Frontend business logic and simulated OpenAQ wrapper, deterministic simulations for metrics used in UI; functions include `fetchIndiaAQData()`, `fetchCityMetrics()`, `getAIAnalysis()`, `getChatResponse()`, `downscaleAQ()` and helper generators.
  - [src/components/SpatialLeafletMap.tsx](src/components/SpatialLeafletMap.tsx): Leaflet-based map rendering component. Key behaviors: converts point grid to polygon cells, color-coding by PM2.5, filtering, clipping to India boundary, and tooltip/pop interactions.
  - [src/App.tsx](src/App.tsx): Main React app and UI. It orchestrates fetching `cities`, `map` and `metrics` and renders map, charts and controls. Many UI helper functions for normalization and date handling.

---

**Model & Training Results (stored artifacts)**
- [vaayu_ml/model_metrics.json](vaayu_ml/model_metrics.json) (summary):
  - Best model: LightGBM
  - XGBoost test R²: 0.5796, RMSE: 15.94 μg/m³, MAE: 9.49 μg/m³
  - LightGBM test R²: 0.5802, RMSE: 15.92 μg/m³, MAE: 9.36 μg/m³
  - RandomForest test R²: 0.5797, RMSE: 15.93 μg/m³, MAE: 9.43 μg/m³
  - Dataset sizes: train 56,144; test 14,036; features 27

- [vaayu_ml/advanced_model_metrics.json](vaayu_ml/advanced_model_metrics.json) (spatial CV + stacking):
  - Best advanced model: XGBoost (after spatial tuning)
  - Advanced test R² (XGBoost): ~0.5826, RMSE ~15.88 μg/m³
  - Spatial CV summaries stored under `spatial_tuning` in the same JSON and `spatial_cv_metrics.json` contains details.

---

**How to initialize, setup, and run (step-by-step)**

1. Clone repo (if not already):
   - git clone ...; cd into repository root.

2. Create environment (choose one):
   - Conda (recommended): `conda env create -f environment.yml` then `conda activate vaayu-air-quality`.
   - venv + pip: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

3. (Optional) Prepare `.env` file: `cp .env.example .env` and edit keys (OPENAQ, ERA5 if needed).

4. (Optional) Fetch training data (90-day default):
   - `python backend/training/fetch_data.py --start-date 2024-01-01 --end-date 2024-03-31`

5. Feature engineering (saves `vaayu_ml/training_data.csv` and `vaayu_ml/features.json`):
   - `python backend/training/feature_engineering.py`

6. Train models (saves model pickles and `vaayu_ml/model_metrics.json`):
   - `python backend/training/train_models.py --test-size 0.2`

7. (Optional) Advanced validation and stacking:
   - `python backend/training/advanced_validation.py --n-splits 3`

8. Generate artifacts (spatial GeoJSON & city predictions):
   - `python backend/training/generate_artifacts.py`

9. Run backend API locally:
   - `python -m uvicorn backend.main:app --reload`
   - Open `http://localhost:8000/docs` for interactive API docs.

10. Run frontend (separate terminal):
    - `npm install` then `npm run dev` (uses `server.ts` proxy). Open shown URL (default dev server).

11. Docker (all-in-one):
    - `docker-compose up --build`

---

**Testing & verification**
- Unit & integration tests with `pytest tests/` — includes `test_feature_engineering.py` and `test_model_metrics.py`.
- Example checks:
  - `pytest tests/test_model_metrics.py -v` verifies model metrics match expected reproducible values.

---

**Notes & assumptions made in codebase (important to an LLM)**
- The AOD is approximated from visibility/humidity/cloud cover (`compute_aod_proxy`) rather than satellite HDF products.
- Target transform: training code uses `y_log = np.log1p(y)` and inverse via `np.expm1` when computing metrics and saving predictions.
- Temporal split: `temporal_train_test_split()` sorts by `date` and takes the most recent fraction as test set to prevent temporal leakage.
- Spatial CV: `advanced_validation.py` uses `GroupKFold` over `city` to assess spatial generalization.
- Frontend contains simulation fallbacks (in `src/lib/aq-service.ts`) to guarantee UI behavior when backend or OpenAQ is unavailable.

---

**Recommended next steps for maintainers**
- Add docstrings or short summaries for any remaining scripts in `scripts/` and `paper_visualizations/` to the KB.
- Add explicit API contract tests for each endpoint listed in `docs/API_ENDPOINTS.md`.
- Consider packaging model-loading logic into a small utility module for reuse between CLI scripts and FastAPI startup.

---

This file is intended to be comprehensive enough that an LLM can be fed it and immediately understand the project, the training pipeline, how the API and frontend operate, and where to find artifacts and metrics.
