# VAAYU — Machine Learning-Based Spatial Estimation and Mapping of PM₂.₅

**Using Meteorological and Spatiotemporal Features Across India**

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)
![React](https://img.shields.io/badge/React-19.0-61dafb.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-4.5-9cf.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## Overview

VAAYU is an end-to-end machine learning system for estimating PM₂.₅ concentrations across India. It combines CPCB ground-level observations, ERA5 meteorological reanalysis and LightGBM regression to generate spatially continuous PM₂.₅ estimates on a 0.50° × 0.50° grid. Results are served through a FastAPI backend and visualized on an interactive React/Leaflet web application.

**What VAAYU does not do:** VAAYU is a spatial estimation and historical mapping system. It does not forecast future air quality, downscale satellite AOD, or use co-pollutants, lag features, or emissions inventories.

---

## Problem Statement

India's CAAQMS network provides accurate hourly PM₂.₅ readings but covers only a small fraction of the country's geography. Outside the monitored cities, PM₂.₅ levels are largely unknown. VAAYU addresses this by learning the meteorological and spatiotemporal conditions associated with observed PM₂.₅ and projecting those relationships onto unmonitored grid cells.

---

## Objectives

1. Build a reproducible PM₂.₅ estimation model trained on verified CPCB observations and ERA5 meteorology.
2. Validate the model rigorously using spatial cross-validation and a held-out temporal test year.
3. Generate spatially continuous PM₂.₅ estimates for mainland India at 0.50° resolution.
4. Classify each grid cell by the reliability of its estimate (Supported, Caution, Extrapolation).
5. Expose predictions and model artifacts through a documented REST API.
6. Visualize results on an interactive web map.

---

## Research Gaps Addressed

- Existing studies often use satellite AOD or co-pollutants as predictors, which are unavailable for real-time or operational inference. VAAYU relies only on ERA5 meteorology and spatiotemporal features.
- City-disjoint spatial cross-validation is rarely applied in Indian PM₂.₅ studies; VAAYU uses GroupKFold to prevent geographic leakage.
- Published systems seldom expose trained model artifacts and GeoJSON outputs through a versioned REST API with explicit data provenance.

---

## Proposed Methodology

```
CPCB CAAQMS Observations (hourly PM₂.₅)
         │
         ▼
   Data Quality Control
   ─ 75% valid-hour threshold per city-year
   ─ Physical range filter (0–1000 µg/m³)
   ─ 22 usable cities, 349,486 city-hour rows
         │
         ▼
   ERA5 Meteorological Alignment
   ─ Open-Meteo Archive API (ERA5 seamless, 0.25°)
   ─ Matched to city centroids, hourly
         │
         ▼
   Feature Engineering (23 features)
   ─ Meteorological: temp, humidity, dew point, wind speed/direction,
     surface pressure, precipitation, cloud cover, solar radiation,
     dew-point depression
   ─ Spatial: latitude, longitude
   ─ Temporal: hour, day-of-week, month, day-of-year, season, is_weekend
   ─ Cyclic encodings: hour_sin/cos, day_of_year_sin/cos, wind_dir_sin/cos
         │
         ▼
   Model Training (2023 data, 176,140 samples)
   ─ Models compared: Random Forest, XGBoost, LightGBM
   ─ Validation: 5-Fold Spatial GroupKFold (city-disjoint)
   ─ Selected: LightGBM (D4.2, 162 estimators)
         │
         ▼
   Temporal Holdout Evaluation (2024 data, 173,346 samples)
         │
         ▼
   Spatial Inference (15 Nov 2024, 12:00 IST)
   ─ ERA5 grid meteorology at 0.50° spacing
   ─ 1,095 India land cells
   ─ Support classification: Supported / Caution / Extrapolation
         │
         ▼
   FastAPI + React/Leaflet Application
```

---

## Data Sources

| Source | Description | Access |
|:--|:--|:--|
| CPCB CAAQMS | Hourly PM₂.₅ from Continuous Ambient Air Quality Monitoring Stations | CPCB Data Portal |
| ECMWF ERA5 | Atmospheric reanalysis, 0.25° native resolution | Open-Meteo Archive API (free, no authentication) |

**What is not used:** satellite AOD, co-pollutants (NOₓ, SO₂, CO, O₃), PM₂.₅ lag or rolling features, emissions inventories.

---

## Data Preprocessing

- **City selection:** 22 cities with ≥ 75% annual valid-hour coverage in both 2023 (training) and 2024 (holdout).
- **PM₂.₅ aggregation:** Multiple CPCB stations per city are averaged to a single hourly city value.
- **Meteorological alignment:** ERA5 variables fetched for each city centroid at hourly resolution and joined by timestamp.
- **No imputation:** Rows with missing PM₂.₅ or meteorological data are dropped. No synthetic or imputed values are introduced.
- **Dataset integrity:** SHA-256 of the authoritative joined dataset: `98fb8d606b7695c52e713c54493523182596bee81f1271ace1fc6389654281d1`

| Split | Period | Rows |
|:--|:--|:--|
| Training | 2023-01-01 to 2023-12-31 | 176,140 |
| Temporal holdout | 2024-01-01 to 2024-12-31 | 173,346 |
| **Total validated** | 2023–2024 | **349,486** |

---

## Feature Engineering

23 features, all derived from ERA5 meteorology, geographic coordinates, and timestamp decomposition.

| Category | Features |
|:--|:--|
| Meteorological (direct) | `temp_2m_c`, `humidity_pct`, `dew_point_c`, `wind_speed_kmh`, `surface_pressure_hpa`, `precipitation_mm`, `cloud_cover_pct`, `solar_radiation_wm2` |
| Meteorological (derived) | `wind_dir_sin`, `wind_dir_cos`, `dew_point_depression` |
| Spatial | `latitude`, `longitude` |
| Temporal (raw) | `hour`, `day_of_week`, `month`, `day_of_year`, `season`, `is_weekend` |
| Temporal (cyclic) | `hour_sin`, `hour_cos`, `day_of_year_sin`, `day_of_year_cos` |

**Season encoding:** 1 = Winter (Dec–Feb), 2 = Summer (Mar–May), 3 = Monsoon (Jun–Sep), 4 = Post-Monsoon (Oct–Nov).

**Top features by TreeSHAP mean |SHAP| (D4.2 model):**

| Rank | Feature | Mean |SHAP| (µg/m³) |
|:--|:--|:--|
| 1 | day_of_year_cos | 10.74 |
| 2 | latitude | 7.62 |
| 3 | surface_pressure_hpa | 6.27 |
| 4 | dew_point_c | 5.82 |
| 5 | longitude | 5.49 |

---

## Model Selection and Training

Three gradient-boosted and ensemble tree models were compared using 5-Fold Spatial GroupKFold cross-validation on the 2023 training set.

| Model | Spatial CV R² (mean ± std) | Spatial CV RMSE (µg/m³) |
|:--|:--|:--|
| **LightGBM** | **0.4819 ± 0.1030** | **31.20** |
| XGBoost | 0.4557 ± 0.1322 | 31.69 |
| Random Forest | 0.3592 ± 0.2588 | 33.82 |

LightGBM was selected for its highest mean R², lowest spatial CV variance among single models, and stability across folds.

**Final LightGBM configuration (D4.2):**
- Estimators: 162 (median best_iteration across 5 folds with early stopping)
- Learning rate: 0.08
- num_leaves: 95
- min_child_samples: 50
- subsample: 0.90, colsample_bytree: 0.70
- reg_alpha: 0.05, reg_lambda: 3.0
- Random seed: 42
- Model artifact: `vaayu_ml/d4_2/models/final_model.pkl`
- SHA-256: `9fcfe538253eda41626a5153c5fdb84eaaef3e93520d045ea3ce59b08536d2cb`

---

## Validation Methodology

### Spatial GroupKFold (primary validation)

The 22 training cities are split into 5 folds by city identity, ensuring no city appears in both the training and validation set within any fold. This tests generalisation to unobserved locations rather than unobserved timestamps, which is the operationally relevant scenario.

### Temporal Holdout (secondary validation)

The entire year 2024 was withheld from all training and hyperparameter search decisions. After model freeze, a single evaluation was performed on 2024 data.

---

## Experimental Results

### Spatial GroupKFold CV (2023)

| Metric | Value |
|:--|:--|
| Mean R² | 0.4819 |
| Std R² | ± 0.1030 |
| Mean RMSE | 31.20 µg/m³ |
| Mean MAE | 21.87 µg/m³ |

### 2024 Temporal Holdout

| Metric | Value |
|:--|:--|
| R² | **0.5315** |
| RMSE | **30.92 µg/m³** |
| MAE | **18.70 µg/m³** |
| Median Absolute Error | 11.65 µg/m³ |
| Mean Bias Error | 2.25 µg/m³ (slight over-prediction) |
| Pearson r | 0.7453 |
| Spearman ρ | 0.7766 |
| N samples | 173,346 |

### Extreme Event Behaviour

| Threshold | N | Observed mean | Predicted mean | % Underpredicted |
|:--|:--|:--|:--|:--|
| PM₂.₅ > 100 | 20,153 | 147.69 | 122.51 | 69.8% |
| PM₂.₅ > 150 | 6,314 | 207.53 | 149.51 | 78.0% |
| PM₂.₅ > 250 | 1,030 | 332.48 | 185.66 | 91.0% |

The model systematically under-predicts severe pollution episodes, a known limitation of tree-based regressors trained on climatological distributions.

---

## Spatial Inference Workflow

The D5 spatial inference stage uses the frozen D4.2 model without any retraining or fine-tuning.

**Snapshot timestamp:** 15 November 2024, 12:00 IST (06:30 UTC). This is a post-monsoon period representative of peak annual pollution in the Indo-Gangetic Plain.

**Workflow:**
1. Build a 0.50° × 0.50° grid over mainland India (bounding box 8.5°–35.5°N, 68.5°–95.5°E).
2. Apply a Natural Earth 110m India land mask to retain only land cells.
3. Fetch ERA5 meteorology for each grid cell centroid from the Open-Meteo Archive API at the target timestamp.
4. Construct the 23-feature input vector for each cell.
5. Run frozen D4.2 LightGBM inference.
6. Assign a spatial support classification to each cell.
7. Write outputs to GeoJSON (`vaayu_ml/d5/spatial_outputs/pm25_spatial_predictions.geojson`).

**Grid statistics:**

| Metric | Value |
|:--|:--|
| Total India land cells | 1,095 |
| Mean predicted PM₂.₅ | 66.20 µg/m³ |
| Std predicted PM₂.₅ | 36.16 µg/m³ |
| Min predicted PM₂.₅ | 0.65 µg/m³ |
| Max predicted PM₂.₅ | 244.00 µg/m³ |

---

## Supported, Caution and Extrapolation

Each grid cell is assigned one of three support classes based on its geographic relationship to the CPCB training cities.

| Class | Criteria | Cells | % |
|:--|:--|:--|:--|
| **Supported** | Core India landmass: lat < 31°N, lon 72°–92.5°E | 930 | 84.9% |
| **Caution** | Sub-Himalayan foothills (31°–33.5°N), far NE corridor (lon > 92.5°E), western fringe (lon < 72°E) | 143 | 13.1% |
| **Extrapolation** | High Himalayan / Karakoram terrain (lat > 33.5°N) | 22 | 2.0% |

**Supported** cells fall within the geographic convex hull of the training cities. The model has seen meteorological and pollution conditions similar to what it predicts.

**Caution** cells are geographically adjacent to the training domain but represent terrain, climate or emission regimes with limited training analogues. Estimates should be treated as indicative.

**Extrapolation** cells are outside the training domain. High-altitude cells have no matching training observations; predictions are unreliable.

---

## System Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                        VAAYU System                            │
├──────────────────────────────┬─────────────────────────────────┤
│        ML Pipeline           │        Web Application          │
│  ─────────────────────────   │  ──────────────────────────     │
│  CPCB Data Pipeline          │  React 19 + TypeScript          │
│    └─ fetch_cpcb.py          │  Leaflet + react-leaflet         │
│    └─ parse_cpcb.py          │  Recharts for metrics           │
│    └─ validate_*.py          │  Tailwind CSS                   │
│                              │                                 │
│  ERA5 Meteorology            │  FastAPI Backend                │
│    └─ fetch_meteorology.py   │    └─ /predict (POST)           │
│                              │    └─ /cities (GET)             │
│  Feature Engineering         │    └─ /map (GET)                │
│    └─ d4_2/features.py       │    └─ /metrics (GET)            │
│                              │    └─ /api/health (GET)         │
│  Model Training (D4.2)       │    └─ /api/model/metrics        │
│    └─ LightGBM, 162 trees    │    └─ /api/model/feature-       │
│    └─ GroupKFold spatial CV  │         importance              │
│                              │    └─ /api/predict/all-cities   │
│  Spatial Inference (D5)      │    └─ /api/predict/city/{name}  │
│    └─ 0.50° grid             │    └─ /api/map/downscaled       │
│    └─ 1,095 India cells      │    └─ /api/health-advisory      │
│    └─ GeoJSON output         │                                 │
└──────────────────────────────┴─────────────────────────────────┘
```

---

## Technology Stack

| Layer | Technology |
|:--|:--|
| ML Models | LightGBM 4.5, XGBoost 2.1, scikit-learn 1.5 |
| Explainability | SHAP 0.45 (TreeSHAP) |
| Data processing | Pandas 2.1, NumPy 1.24 |
| Backend API | FastAPI 0.115, Uvicorn 0.30, Pydantic 2.5 |
| Frontend | React 19, TypeScript 5.8, Vite 6.2 |
| Mapping | Leaflet 1.9, react-leaflet 5.0 |
| Visualization | Recharts 3.8 |
| Styling | Tailwind CSS 4.1 |
| HTTP client | Axios 1.14 |
| Containerization | Docker + docker-compose |
| CI/CD | GitHub Actions |

---

## Repository Structure

```
VAAYU/
├── backend/
│   ├── main.py                         # FastAPI application (all endpoints)
│   └── training/                       # ML pipeline modules
│       ├── data_pipeline/              # CPCB and ERA5 data fetching
│       ├── d4/                         # D4 baseline training
│       ├── d4_1/                       # D4.1 feature experiments
│       ├── d4_2/                       # D4.2 final model training (frozen)
│       └── d5/                         # D5 spatial inference
├── src/
│   ├── App.tsx                         # Main React application
│   ├── components/
│   │   ├── SpatialLeafletMap.tsx       # Interactive PM₂.₅ map
│   │   └── PaperVisualizations.tsx     # Model evaluation figures
│   └── lib/
│       ├── api-client.ts               # Backend API calls
│       └── aq-service.ts               # Air quality utilities
├── vaayu_ml/
│   ├── d4_2/                           # D4.2 frozen model artifacts
│   │   ├── models/final_model.pkl      # Frozen LightGBM model
│   │   ├── metrics/                    # CV and holdout metrics
│   │   ├── shap/                       # SHAP analysis outputs
│   │   └── reports/                    # Technical reports
│   ├── d5/                             # D5 spatial inference artifacts
│   │   ├── spatial_outputs/            # GeoJSON and CSV outputs
│   │   ├── city_predictions/           # 22-city prediction JSON
│   │   ├── figures/                    # Publication figures
│   │   └── reports/                    # D5 reports
│   ├── authoritative_data/             # Processed datasets (provenance-tracked)
│   ├── final_system_audit/             # End-to-end audit reports
│   └── [d4/, d4_1/]                    # Historical stage artifacts
├── public/vaayu_ml/                    # Static JSON served by frontend
├── tests/                              # pytest test suite
├── docs/                               # Technical documentation
├── paper_visualizations/               # Publication-quality figures
├── legacy/                             # Superseded scripts and outputs
├── requirements.txt                    # Python dependencies
├── package.json                        # Node.js dependencies
├── docker-compose.yml                  # Docker deployment
├── Dockerfile / Dockerfile.frontend    # Container definitions
└── .github/workflows/ci-cd.yml         # CI/CD pipeline
```

---

## Installation and Execution

### Prerequisites

- Python 3.11+
- Node.js 18+
- Docker (optional)

### Python environment

```bash
git clone https://github.com/VarunKrishnaC-18/VAAYU-India-Air-Quality-Downscaler--UROP-.git
cd VAAYU-India-Air-Quality-Downscaler--UROP-

python3.11 -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate.bat     # Windows

pip install -r requirements.txt
```

Alternatively, use the provided Conda environment:

```bash
conda env create -f environment.yml
conda activate vaayu-air-quality
```

### Run the backend

```bash
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
# Interactive docs: http://localhost:8000/docs
```

### Run the frontend

```bash
npm install
npm run dev
# Application: http://localhost:5173
```

### Docker (both services)

```bash
docker-compose up
# Frontend: http://localhost:5173
# Backend:  http://localhost:8000
```

---

## API Endpoints

All endpoints are served by the FastAPI backend at `http://localhost:8000`.

| Method | Path | Description |
|:--|:--|:--|
| GET | `/` | Service health, model SHA-256, feature count |
| GET | `/cities` | 22 CPCB city synoptic predictions (D5) |
| GET | `/map` | Full D5 GeoJSON (1,095 cells) |
| GET | `/metrics` | D4.2 model performance metrics |
| POST | `/predict` | Live 23-feature LightGBM inference |
| GET | `/api/health` | Deep health check with all asset status |
| GET | `/api/model/metrics` | Detailed model metrics |
| GET | `/api/model/feature-importance` | D4.2 TreeSHAP rankings |
| GET | `/api/predict/all-cities` | All 22 city predictions |
| GET | `/api/predict/city/{city_name}` | Single city prediction |
| GET | `/api/map/downscaled` | Downscaled spatial prediction layer |
| GET | `/api/health-advisory` | CPCB NAQI health classification for a PM₂.₅ value |

**Example — live point inference:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

---

## Running Tests

```bash
pytest tests/ -v
```

The test suite covers the data pipeline, feature engineering, D4 and D4.2 model validation, D5 spatial inference, and backend integration.

---

## Limitations and Future Scope

**Current limitations:**

- The model is trained on 22 CPCB-monitored cities; performance degrades in geographic Extrapolation zones.
- Severe pollution episodes (PM₂.₅ > 150 µg/m³) are systematically under-predicted.
- Spatial resolution is nominal 0.50° (~55 km). The effective information resolution is constrained by the ERA5 native grid (0.25°, ~28 km).
- The spatial inference snapshot represents a single point in time; the system does not currently support continuous temporal inference.
- The India boundary mask used for grid cell selection is derived from Natural Earth 110m data; small islands and disputed territories may be inconsistently included.

**Future directions:**

- Extend training to include additional CPCB cities as monitoring density increases.
- Incorporate boundary layer height (BLH) as a predictor to improve winter inversion modelling.
- Increase temporal inference frequency to daily or sub-daily maps.
- Add probabilistic prediction intervals using quantile regression or conformal prediction.
- Develop a corrected extreme-event branch for high-pollution episodes.

---

## Data and Model Provenance

| Artifact | SHA-256 |
|:--|:--|
| Authoritative joined dataset (D3) | `98fb8d606b7695c52e713c54493523182596bee81f1271ace1fc6389654281d1` |
| Frozen D4.2 LightGBM model | `9fcfe538253eda41626a5153c5fdb84eaaef3e93520d045ea3ce59b08536d2cb` |

All scientific artifacts are preserved under `vaayu_ml/` with detailed provenance reports in `vaayu_ml/final_system_audit/`.

---

## License

MIT License. See `LICENSE` for details.

---

*VAAYU — Undergraduate Research Opportunity Programme (UROP)*
