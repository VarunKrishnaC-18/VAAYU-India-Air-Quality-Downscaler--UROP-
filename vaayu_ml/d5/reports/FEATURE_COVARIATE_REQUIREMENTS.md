# VAAYU D5 — Feature Covariate Requirements for Spatial Inference

## 1. Overview
The frozen D4.2 LightGBM model requires 23 numerical predictors. To generate spatially continuous PM2.5 predictions, every prediction cell $(lat_i, lon_j)$ at timestamp $t$ must be populated with mathematically valid, physically defensible covariates.

This audit evaluates the spatial and temporal nature of each predictor, its data source, resolution, and handling method.

---

## 2. Feature Covariate Classification Table

| Feature Name | Type | Unit | Primary Source | Spatially Varying | Temporally Varying | Required for Inference | Available at Grid Resolution | Expected Missingness | Handling Method |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `temp_2m_c` | Continuous | °C | ECMWF ERA5 reanalysis | YES | YES | YES | 0.25° (~28 km) | < 0.01% | Bilinear spatial interpolation from 0.25° grid |
| `humidity_pct` | Continuous | % | ECMWF ERA5 reanalysis | YES | YES | YES | 0.25° (~28 km) | < 0.01% | Bilinear spatial interpolation from 0.25° grid |
| `dew_point_c` | Continuous | °C | ECMWF ERA5 reanalysis | YES | YES | YES | 0.25° (~28 km) | < 0.01% | Bilinear spatial interpolation from 0.25° grid |
| `wind_speed_kmh` | Continuous | km/h | ECMWF ERA5 reanalysis | YES | YES | YES | 0.25° (~28 km) | < 0.01% | Bilinear spatial interpolation from 0.25° grid |
| `surface_pressure_hpa` | Continuous | hPa | ECMWF ERA5 reanalysis | YES | YES | YES | 0.25° (~28 km) | < 0.01% | Barometric hypsometric / bilinear interpolation |
| `precipitation_mm` | Continuous | mm | ECMWF ERA5 reanalysis | YES | YES | YES | 0.25° (~28 km) | < 0.01% | Bilinear spatial interpolation from 0.25° grid |
| `cloud_cover_pct` | Continuous | % | ECMWF ERA5 reanalysis | YES | YES | YES | 0.25° (~28 km) | < 0.01% | Bilinear spatial interpolation from 0.25° grid |
| `solar_radiation_wm2` | Continuous | W/m² | ECMWF ERA5 reanalysis | YES | YES | YES | 0.25° (~28 km) | < 0.01% | Bilinear spatial interpolation from 0.25° grid |
| `wind_dir_sin` | Circular | [-1, 1] | Derived: $\sin(\theta \cdot \pi/180)$ | YES | YES | YES | Derived | 0.0% | Computed from wind direction grid |
| `wind_dir_cos` | Circular | [-1, 1] | Derived: $\cos(\theta \cdot \pi/180)$ | YES | YES | YES | Derived | 0.0% | Computed from wind direction grid |
| `dew_point_depression` | Continuous | °C | Derived: $T - T_d$ | YES | YES | YES | Derived | 0.0% | Computed from interpolated $T$ and $T_d$ |
| `latitude` | Spatial | °N | Grid Coordinate | YES | NO | YES | Exact Grid | 0.0% | Exact centroid coordinate |
| `longitude` | Spatial | °E | Grid Coordinate | YES | NO | YES | Exact Grid | 0.0% | Exact centroid coordinate |
| `hour` | Temporal | [0-23] | Prediction Timestamp | NO | YES | YES | Timestamp | 0.0% | Derived from inference timestamp |
| `day_of_week` | Temporal | [0-6] | Prediction Timestamp | NO | YES | YES | Timestamp | 0.0% | Derived from inference timestamp |
| `month` | Temporal | [1-12] | Prediction Timestamp | NO | YES | YES | Timestamp | 0.0% | Derived from inference timestamp |
| `day_of_year` | Temporal | [1-366] | Prediction Timestamp | NO | YES | YES | Timestamp | 0.0% | Derived from inference timestamp |
| `is_weekend` | Binary | [0, 1] | Prediction Timestamp | NO | YES | YES | Timestamp | 0.0% | Derived from inference timestamp |
| `season` | Categorical | [0-3] | Derived: IMD Season | NO | YES | YES | Timestamp | 0.0% | Derived from month |
| `hour_sin` | Cyclical | [-1, 1] | Derived: $\sin(2\pi h / 24)$ | NO | YES | YES | Timestamp | 0.0% | Computed from hour |
| `hour_cos` | Cyclical | [-1, 1] | Derived: $\cos(2\pi h / 24)$ | NO | YES | YES | Timestamp | 0.0% | Computed from hour |
| `day_of_year_sin` | Cyclical | [-1, 1] | Derived: $\sin(2\pi \text{doy} / 365)$ | NO | YES | YES | Timestamp | 0.0% | Computed from day of year |
| `day_of_year_cos` | Cyclical | [-1, 1] | Derived: $\cos(2\pi \text{doy} / 365)$ | NO | YES | YES | Timestamp | 0.0% | Computed from day of year |

---

## 3. Structural Information Findings
1. **Purely Meteorological Inputs:** 8 primary physical variables (`temp_2m_c`, `humidity_pct`, `dew_point_c`, `wind_speed_kmh`, `surface_pressure_hpa`, `precipitation_mm`, `cloud_cover_pct`, `solar_radiation_wm2`) are supplied by atmospheric reanalysis at $0.25^\circ \times 0.25^\circ$ native grid spacing (~28 km).
2. **Deterministic Derived Meteorological Variables:** 3 variables (`wind_dir_sin`, `wind_dir_cos`, `dew_point_depression`) are deterministic transformations of the primary meteorological fields.
3. **Purely Coordinate Inputs:** 2 spatial variables (`latitude`, `longitude`) are exactly known for every cell centroid.
4. **Purely Calendar Inputs:** 10 temporal variables (`hour`, `day_of_week`, `month`, `day_of_year`, `is_weekend`, `season`, `hour_sin`, `hour_cos`, `day_of_year_sin`, `day_of_year_cos`) are spatially uniform for a given synchronous observation hour across the subcontinent.

**Resolution Implication:**
Because the primary meteorological drivers originate from ECMWF ERA5 reanalysis at $0.25^\circ$ (~28 km) resolution, evaluating the model on a finer spatial grid (e.g. $0.10^\circ$ or $0.05^\circ$) samples the smoothly interpolated meteorological field combined with exact spatial coordinates $(lat, lon)$. It provides high-granularity visual mapping, but does **not** create localized micro-urban meteorological variations below $0.25^\circ$.
