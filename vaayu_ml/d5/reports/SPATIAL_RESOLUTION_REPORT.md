# VAAYU D5 — Spatial Resolution and Information Capacity Report

## 1. Executive Summary
This report defines and clarifies the spatial resolution, information capacity, and geometric grid spacing of the VAAYU D5 air-quality estimation field.

A common pitfall in geospatial machine learning is equating **grid evaluation spacing** with **physical information resolution**. This report scientifically delineates the distinctions among training resolution, predictor resolution, prediction grid spacing, and effective information content.

---

## 2. Multi-Tier Resolution Hierarchy

| Tier | Component | Nominal Resolution | Physical Scale | Description & Constraints |
| :--- | :--- | :---: | :---: | :--- |
| **Tier A** | Model Training Resolution | Point / City-Centroid | ~10 – 30 km radius | 22 canonical Indian urban airsheds with aggregated CPCB CAAQMS monitoring networks. |
| **Tier B** | Meteorological Predictor Resolution | $0.25^\circ \times 0.25^\circ$ | ~28 km × 28 km | ECMWF ERA5 seamless atmospheric reanalysis grid providing temperature, pressure, wind, moisture, and radiation. |
| **Tier C** | Inference Grid Spacing | $0.25^\circ$ (Primary) / $0.10^\circ$ (Display) | ~11 – 28 km | Geometric lattice at which the model function $f(\mathbf{x})$ is numerically evaluated. |
| **Tier D** | Effective Information Resolution | **~25 – 30 km (Mesoscale)** | **Regional Airshed** | The true physical scale at which independent spatial atmospheric variation can be resolved without sub-grid proxies. |

---

## 3. Why Claims of "1 km Resolution" are Unsupported in Pure Reanalysis Models
1. **Predictor Support Scale:** The underlying meteorological drivers (ERA5) have an intrinsic physical grid resolution of approximately 28 km ($0.25^\circ$). Bilinearly interpolating a 28 km grid onto a 1 km grid creates smoother visual contours, but does **not** introduce new micro-scale information (e.g., street canyons, localized traffic corridors, hyper-local convective thermals).
2. **Absence of High-Resolution Land-Use/Emission Covariates:** The frozen D4.2 model relies on reanalysis meteorology and coordinates. It does not ingest 1 km satellite AOD, 1 km road density, or localized high-resolution emission inventories.
3. **Scientific Integrity Mandate:** Therefore, VAAYU D5 explicitly rejects claims of "1 km resolution accuracy" and characterizes its spatial output as a **mesoscale regional air quality estimation field (~28 km physical resolution evaluated on a continuous coordinate lattice)**.

---

## 4. Prediction Grid Configuration
The primary D5 spatial prediction domain covers the continental Indian landmass and primary urban-industrial airsheds:
- **Latitude Bounds:** $8.0^\circ\text{N}$ to $36.0^\circ\text{N}$
- **Longitude Bounds:** $68.0^\circ\text{E}$ to $96.0^\circ\text{E}$
- **Primary Grid Spacing:** $\Delta lat = 0.25^\circ, \Delta lon = 0.25^\circ$ (~28 km)
- **Coordinate Reference System (CRS):** EPSG:4326 (WGS 84 geographic latitude/longitude)
- **Spatial Support Classification:**
  - `SUPPORTED`: Grid cells located within the convex spatial envelope and elevation bounds of the 22 training urban domains with standard meteorological conditions.
  - `CAUTION`: Cells near geographic perimeter boundaries or semi-arid desert/himalayan elevation transitions.
  - `EXTRAPOLATION`: Marine cells or high-altitude terrain outside the training covariate distribution.
