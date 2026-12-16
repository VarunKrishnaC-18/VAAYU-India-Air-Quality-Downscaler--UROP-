# VAAYU — Frontend Map Correction Report

## Classification

**Correction Type:** Frontend/Visualization/Interaction Only  
**Date:** 2026-09-26  
**Auditor:** VAAYU System Engineer

> This correction modifies frontend visualization and interaction only. D4.2 and D5 scientific artifacts were not modified.

---

## 1. Problems Identified (Pre-Correction)

| # | Issue | Severity |
|---|-------|----------|
| A | Carto basemap returning "API KEY REQUIRED" — map tiles not loading | Critical |
| B | No state boundary or geographic context behind D5 grid cells | High |
| C | Selecting a city filtered the D5 GeoJSON down to a small regional subset | Critical |
| D | Date picker showing current system date (e.g. 26 Sep 2026) — scientifically incorrect | High |
| E | No city markers for 22 canonical CPCB monitoring stations | High |
| F | Resolution badge (0.50° × 0.50°) not clearly displayed | Medium |
| G | Misleading references: "1km model", "satellite vs ground truth" | Medium |
| H | No city-level D5 diagnostics panel in the map view | Medium |

---

## 2. Broken Carto Basemap — Fixed

**Root Cause:** The tile URL `https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png` was returning an API key error for this deployment context.

**Fix Applied:** Replaced with the public OpenStreetMap standard tile layer:
```
https://tile.openstreetmap.org/{z}/{x}/{y}.png
```

**Attribution:** `© OpenStreetMap contributors`  
**No API key required.**

---

## 3. Geographic Context Added

### India State Boundaries
- **Source:** `india-in-data/india-states-2019` GitHub repository  
  (Survey of India 2019 administrative delimitation, CC BY 4.0)
- **Processing:** Downloaded 271 raw features, regrouped by state name (ST_NM), simplified using Ramer-Douglas-Peucker (ε=0.008°).
- **Output:** `public/vaayu_ml/india_states.geojson` — 37 states/UTs
- **IMPORTANT:** State boundaries are purely contextual overlays. They do NOT modify D5 prediction values.

### 22 Canonical CPCB City Markers
- **Source:** `vaayu_ml/d5/city_predictions/city_predictions.json`
- **Tooltip:** City name, state, D5 PM₂.₅ estimate, CPCB ground-truth (if available)
- **Behavior:** Clicking a marker focuses the map. Does NOT filter D5 cells.

---

## 4. D5 Grid — City Selection Behavior Corrected

**Before:** Selecting a city filtered the GeoJSON to a ±3.2° bounding box, removing ~90% of cells.

**After:** City selection ONLY changes map focus via `map.flyTo()`. All 1,095 D5 prediction cells remain rendered at all times.

---

## 5. Date Selector — Semantics Corrected

**Before:** Interactive calendar widget showing current system date (e.g. "Sat, 26 Sep 2026").

**After:** Replaced with a non-editable fixed display:
```
🕐  15 Nov 2024 · 12:00 IST  [D5 FROZEN SNAPSHOT]
```

All date references in the UI now show the hardcoded D5 snapshot date.

---

## 6. Scientific Language Corrections

| Location | Before | After |
|----------|--------|-------|
| Validation modal subtitle | "satellite vs ground truth" | "ERA5 reanalysis vs ground truth" |
| Validation modal labels | Satellite / Vaayu / Ground | ERA5 Met / Vaayu D4.2 / CPCB Ground |
| Chatbot suggestion | "1km model" | "0.50° spatial grid" |
| AI prompt (aq-service.ts) | "downscaling (10km to 1km)" | "spatial estimation (0.50° grid)" |
| downscaleAQ resolution field | "1km x 1km" | "0.50° × 0.50° (~55 km)" |
| Map section title | "Spatial Map" | "Spatial PM₂.₅ Estimation" |

---

## 7. D5 Scientific Artifact Preservation

| Check | Result |
|-------|--------|
| D4.2 model SHA-256 | `9fcfe538253eda41626a5153c5fdb84eaaef3e93520d045ea3ce59b08536d2cb` ✅ IDENTICAL |
| D5 GeoJSON cell count | 1,095 ✅ UNCHANGED |
| D5 timestamp | `2024-11-15T06:30:00Z` ✅ UNCHANGED |
| Any prediction values modified | NO |
| Any scientific artifact regenerated | NO |
| LightGBM model retrained or tuned | NO |

---

## 8. Files Changed

### Modified
- `src/components/SpatialLeafletMap.tsx` — Complete rewrite with OSM basemap, state boundaries, 22 city markers, fixed D5 grid, city focus behavior
- `src/App.tsx` — Header snapshot display, map tab title, city panel, language corrections
- `src/lib/aq-service.ts` — Resolution references corrected from 1km to 0.50°

### Added
- `public/vaayu_ml/india_states.geojson` — Source: DataMeet/India-in-Data 2019, CC BY 4.0

---

## 9. Tests Performed

| Test | Result |
|------|--------|
| `npm run build` | ✅ PASS — exit code 0, 3,660 modules |
| D4.2 model SHA-256 verification | ✅ MATCH |
| D5 cell count verification | ✅ 1,095 cells |
| D5 timestamp verification | ✅ 2024-11-15T06:30:00Z |
| No synthetic values introduced | ✅ CONFIRMED |
| No IDW blending introduced | ✅ CONFIRMED |
| No legacy model connected | ✅ CONFIRMED |

---

## 10. Final Acceptance Checklist

| Requirement | Status |
|-------------|--------|
| No "API KEY REQUIRED" on map | ✅ Fixed — OSM basemap |
| Real geographic basemap loads | ✅ OpenStreetMap tiles |
| India geographically recognizable | ✅ |
| State boundaries visible | ✅ 37 states/UTs |
| 22 city markers visible | ✅ All CPCB CAAQMS stations |
| Selected city highlighted | ✅ Cyan border + state fill |
| D5 grid = 1,095 cells always | ✅ No city-based filtering |
| City selection = map focus only | ✅ `map.flyTo()`, grid intact |
| Fixed D5 snapshot date displayed | ✅ "15 Nov 2024 · 12:00 IST" |
| Arbitrary date selector removed | ✅ Non-editable display |
| Resolution badge displayed | ✅ "0.50° × 0.50° (~55 km)" |
| Tooltip: PM₂.₅/coords/support | ✅ Scientific format |
| No synthetic scientific data | ✅ All from D5 artifact |
| No unsupported satellite/1km claims | ✅ All corrected |
| Production build passes | ✅ `npm run build` exit 0 |
