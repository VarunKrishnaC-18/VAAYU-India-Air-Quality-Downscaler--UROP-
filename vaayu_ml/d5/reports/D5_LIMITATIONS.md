# VAAYU D5 — Scientific Limitations

## 1. Purpose

This document transparently documents all known methodological limitations of the VAAYU D5 spatial PM₂.₅ inference system, as required for responsible scientific publication and for honest patent claim scoping.

---

## 2. Spatial Resolution Limitations

### L-1: Meteorological Input Resolution
**Effective physical resolution: ~28 km (0.25°)**

The primary meteorological drivers are sourced from ECMWF ERA5 reanalysis at 0.25° × 0.25° native grid spacing (~28 km). The prediction grid at 0.50° spacing evaluates the model on a coarser grid. Evaluating on an even finer grid (e.g., 0.10°) would use bilinear interpolation of the ERA5 meteorology and would not generate new meteorological information below 0.25°.

**Implication:** VAAYU D5 does NOT claim 55-km independently resolved spatial information. It claims mesoscale (~25–30 km ERA5-determined) meteorological spatial variability combined with exact spatial coordinate $(lat, lon)$ predictors.

**Claims that are NOT supported:**
- "1 km resolution PM₂.₅ mapping"
- "Sub-urban resolved air quality"
- "Street-level pollution mapping"

---

## 3. Temporal Limitations

### L-2: Single Synoptic Snapshot
The spatially continuous prediction in D5 represents a **single synoptic hour** (2024-11-15 06:30 UTC). It does not represent annual mean, seasonal mean, or diurnal cycle. The choice of November 15 is representative of peak post-monsoon pollution season.

### L-3: Temporal Representativeness
The synoptic inference may not be representative of Indian summer monsoon conditions (June–September), when PM₂.₅ is typically suppressed by wet deposition.

---

## 4. Model Limitations

### L-4: Feature Set Constraints
The 23-feature set includes only routinely available meteorological predictors and calendar/coordinate inputs. It does NOT include:
- Satellite aerosol optical depth (AOD)
- Chemical transport model outputs
- Boundary layer height (tested in D4.1 experiment; did not improve generalization)
- Emission inventory data (traffic, industry, agricultural burning)

**Implication:** The model cannot distinguish anthropogenic source-type differences between cities. All local pollution signals are captured implicitly through the latitude/longitude spatial coordinates.

### L-5: Out-of-Distribution Urban Extremes
Delhi on extreme pollution episodes (PM₂.₅ > 500 µg/m³) may produce underpredictions, as the training data mean for Delhi is ~100 µg/m³ and extreme outliers are underweighted in LightGBM's L2 objective. This is visible in the synoptic Delhi prediction (226.96 µg/m³ predicted vs 344.99 µg/m³ observed).

### L-6: Negative R² in Low-Variance Cities
Mumbai and Thiruvananthapuram show negative R² values. This occurs because their PM₂.₅ annual temporal variance is low (coastal maritime conditions) and the model tends to predict the "city average" rather than capturing local variability. This does not indicate a systematically wrong prediction — it indicates the model is not adding value beyond the temporal mean for these cities.

---

## 5. Spatial Domain Limitations

### L-7: EXTRAPOLATION Zones (22 cells)
Cells with latitude > 33.5°N (Karakoram/Ladakh terrain) are classified as EXTRAPOLATION. These areas were not covered by any training city. Model predictions in these zones may reflect erroneous extrapolation of lowland India meteorological patterns to high-altitude terrain. **These cells should NOT be used for any scientific or policy claim.**

### L-8: Islands and Maritime Areas
No marine cells are included in the prediction grid (land-masked). Lakshadweep, Andaman & Nicobar islands are outside the spatial domain.

### L-9: Frontier and Border Regions
Predictions in far northeast India (Arunachal, Manipur) and western border regions (Rajasthan-Pakistan border) are classified as CAUTION due to sparse training city coverage in those zones.

---

## 6. Data Source Limitations

### L-10: CPCB Station Representativeness
CPCB monitoring stations are predominantly located in urban centers. They are not statistically representative of rural, peri-urban, or forested India. The model trained on city-averaged CPCB data is therefore most applicable to urban and peri-urban domains.

### L-11: ERA5 Representativeness in Complex Terrain
In complex terrain (Western Ghats, Himalayas), ERA5 orography is smoothed and may not represent local valley winds, katabatic flows, or fog-trapping inversions.

---

## 7. Claims This System Supports (For Reference)

| Claim | Supported? |
|:---|:---|
| ML-based PM₂.₅ estimation from meteorological predictors | ✅ Yes |
| Temporal generalization to unseen 2024 data | ✅ Yes (R² = 0.5315) |
| Spatial generalization across city-disjoint folds | ✅ Yes (CV R² = 0.4819) |
| Continuous India-wide PM₂.₅ map generation | ✅ Yes (mesoscale, ~28 km effective) |
| Satellite-free PM₂.₅ estimation | ✅ Yes |
| "Real-time" air quality prediction | ❌ No — uses ERA5 reanalysis (not real-time) |
| 1 km resolution mapping | ❌ No — ERA5 native ~28 km |
| Satellite-based | ❌ No satellite inputs used |
| Sentinel-5P data integration | ❌ No |
| Copernicus data integration | ❌ No |

---

*This limitations document is intended to provide full scientific transparency and to bound responsible claims in research publications and patent applications.*
