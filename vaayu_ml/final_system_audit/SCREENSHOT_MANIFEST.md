# VAAYU — Screenshot Manifest for Faculty / Patent-Feasibility Report

**Note:** Screenshots must be captured manually from the running application.

**Backend:** `python3 -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000`
**Frontend:** `npm run dev` → http://localhost:5173

---

## Recommended Screenshots

| # | Screen | Tab / Page | What to Capture | Report Use |
|:---:|:---|:---|:---|:---|
| 1 | **Dashboard Overview** | Dashboard | City PM₂.₅ cards for all 22 cities, model metrics panel (R² = 0.4819 / 0.5315), system health | Faculty + Patent |
| 2 | **Interactive Spatial Map — Full** | Spatial PM₂.₅ Estimation | Full-width D5 choropleth with all 1,095 cells color-coded by NAQI; state boundaries; city markers; AQI legend | Faculty + Patent |
| 3 | **Interactive Map — Tooltip** | Spatial PM₂.₅ Estimation | Hover tooltip on a Delhi-region high-PM₂.₅ grid cell showing: PM₂.₅ value, NAQI category, support_flag: SUPPORTED, coordinates | Faculty + Patent |
| 4 | **Interactive Map — Extrapolation Zone** | Spatial PM₂.₅ Estimation | Tooltip on a Himalayan cell with support_flag: EXTRAPOLATION | Patent |
| 5 | **SHAP Feature Importance** | Research / Validation Modal | Bar chart of top 23 features by mean |SHAP|; day_of_year_cos rank 1 | Faculty + Patent |
| 6 | **Model Comparison Chart** | Dashboard / Research | Bar chart comparing LightGBM vs XGBoost vs RandomForest spatial CV R² | Faculty |
| 7 | **AQI Filter Active** | Spatial PM₂.₅ Estimation | Map with AQI filter applied (e.g., showing only "Very Poor" and "Severe" cells) | Faculty |
| 8 | **City Selection Panel** | Spatial PM₂.₅ Estimation | City selected (e.g., Delhi), focused view with state highlighted, model estimate shown | Faculty |
| 9 | **Data & Methodology Tab** | Data & Methodology | Provenance table and validation documentation | Faculty |
| 10 | **API Health Endpoint** | Browser → http://localhost:8000/api/health | JSON response showing model SHA-256, feature count, artifact status | Patent |

---

## Existing Figures (No Screenshot Needed)

These exist as static files in the repository:

| Figure | Path | Use |
|:---|:---|:---|
| India-wide spatial PM₂.₅ map | `vaayu_ml/d5/paper_figures/Figure_1_PM25_Spatial_Map.png` | Faculty + Patent |
| Observed vs Predicted scatter | `vaayu_ml/d5/paper_figures/Figure_2_Obs_vs_Pred.png` | Faculty + Patent |
| Per-city bias chart | `vaayu_ml/d5/paper_figures/Figure_3_City_Bias.png` | Faculty |
| Per-city R² chart | `vaayu_ml/d5/paper_figures/Figure_4_City_R2.png` | Faculty |
| ML vs IDW comparison | `vaayu_ml/d5/paper_figures/Figure_5_ML_vs_IDW.png` | Faculty + Patent |
| Support classification map | `vaayu_ml/d5/paper_figures/Figure_6_Support_Classification.png` | Faculty + Patent |
| PM₂.₅ distribution | `vaayu_ml/d5/paper_figures/Figure_7_Distribution.png` | Faculty |
| SHAP bar chart | `vaayu_ml/d4_2/shap/shap_bar.png` | Faculty + Patent |
| SHAP beeswarm | `vaayu_ml/d4_2/shap/shap_summary.png` | Faculty + Patent |
| Parity plot | `vaayu_ml/d4_2/figures/parity_plot.png` | Faculty |

