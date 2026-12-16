"""Generate IEEE-quality paper visuals using saved training artifacts.

Outputs are written to paper_visualizations as PNG only.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import shap
import matplotlib as mpl
from scipy.signal import savgol_filter
from sklearn.metrics import r2_score, mean_squared_error
try:
    from shapely.geometry import shape, Point
    SHAPELY_AVAILABLE = True
except Exception:
    SHAPELY_AVAILABLE = False
from scipy.interpolate import Rbf
from scipy.spatial import ConvexHull

BASE = Path(__file__).resolve().parents[1]
ML_DIR = BASE / "vaayu_ml"
OUT_DIR = BASE / "paper_visualizations"
OUT_DIR.mkdir(exist_ok=True)


def setup_ieee_style():
    """Apply a clean IEEE-friendly visual style."""
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.25,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def save_pub_figure(fig, stem):
    """Save figure as a high-resolution PNG."""
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=600)


def cleanup_outputs():
    """Remove stale files that are no longer part of the paper figure set."""
    for pdf_file in OUT_DIR.glob("*.pdf"):
        try:
            pdf_file.unlink()
        except FileNotFoundError:
            pass
    legacy_png = OUT_DIR / "aqi_ranking.png"
    if legacy_png.exists():
        legacy_png.unlink()

setup_ieee_style()
cleanup_outputs()

# Load artifacts
features = json.loads((ML_DIR / "features.json").read_text(encoding="utf-8"))
df = pd.read_csv(ML_DIR / "training_data.csv")
scaler = joblib.load(ML_DIR / "scaler.pkl")
models = {
    "XGBoost": joblib.load(ML_DIR / "model_xgboost.pkl"),
    "RandomForest": joblib.load(ML_DIR / "model_rf.pkl"),
    "LightGBM": joblib.load(ML_DIR / "model_lgb.pkl"),
}

advanced_model = None
advanced_scaler = None
advanced_metrics = None
if (ML_DIR / "model_best_advanced.pkl").exists() and (ML_DIR / "scaler_advanced.pkl").exists():
    advanced_model = joblib.load(ML_DIR / "model_best_advanced.pkl")
    advanced_scaler = joblib.load(ML_DIR / "scaler_advanced.pkl")
if (ML_DIR / "advanced_model_metrics.json").exists():
    advanced_metrics = json.loads((ML_DIR / "advanced_model_metrics.json").read_text(encoding="utf-8"))

primary_model = models["XGBoost"]
primary_scaler = scaler
primary_model_label = "XGBoost"
if advanced_model is not None and advanced_scaler is not None:
    primary_model = advanced_model
    primary_scaler = advanced_scaler
    primary_model_label = "XGBoost"

# Prepare feature matrix (ensure numeric and fill medians)
X = df.reindex(columns=features).copy()
for c in X.columns:
    X[c] = pd.to_numeric(X[c], errors='coerce')
X = X.fillna(X.median(numeric_only=True))
y = pd.to_numeric(df["pm25_mean"], errors="coerce").fillna(df["pm25_mean"].median())

# scale features if scaler available
X_scaled = scaler.transform(X)

# Temporal split (matches training workflow and avoids leakage)
if "date" in df.columns:
    split_df = df.copy()
    split_df["_date_dt"] = pd.to_datetime(split_df["date"], errors="coerce")
    split_df = split_df.sort_values("_date_dt", kind="stable")
    split_idx = int(0.8 * len(split_df))
    train_idx = split_df.index[:split_idx]
    test_idx = split_df.index[split_idx:]
else:
    split_idx = int(0.8 * len(df))
    train_idx = df.index[:split_idx]
    test_idx = df.index[split_idx:]

X_test = X.loc[test_idx]
Xs_test = X_scaled[test_idx]
y_test = y.loc[test_idx].values

# Utility: inverse transform target (models trained on log1p)
def inverse_target(pred):
    return np.expm1(pred)

# Evaluate models on test set and collect metrics & predictions
results = {}
for name, model in models.items():
    pred_log = model.predict(Xs_test)
    pred = inverse_target(np.asarray(pred_log, dtype=float))
    r2 = r2_score(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    mae = np.mean(np.abs(y_test - pred))
    results[name] = {
        'pred': pred,
        'r2': r2,
        'rmse': rmse,
        'mae': mae,
    }

# Determine plotting axis limits
all_actual = y_test
all_pred = np.concatenate([results[m]['pred'] for m in results])
lo = max(0.0, float(min(np.min(all_actual), np.min(all_pred)) - 5.0))
hi = float(max(np.max(all_actual), np.max(all_pred)) + 5.0)

best_base_model_name = max(models.keys(), key=lambda k: results[k]["r2"])

# Add advanced best model to comparison if available
if advanced_model is not None and advanced_scaler is not None:
    adv_pred = inverse_target(np.asarray(advanced_model.predict(advanced_scaler.transform(X_test)), dtype=float))
    adv_r2 = r2_score(y_test, adv_pred)
    adv_rmse = mean_squared_error(y_test, adv_pred) ** 0.5
    adv_mae = np.mean(np.abs(y_test - adv_pred))
    results["XGBoost (Advanced)"] = {
        "pred": adv_pred,
        "r2": adv_r2,
        "rmse": adv_rmse,
        "mae": adv_mae,
    }

if "XGBoost (Advanced)" in results:
    primary_model = advanced_model
    primary_scaler = advanced_scaler
    primary_model_label = "XGBoost"

# 1) Model comparison — publication-quality 2x2 layout
# Ensure consistent scaling across panels
model_order = ["XGBoost", "RandomForest", "LightGBM", "XGBoost (Advanced)"]
present_models = [m for m in model_order if m in results]
n_panels = len(present_models)
fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4), dpi=300, sharex=True, sharey=True)
axes = axes.reshape(-1)

# Choose scientific palettes per model (distinct but muted)
palette_map = {
    "XGBoost": mpl.cm.Blues(0.6),
    "RandomForest": mpl.cm.Greens(0.6),
    "LightGBM": mpl.cm.Purples(0.6),
    "XGBoost (Advanced)": mpl.cm.Oranges(0.6),
}

# Common plotting params
marker_size = 18
marker_alpha = 0.25
diag_x = [lo, hi]

for idx, model_name in enumerate(present_models):
    ax = axes[idx]
    res = results[model_name]
    color = palette_map.get(model_name, mpl.cm.Greys(0.6))

    # scatter — small markers, low alpha
    ax.scatter(y_test, res["pred"], s=marker_size, alpha=marker_alpha, color=color, edgecolors='none')

    # Ideal-fit diagonal
    ax.plot(diag_x, diag_x, linestyle='--', color='black', linewidth=0.9)

    # Thin regression line for visual guidance (no slope annotation)
    try:
        m, b = np.polyfit(y_test, res["pred"], 1)
        ax.plot(diag_x, [m * xx + b for xx in diag_x], color=color, linewidth=1.0, alpha=0.9)
    except Exception:
        pass

    # Metrics text box: show R2, RMSE, MAE
    metrics_text = f"$R^2$={res['r2']:.3f}\nRMSE={res['rmse']:.2f}\nMAE={res['mae']:.2f}"
    ax.text(0.03, 0.97, metrics_text, transform=ax.transAxes, va='top', ha='left', fontsize=8,
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=4))

    # Subplot titles as requested (short model name)
    short_title = model_name.replace(' (Advanced)', ' (Optimized)') if 'Advanced' in model_name else model_name
    ax.set_title(short_title, fontsize=10, fontweight='regular')

    # Axis limits and aspect
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect('equal', adjustable='box')

    # Subtle gridlines
    ax.grid(True, linestyle='--', color='#e9e9e9', linewidth=0.6)

# Turn off any unused subplots
for j in range(n_panels, 4):
    axes[j].axis('off')

# Remove repeated axis labels: x label only bottom row, y label only left column
arr = axes.reshape(2,2)
for i, ax in enumerate(arr[:,0]):
    ax.set_ylabel('Observed PM$_{2.5}$ (μg/m$^3$)')
for ax in arr[1,:]:
    ax.set_xlabel('Predicted PM$_{2.5}$ (μg/m$^3$)')

fig.suptitle('Model Comparison on Temporal Holdout Test Set', fontsize=11, fontweight='bold')
fig.tight_layout()
save_pub_figure(fig, "model_comparison_test")
plt.close(fig)

# 2) Feature importance from best-performing model, simplified for appendix use
best_model_name = primary_model_label
best_model = primary_model
best_model_scaler = primary_scaler

# Extract feature importances robustly
if hasattr(best_model, 'feature_importances_'):
    raw_imp = np.array(best_model.feature_importances_, dtype=float)
elif hasattr(best_model, 'coef_'):
    raw_imp = np.abs(np.asarray(best_model.coef_, dtype=float)).ravel()
else:
    # Fallback: use provided feature_importance.json if present
    try:
        fi = json.loads((ML_DIR / 'feature_importance.json').read_text(encoding='utf-8'))
        imp_map = {row['feature']: float(row.get('importance', 0.0)) for row in fi}
        raw_imp = np.array([imp_map.get(f, 0.0) for f in features], dtype=float)
    except Exception:
        raw_imp = np.zeros(len(features), dtype=float)

# Normalize and select top 10
raw_imp[np.isnan(raw_imp)] = 0.0
total = raw_imp.sum() if raw_imp.sum() > 0 else 1.0
imp_pct = 100.0 * (raw_imp / total)
imp_df = pd.DataFrame({'feature': features, 'importance': imp_pct})
imp_df = imp_df.sort_values('importance', ascending=False).head(10)
imp_df = imp_df[::-1]  # reverse for horizontal bar chart

# Draw a publication-ready horizontal bar chart for top features
# Choose figure size suitable for one-column IEEE layout (wider for clarity)
n_bars = len(imp_df)
fig_h = max(3.6, 0.35 * n_bars + 0.6)
fig, ax = plt.subplots(figsize=(5.5, fig_h), dpi=300)

# Deep-blue scientific palette (gradient across bars for subtle emphasis)
import matplotlib as mpl
colors = mpl.cm.Blues(np.linspace(0.45, 0.85, n_bars))

# Horizontal bars with thin black borders for print clarity
bar_containers = ax.barh(
    y=imp_df["feature"],
    width=imp_df["importance"],
    color=colors,
    edgecolor="black",
    linewidth=0.5,
    height=0.65,
)

# X-axis grid only (subtle light-gray lines)
ax.xaxis.grid(True, color="#e8e8e8", linewidth=0.6)
ax.yaxis.grid(False)

# X-axis limits tight to the data for compact layout
max_imp = float(imp_df["importance"].max())
ax.set_xlim(0, max_imp * 1.06)

# Labels, title and typography
ax.set_xlabel("Relative Importance (%)")
ax.set_title("Relative Feature Importance of Key Predictors", fontweight="bold", fontsize=10)

# Add percentage labels at the end of each bar
for i, (feat, val) in enumerate(zip(imp_df["feature"], imp_df["importance"])):
    ax.text(
        val + max_imp * 0.012,
        i,
        f"{val:.1f}%",
        va="center",
        ha="left",
        fontsize=8,
        family=plt.rcParams.get("font.family"),
    )

# Improve spacing and reduce empty horizontal whitespace
ax.tick_params(axis="y", which="major", pad=6)
ax.margins(y=0.03)
fig.subplots_adjust(left=0.32, right=0.98, top=0.92, bottom=0.12)

# Tight layout and save at high DPI for PDF embedding
fig.tight_layout()
save_pub_figure(fig, "feature_importance_best")
plt.close(fig)

# 3) SHAP summary plot (full dataset) using best model
print("Computing SHAP values (this may take a moment)...")
explainer = shap.TreeExplainer(best_model)
sample_n = min(5000, len(X))
sample_idx = np.random.RandomState(42).choice(len(X), size=sample_n, replace=False)
X_sample = X.iloc[sample_idx]
X_sample_scaled = best_model_scaler.transform(X_sample)
shap_vals = explainer.shap_values(X_sample_scaled)

# Create SHAP summary (beeswarm)
plt.figure(figsize=(7.2, 5.4), dpi=300)
shap.summary_plot(shap_vals, X_sample, show=False, max_display=12)
plt.title("SHAP Summary Plot for Best Performing Model", fontweight="bold")
plt.tight_layout()
plt.savefig(OUT_DIR / "shap_summary_best.png", dpi=600, bbox_inches="tight")
plt.close()

# 4) Correlation heatmap for top features
# Remove constant features and redundant temporal encodings
redundant = set(["month", "month_sin", "month_cos", "doy_sin", "doy_cos"])
valid_cols = [c for c in X.columns if X[c].std() > 1e-8 and c not in redundant]

# Use top 12 features by importance (from imp_df)
top_feats = [f for f in imp_df['feature'] if f in valid_cols][:15]
if len(top_feats) < 5:
    top_feats = valid_cols[:12]

# Compute correlation and cluster features for a structured layout
corr = X[top_feats].corr(method="pearson")
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
# distance for clustering: use 1 - absolute correlation to group strongly associated features
dist = 1 - np.abs(corr.fillna(0.0).values)
# Condense square distance matrix for linkage
try:
    dist_condensed = squareform(dist)
    link = linkage(dist_condensed, method='average')
except Exception:
    # fallback to linkage directly if condensation fails
    link = linkage(dist, method='average')
order = leaves_list(link)
ordered_feats = [corr.columns[i] for i in order]
corr_ord = corr.reindex(index=ordered_feats, columns=ordered_feats)

# Plot full symmetric matrix without masking to emphasize structure
fig, ax = plt.subplots(figsize=(6.8, 6.8), dpi=300)
vmax = 1.0
vmin = -1.0
sns.heatmap(
    corr_ord,
    cmap='RdBu_r',
    center=0,
    vmin=vmin,
    vmax=vmax,
    square=True,
    annot=True,
    fmt='.2f',
    annot_kws={"fontsize": 6, "weight": "normal"},
    cbar_kws={"shrink": 0.7, "label": "Pearson r"},
    linewidths=0.3,
    ax=ax,
)
# Improve label readability
ax.set_xticklabels([s.replace('_', ' ') for s in ordered_feats], rotation=45, ha='right')
ax.set_yticklabels([s.replace('_', ' ') for s in ordered_feats], rotation=0)
ax.tick_params(axis='both', which='major', labelsize=8)
# Title intentionally omitted for compact paper layout; caption should describe the figure.
plt.tight_layout()
save_pub_figure(fig, "correlation_heatmap")
plt.close()

# 5) Spatial PM2.5 prediction map (paper-friendly replacement for AQI ranking)
spatial_file = ML_DIR / "spatial_map.geojson"
if spatial_file.exists():
    spatial_obj = json.loads(spatial_file.read_text(encoding="utf-8"))
    spatial_features = spatial_obj.get("features", [])
    longitudes = []
    latitudes = []
    pm25_vals = []
    for feature in spatial_features:
        geometry = feature.get("geometry", {})
        properties = feature.get("properties", {})
        coordinates = geometry.get("coordinates", [])
        if len(coordinates) != 2:
            continue
        lon, lat = coordinates
        pm25_value = properties.get("pm25")
        if pm25_value is None:
            continue
        longitudes.append(float(lon))
        latitudes.append(float(lat))
        pm25_vals.append(float(pm25_value))

    if pm25_vals:
        # Interpolate scattered grid to a smooth raster for publication-grade map
        import numpy as _np
        from scipy.interpolate import griddata
        from scipy.ndimage import gaussian_filter
        from scipy.spatial import ConvexHull

        pts = _np.column_stack((longitudes, latitudes))
        vals = _np.array(pm25_vals)

        # Define regular grid
        nlon = 300
        nlat = 300
        lon_min, lon_max = min(longitudes), max(longitudes)
        lat_min, lat_max = min(latitudes), max(latitudes)
        grid_lon = _np.linspace(lon_min, lon_max, nlon)
        grid_lat = _np.linspace(lat_min, lat_max, nlat)
        grid_x, grid_y = _np.meshgrid(grid_lon, grid_lat)

        # Interpolate (use linear then smooth)
        try:
            grid_z = griddata(pts, vals, (grid_x, grid_y), method='linear')
        except Exception:
            grid_z = griddata(pts, vals, (grid_x, grid_y), method='nearest')

        # Fill small NaN gaps with nearest
        nan_mask = _np.isnan(grid_z)
        if nan_mask.any():
            grid_z[nan_mask] = griddata(pts, vals, (grid_x[nan_mask], grid_y[nan_mask]), method='nearest')

        # Smooth for publication aesthetics (preserve large-scale gradients)
        grid_z_smooth = gaussian_filter(grid_z, sigma=1.2)

        fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=300)

        # Plot raster as contourf
        cmap = plt.get_cmap('inferno')
        levels = _np.linspace(_np.nanmin(grid_z_smooth), _np.nanmax(grid_z_smooth), 200)
        cf = ax.contourf(grid_lon, grid_lat, grid_z_smooth, levels=levels, cmap=cmap, extend='both')

        # Add contour lines for key thresholds and label them
        contour_levels = _np.quantile(grid_z_smooth[~_np.isnan(grid_z_smooth)], [0.75, 0.85, 0.93])
        cs = ax.contour(grid_lon, grid_lat, grid_z_smooth, levels=contour_levels, colors='black', linewidths=0.6)
        ax.clabel(cs, fmt='%1.0f', fontsize=7)

        # Use country boundary GeoJSON if available to mask outside-India areas
        country_geo = None
        country_path_candidates = [
            BASE / 'public' / 'vaayu_ml' / 'india-countries-110m.json',
            BASE / 'vaayu_ml' / 'india-countries-110m.json'
        ]
        for p in country_path_candidates:
            if p.exists():
                try:
                    country_geo = json.loads(p.read_text(encoding='utf-8'))
                    break
                except Exception:
                    country_geo = None

        india_poly = None
        if country_geo is not None and SHAPELY_AVAILABLE:
            # Combine multi-feature into single polygon/multipolygon
            try:
                features_list = country_geo.get('features', [])
                polys = [shape(f['geometry']) for f in features_list]
                # take the largest polygon (India outline)
                polys_sorted = sorted(polys, key=lambda g: g.area, reverse=True)
                india_poly = polys_sorted[0]
            except Exception:
                india_poly = None
        elif country_geo is not None and not SHAPELY_AVAILABLE:
            india_poly = None

        # Use RBF interpolation for smooth, kriging-like appearance
        try:
            rbf = Rbf(pts[:,0], pts[:,1], vals, function='linear', smooth=1.0)
            grid_z_rbf = rbf(grid_x, grid_y)
        except Exception:
            # fallback to the previous grid_z_smooth
            grid_z_rbf = grid_z_smooth

        # Mask points outside India polygon (if available). If shapely is not available,
        # fallback to convex hull of station locations to avoid plotting outside area.
        mask = None
        if india_poly is not None and SHAPELY_AVAILABLE:
            flat_points = _np.column_stack((grid_x.ravel(), grid_y.ravel()))
            mask_flat = _np.array([india_poly.contains(Point(xy)) for xy in flat_points])
            mask = mask_flat.reshape(grid_x.shape)
            grid_z_rbf[~mask] = _np.nan
        else:
            # fallback: convex hull of station pts
            try:
                hull = ConvexHull(pts)
                hull_pts = pts[hull.vertices]
                from matplotlib.path import Path as MplPath
                hull_path = MplPath(hull_pts)
                flat_points = _np.column_stack((grid_x.ravel(), grid_y.ravel()))
                mask_flat = hull_path.contains_points(flat_points)
                mask = mask_flat.reshape(grid_x.shape)
                grid_z_rbf[~mask] = _np.nan
            except Exception:
                pass

        # Avoid dark halos: use smooth shading and contour levels
        fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=300)
        cmap = plt.get_cmap('inferno')
        nlevels = 200
        vmin = _np.nanmin(grid_z_rbf)
        vmax = _np.nanmax(grid_z_rbf)
        levels = _np.linspace(vmin, vmax, nlevels)
        cf = ax.contourf(grid_lon, grid_lat, grid_z_rbf, levels=levels, cmap=cmap, extend='both', antialiased=True)

        # Smooth contour lines (select readable breaks)
        contour_levels = _np.linspace(vmin, vmax, 8)
        cs = ax.contour(grid_lon, grid_lat, grid_z_rbf, levels=contour_levels, colors='black', linewidths=0.6, alpha=0.8)
        ax.clabel(cs, fmt='%1.0f', fontsize=8)

        # Overlay country boundary
        if india_poly is not None:
            try:
                xbd, ybd = india_poly.exterior.xy
                ax.plot(xbd, ybd, color='#222222', linewidth=0.8)
            except Exception:
                pass

        # Overlay monitoring station locations (small black dots)
        if 'lat' in df.columns and 'lon' in df.columns:
            stations = df.dropna(subset=['lat','lon'])[['lon','lat']].drop_duplicates()
            ax.scatter(stations['lon'], stations['lat'], s=8, c='k', marker='.', alpha=0.7)

        # Mask coat: set map extent to India bounding box
        if india_poly is not None:
            minx, miny, maxx, maxy = india_poly.bounds
            ax.set_xlim(minx, maxx)
            ax.set_ylim(miny, maxy)
        else:
            ax.set_xlim(lon_min, lon_max)
            ax.set_ylim(lat_min, lat_max)

        # Colorbar and labels
        cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Predicted PM2.5 (µg/m³)')

        # Cartographic polish
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title('Spatial Distribution of Predicted PM2.5 Across India', fontweight='bold')

        # Improve ticks and gridlines
        xticks = _np.linspace(ax.get_xlim()[0], ax.get_xlim()[1], 6)
        yticks = _np.linspace(ax.get_ylim()[0], ax.get_ylim()[1], 6)
        ax.set_xticks(xticks)
        ax.set_yticks(yticks)
        ax.tick_params(labelsize=8)
        ax.grid(True, linestyle='--', color='#e9e9e9', linewidth=0.5)

        fig.tight_layout()
        save_pub_figure(fig, 'spatial_prediction_map')
        plt.close(fig)

# 6) Residual analysis (best model on test set)
best_pred = results["XGBoost (Advanced)"]["pred"] if "XGBoost (Advanced)" in results else results[best_model_name]['pred']
residuals = y_test - best_pred
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300)
ax1.hist(residuals, bins=30, color="#4c78a8", edgecolor="black", linewidth=0.4, alpha=0.85)
ax1.axvline(np.mean(residuals), color="#d62728", linestyle="--", lw=1.4, label="Mean residual")
ax1.axvline(0, color="black", lw=1.0, label="Zero")
ax1.set_xlabel("Residual (Actual - Predicted) (μg/m³)")
ax1.set_ylabel("Frequency")
ax1.set_title("Residual Distribution")
ax1.legend()

ax2.scatter(best_pred, residuals, alpha=0.45, s=8, color="#59a14f", edgecolors="none")
ax2.axhline(0, color="black", lw=1.0)
ax2.axhline(np.mean(residuals), color="#d62728", linestyle="--", lw=1.2, label="Mean residual")
ax2.set_xlabel("Predicted PM2.5 (μg/m³)")
ax2.set_ylabel("Residual (μg/m³)")
ax2.set_title("Residuals vs Predicted")
ax2.grid(True, alpha=0.3)
ax2.legend()
plt.tight_layout()
save_pub_figure(fig, "residual_analysis")
plt.close()

# 7) Time-series plot (full dataset predictions vs actual)
# Attempt to use a date column if present
date_col = None
for c in ["date_dt", "date", "timestamp"]:
    if c in df.columns:
        date_col = c
        break

if date_col is not None:
    times = pd.to_datetime(df[date_col])
else:
    times = pd.RangeIndex(start=0, stop=len(df))

# Predictions using best model on full dataset
full_pred = inverse_target(best_model.predict(best_model_scaler.transform(X)))

order = np.argsort(times)
sorted_times = np.array(times)[order]
sorted_actual = y.values[order]
sorted_pred = full_pred[order]

fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)
max_points = 2500
stride = max(1, len(sorted_actual) // max_points)
plot_times = sorted_times[::stride]
plot_actual = sorted_actual[::stride]
plot_pred = sorted_pred[::stride]

ax.plot(plot_times, plot_actual, linestyle="-", label="Actual PM2.5", color="#1f77b4", alpha=0.25, linewidth=0.8)
ax.plot(plot_times, plot_pred, linestyle="-", label="Predicted PM2.5", color="#ff7f0e", alpha=0.25, linewidth=0.8)
# Smooth trends
if len(sorted_actual) >= 11:
    wl = 11 if len(sorted_actual) >= 11 else (len(sorted_actual)//2*2+1)
    try:
        trend_act = savgol_filter(sorted_actual, wl, 3)
        trend_pred = savgol_filter(sorted_pred, wl, 3)
        ax.plot(sorted_times, trend_act, color="#003f5c", lw=2.0, alpha=0.95, label="Actual Trend")
        ax.plot(sorted_times, trend_pred, color="#bc5090", lw=2.0, alpha=0.95, label="Predicted Trend")
    except Exception:
        pass

ax.set_xlabel("Date")
ax.set_ylabel("PM2.5 (μg/m³)")
ax.set_title("Temporal Behavior: Actual vs Predicted PM2.5", fontweight="bold")
ax.legend()
plt.tight_layout()
save_pub_figure(fig, "timeseries_pm25")
plt.close()

# 8) Scatter plot for best model (detailed single-panel version)
best_pred_full = results["XGBoost (Advanced)"]["pred"] if "XGBoost (Advanced)" in results else results[best_model_name]["pred"]
best_r2_full = results["XGBoost (Advanced)"]["r2"] if "XGBoost (Advanced)" in results else results[best_model_name]["r2"]
best_rmse_full = results["XGBoost (Advanced)"]["rmse"] if "XGBoost (Advanced)" in results else results[best_model_name]["rmse"]
best_mae_full = results["XGBoost (Advanced)"]["mae"] if "XGBoost (Advanced)" in results else results[best_model_name]["mae"]

fig, ax = plt.subplots(figsize=(6.0, 5.2), dpi=300)

# Scatter plot with moderate transparency
ax.scatter(y_test, best_pred_full, s=25, alpha=0.35, color="#1f77b4", edgecolors='none')

# Ideal fit diagonal (dashed black)
ax.plot([lo, hi], [lo, hi], linestyle='--', color='black', linewidth=1.0, label='Perfect prediction')

# Regression fit line
try:
    m, b = np.polyfit(y_test, best_pred_full, 1)
    ax.plot([lo, hi], [m * lo + b, m * hi + b], color='#d62728', linewidth=1.2, alpha=0.85, label='Model fit')
except Exception:
    pass

# Annotations
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_aspect('equal', adjustable='box')
ax.set_xlabel('Observed PM$_{2.5}$ (μg/m$^3$)', fontsize=10)
ax.set_ylabel('Predicted PM$_{2.5}$ (μg/m$^3$)', fontsize=10)
ax.set_title('Predicted versus Observed PM$_{2.5}$ for Optimized XGBoost\n(spatial-tuned on held-out test set)', 
             fontsize=10, fontweight='bold')

# Metrics box
metrics_str = f'$R^2$ = {best_r2_full:.3f}\nRMSE = {best_rmse_full:.2f} μg/m$^3$\nMAE = {best_mae_full:.2f} μg/m$^3$'
ax.text(0.03, 0.97, metrics_str, transform=ax.transAxes, va='top', ha='left', fontsize=9,
        bbox=dict(facecolor='white', alpha=0.8, edgecolor='#666666', pad=6, linewidth=0.8))

# Legend and grid
ax.legend(loc='lower right', frameon=True, fontsize=9)
ax.grid(True, linestyle='--', color='#e9e9e9', linewidth=0.6)
fig.tight_layout()
save_pub_figure(fig, "fig_scatter")
plt.close()

# 9) System architecture diagram (strict layered IEEE layout)
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Ellipse

fig, ax = plt.subplots(figsize=(10.6, 5.6), dpi=300)
ax.set_xlim(0, 14.2)
ax.set_ylim(0, 11)
ax.axis('off')

def draw_box(ax, x, y, w, h, label, color, edge_color='#555555', lw=1.0, fs=8.5, weight='normal'):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle='round,pad=0.08,rounding_size=0.08',
        facecolor=color,
        edgecolor=edge_color,
        linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(x, y, label, ha='center', va='center', fontsize=fs, family='serif', weight=weight, wrap=True)

def draw_arrow(ax, x1, y1, x2, y2, color='#444444', lw=1.1):
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle='-|>',
        mutation_scale=12,
        linewidth=lw,
        color=color,
        connectionstyle='angle3,angleA=90,angleB=0',
    )
    ax.add_patch(arrow)

def draw_row_label(text, y):
    ax.text(6.0, y, text, ha='center', va='bottom', fontsize=8.8, color='#666666', family='serif',
            fontvariant='small-caps', weight='bold')
    ax.hlines(y - 0.12, 0.6, 13.8, colors='#d0d0d0', linewidth=0.6)

def draw_cylinder(ax, x, y, w, h, label, color='#E9E9E9', edge_color='#666666'):
    body = Rectangle((x - w / 2, y - h / 2), w, h, facecolor=color, edgecolor=edge_color, linewidth=1.0)
    top = Ellipse((x, y + h / 2), w, 0.35, facecolor=color, edgecolor=edge_color, linewidth=1.0)
    bottom = Ellipse((x, y - h / 2), w, 0.35, facecolor=color, edgecolor=edge_color, linewidth=1.0)
    ax.add_patch(body)
    ax.add_patch(top)
    ax.add_patch(bottom)
    ax.text(x, y + 0.3, label, ha='center', va='center', fontsize=8.2, family='serif', weight='bold')
    ax.text(x, y - 0.15, 'scaler.pkl\nmodel_best_advanced.pkl\nmetrics.json\nSHAP outputs',
            ha='center', va='center', fontsize=7.2, family='serif')

# Row labels
draw_row_label('DATA SOURCES', 9.7)
draw_row_label('PREPROCESSING', 7.7)
draw_row_label('VALIDATION & TRAINING', 5.7)
draw_row_label('MODEL ENSEMBLE', 3.7)
draw_row_label('OUTPUTS', 1.7)

# Row coordinates and sizes
xs = [1.6, 4.6, 7.6, 10.6]
w = 2.0
h = 0.92

# Color palette
data_c = '#DCEAF4'
proc_c = '#E8E1F0'
valid_c = '#F2ECE6'
model_c = '#DCE9E5'
best_c = '#FDECEC'
out_c = '#E3F0E2'

# Layer 1: Data sources
row1 = [
    ('Ground-Station\nCSV', data_c),
    ('Meteorological\nVariables', data_c),
    ('Spatial / Temporal\nContext', data_c),
    ('Auxiliary\nMetadata', data_c),
]
for x, (label, color) in zip(xs, row1):
    draw_box(ax, x, 9.0, w, h, label, color)

# Layer 2: Preprocessing
row2 = [
    ('Cleaning &\nDeduplication', proc_c),
    ('Feature\nEngineering', proc_c),
    ('Imputation &\nScaling', proc_c),
    ('Train/Label\nAlignment', proc_c),
]
for x, (label, color) in zip(xs, row2):
    draw_box(ax, x, 7.0, w, h, label, color)

# Layer 3: Validation & training
row3 = [
    ('Temporal Holdout\n(80/20)', valid_c),
    ('Spatial GroupKFold\nValidation', valid_c),
    ('Hyperparameter\nTuning', valid_c),
    ('Baseline\nEvaluation', valid_c),
]
for x, (label, color) in zip(xs, row3):
    draw_box(ax, x, 5.0, w, h, label, color)

# Artifact store (side cylinder)
draw_cylinder(ax, 13.15, 5.0, 1.0, 2.9, 'Artifacts Store', color='#EFEFEF')

# Layer 4: Model ensemble
row4 = [
    ('XGBoost', model_c),
    ('Random Forest', model_c),
    ('LightGBM', model_c),
    ('Optimized XGBoost\nBest Performing Model\nR² = 0.583\nRMSE = 15.88', best_c),
]
for idx, (x, (label, color)) in enumerate(zip(xs, row4)):
    if idx == 3:
        draw_box(ax, x, 3.0, w, h, label, color, edge_color='#8B1E1E', lw=1.5, fs=7.8, weight='bold')
        badge = Ellipse((x + 0.78, 3.36), 0.16, 0.16, facecolor='#8B1E1E', edgecolor='none')
        ax.add_patch(badge)
    else:
        draw_box(ax, x, 3.0, w, h, label, color)

# Layer 5: Outputs
row5 = [
    ('Prediction\nAPI', out_c),
    ('Spatial PM2.5\nMaps', out_c),
    ('SHAP\nExplainability', out_c),
    ('Publication\nFigures', out_c),
]
for x, (label, color) in zip(xs, row5):
    draw_box(ax, x, 1.0, w, h, label, color)

# Orthogonal vertical arrows between layers (centered and symmetric)
for x in xs:
    draw_arrow(ax, x, 8.55, x, 7.45)
    draw_arrow(ax, x, 6.55, x, 5.45)
    draw_arrow(ax, x, 4.55, x, 3.45)
    draw_arrow(ax, x, 2.55, x, 1.45)

# Artifact store routing from training and best model
draw_arrow(ax, 11.6, 5.0, 12.65, 5.0)
draw_arrow(ax, 11.6, 3.0, 12.65, 4.4)

# Compact title and caption-style footer
ax.text(7.0, 10.45, 'VAAYU System Architecture', fontsize=18, weight='bold', ha='center', family='serif')
fig.text(0.5, 0.02, 'End-to-end pipeline: data ingestion, preprocessing, spatial validation, model selection, and paper-ready outputs.',
         ha='center', va='center', fontsize=9, family='serif', style='italic', color='#555555')

fig.tight_layout(rect=[0.01, 0.05, 0.99, 0.96])
save_pub_figure(fig, "fig_architecture")
plt.close()

print("All figures saved to:", OUT_DIR)
print("Best model:", best_model_name)

if advanced_metrics:
    print("Advanced validation summary loaded from advanced_model_metrics.json")

# Print summary metrics
for name, r in results.items():
    print(f"{name}: R2={r['r2']:.3f}, RMSE={r['rmse']:.2f}, MAE={r['mae']:.2f}")
