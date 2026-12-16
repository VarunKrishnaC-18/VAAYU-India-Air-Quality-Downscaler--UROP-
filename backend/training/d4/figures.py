"""
VAAYU D4 — Figure Generation
==============================
All figures saved to vaayu_ml/d4/figures/
Uses new D4 predictions only — no legacy figures imported.
"""
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

log = logging.getLogger(__name__)

_STYLE = {
    "figure.facecolor": "#0f1117",
    "axes.facecolor":   "#1a1d27",
    "axes.edgecolor":   "#3a3d4a",
    "axes.labelcolor":  "#e0e0e0",
    "xtick.color":      "#a0a0a0",
    "ytick.color":      "#a0a0a0",
    "text.color":       "#e0e0e0",
    "grid.color":       "#2a2d3a",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "DejaVu Sans",
}

_COLORS = ["#4fc3f7", "#81c784", "#ffb74d"]  # blue, green, amber


def _apply_style():
    plt.rcParams.update(_STYLE)


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info("Saved figure: %s", path)


def plot_model_comparison(cv_results: dict, test_results: dict, out_dir: Path):
    """Bar chart comparing Spatial CV and Temporal Test R² for 3 models."""
    _apply_style()
    names  = list(cv_results.keys())
    cv_r2  = [cv_results[n]["mean_r2"] for n in names]
    cv_err = [cv_results[n]["std_r2"]  for n in names]
    te_r2  = [test_results[n]["r2"]    for n in names]

    x = np.arange(len(names))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor(_STYLE["figure.facecolor"])

    # R² comparison
    ax = axes[0]
    ax.set_facecolor(_STYLE["axes.facecolor"])
    bars1 = ax.bar(x - w/2, cv_r2,  w, yerr=cv_err, capsize=4,
                   color=_COLORS[0], alpha=0.85, label="Spatial CV R²")
    bars2 = ax.bar(x + w/2, te_r2,  w,
                   color=_COLORS[1], alpha=0.85, label="Temporal Test R²")
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("R²"); ax.set_title("Model Comparison — R²")
    ax.legend(framealpha=0.3); ax.grid(axis="y")
    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    # RMSE comparison
    cv_rmse = [cv_results[n]["mean_rmse"] for n in names]
    te_rmse = [test_results[n]["rmse"]    for n in names]
    ax2 = axes[1]
    ax2.set_facecolor(_STYLE["axes.facecolor"])
    bars3 = ax2.bar(x - w/2, cv_rmse, w, color=_COLORS[0], alpha=0.85, label="Spatial CV RMSE")
    bars4 = ax2.bar(x + w/2, te_rmse, w, color=_COLORS[2], alpha=0.85, label="Temporal Test RMSE")
    ax2.set_xticks(x); ax2.set_xticklabels(names)
    ax2.set_ylabel("RMSE (µg/m³)"); ax2.set_title("Model Comparison — RMSE")
    ax2.legend(framealpha=0.3); ax2.grid(axis="y")

    fig.suptitle("VAAYU D4 — Model Comparison (D3 CPCB+Meteorology Dataset)", fontsize=13)
    _save(fig, out_dir / "model_comparison.png")


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray,
                             model_name: str, r2: float, out_dir: Path):
    _apply_style()
    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor(_STYLE["figure.facecolor"])
    ax.set_facecolor(_STYLE["axes.facecolor"])

    ax.scatter(y_true, y_pred, alpha=0.07, s=4, color=_COLORS[0])
    mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], "r--", lw=1.5, label="Perfect fit")
    ax.set_xlabel("Actual PM₂.₅ (µg/m³)"); ax.set_ylabel("Predicted PM₂.₅ (µg/m³)")
    ax.set_title(f"{model_name} — Actual vs Predicted (2024 Test)  R²={r2:.4f}")
    ax.legend(framealpha=0.3); ax.grid(True)
    _save(fig, out_dir / f"actual_vs_predicted_{model_name.lower()}.png")


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray,
                   model_name: str, out_dir: Path):
    _apply_style()
    resid = y_pred - y_true
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.patch.set_facecolor(_STYLE["figure.facecolor"])
    for ax in axes.flat:
        ax.set_facecolor(_STYLE["axes.facecolor"])

    # Residual vs predicted
    axes[0, 0].scatter(y_pred, resid, alpha=0.06, s=3, color=_COLORS[1])
    axes[0, 0].axhline(0, color="r", lw=1.5)
    axes[0, 0].set_xlabel("Predicted PM₂.₅ (µg/m³)")
    axes[0, 0].set_ylabel("Residual (pred − actual)")
    axes[0, 0].set_title("Residual vs Predicted")
    axes[0, 0].grid(True)

    # Residual distribution
    axes[0, 1].hist(resid, bins=60, color=_COLORS[0], alpha=0.8, edgecolor="none")
    axes[0, 1].axvline(0, color="r", lw=1.5)
    axes[0, 1].set_xlabel("Residual (µg/m³)")
    axes[0, 1].set_ylabel("Count")
    axes[0, 1].set_title(f"Residual Distribution  mean={resid.mean():.2f} σ={resid.std():.2f}")
    axes[0, 1].grid(axis="y")

    # Residual vs actual (detect underprediction at high PM2.5)
    axes[1, 0].scatter(y_true, resid, alpha=0.06, s=3, color=_COLORS[2])
    axes[1, 0].axhline(0, color="r", lw=1.5)
    axes[1, 0].set_xlabel("Actual PM₂.₅ (µg/m³)")
    axes[1, 0].set_ylabel("Residual (pred − actual)")
    axes[1, 0].set_title("Residual vs Actual (high-PM underprediction)")
    axes[1, 0].grid(True)

    # QQ-like: abs residual vs actual PM2.5
    axes[1, 1].scatter(y_true, np.abs(resid), alpha=0.05, s=3, color=_COLORS[1])
    axes[1, 1].set_xlabel("Actual PM₂.₅ (µg/m³)")
    axes[1, 1].set_ylabel("|Residual| (µg/m³)")
    axes[1, 1].set_title("|Residual| vs Actual")
    axes[1, 1].grid(True)

    fig.suptitle(f"VAAYU D4 — {model_name} Residual Analysis (2024 Test)", fontsize=13)
    _save(fig, out_dir / f"residuals_{model_name.lower()}.png")


def plot_city_errors(city_errors: dict, model_name: str, out_dir: Path):
    _apply_style()
    cities = sorted(city_errors.keys())
    r2s   = [city_errors[c]["r2"]   or 0 for c in cities]
    rmses = [city_errors[c]["rmse"] or 0 for c in cities]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.patch.set_facecolor(_STYLE["figure.facecolor"])
    for ax in axes:
        ax.set_facecolor(_STYLE["axes.facecolor"])

    cmap_r2 = plt.cm.RdYlGn
    colors_r2 = [cmap_r2(max(0, min(1, v))) for v in r2s]
    axes[0].barh(cities, r2s, color=colors_r2, alpha=0.85)
    axes[0].set_xlabel("R²"); axes[0].set_title("City R² (2024 Test)")
    axes[0].axvline(0, color="w", lw=0.8); axes[0].grid(axis="x")

    cmap_rmse = plt.cm.YlOrRd
    rmse_norm = [(v / max(rmses)) for v in rmses]
    colors_rmse = [cmap_rmse(v) for v in rmse_norm]
    axes[1].barh(cities, rmses, color=colors_rmse, alpha=0.85)
    axes[1].set_xlabel("RMSE (µg/m³)"); axes[1].set_title("City RMSE (2024 Test)")
    axes[1].grid(axis="x")

    fig.suptitle(f"VAAYU D4 — {model_name} City-wise Errors (2024 Test)", fontsize=13)
    _save(fig, out_dir / f"city_errors_{model_name.lower()}.png")


def plot_seasonal_errors(season_errors: dict, model_name: str, out_dir: Path):
    _apply_style()
    seasons = ["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"]
    r2s   = [season_errors.get(s, {}).get("r2")   or 0 for s in seasons]
    rmses = [season_errors.get(s, {}).get("rmse") or 0 for s in seasons]
    ns    = [season_errors.get(s, {}).get("n")    or 0 for s in seasons]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.patch.set_facecolor(_STYLE["figure.facecolor"])
    for ax in axes:
        ax.set_facecolor(_STYLE["axes.facecolor"])

    axes[0].bar(seasons, r2s, color=_COLORS[0], alpha=0.85)
    axes[0].set_ylabel("R²"); axes[0].set_title("Seasonal R²")
    for i, (v, n) in enumerate(zip(r2s, ns)):
        axes[0].text(i, v + 0.005, f"n={n}", ha="center", fontsize=8)
    axes[0].grid(axis="y")

    axes[1].bar(seasons, rmses, color=_COLORS[2], alpha=0.85)
    axes[1].set_ylabel("RMSE (µg/m³)"); axes[1].set_title("Seasonal RMSE")
    axes[1].grid(axis="y")

    fig.suptitle(f"VAAYU D4 — {model_name} Seasonal Errors (2024 Test)", fontsize=13)
    _save(fig, out_dir / f"seasonal_errors_{model_name.lower()}.png")


def plot_feature_importance(model, model_name: str, feature_names: list, out_dir: Path):
    _apply_style()
    if model_name == "XGBoost":
        import xgboost as xgb
        imp = model.feature_importances_
    elif model_name == "LightGBM":
        imp = model.feature_importances_
    else:
        imp = model.feature_importances_

    sorted_idx = np.argsort(imp)
    names_sorted = [feature_names[i] for i in sorted_idx]
    imp_sorted   = imp[sorted_idx]

    fig, ax = plt.subplots(figsize=(9, 8))
    fig.patch.set_facecolor(_STYLE["figure.facecolor"])
    ax.set_facecolor(_STYLE["axes.facecolor"])

    cmap = plt.cm.viridis
    colors = [cmap(v / imp_sorted.max()) for v in imp_sorted]
    ax.barh(names_sorted, imp_sorted, color=colors, alpha=0.85)
    ax.set_xlabel("Predictive Importance (model-derived)")
    ax.set_title(f"{model_name} — Feature Importance (D4)")
    ax.grid(axis="x")
    fig.tight_layout()
    _save(fig, out_dir / f"feature_importance_{model_name.lower()}.png")
