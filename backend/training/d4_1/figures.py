"""
VAAYU D4.1 — Publication-Grade Scientific Visualizations
=========================================================
Generates all diagnostic and comparative figures for D4.1:
  - experiment_progression.png (D4 vs D4.1-A/B/C/D progression)
  - parity_plot.png (Observed vs Predicted PM2.5 with 1:1 reference line)
  - residual_diagnostics.png (Residual scatter and distribution)
  - city_performance.png (Spatial generalization across canonical cities)
  - seasonal_performance.png (Performance across Indian meteorological seasons)
"""
import logging
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Dark theme palette
_STYLE = {
    "figure.facecolor": "#0f172a",
    "axes.facecolor":   "#1e293b",
    "axes.edgecolor":   "#334155",
    "axes.labelcolor":  "#f8fafc",
    "xtick.color":      "#cbd5e1",
    "ytick.color":      "#cbd5e1",
    "text.color":       "#f8fafc",
    "grid.color":       "#334155",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "sans-serif",
}


def _apply_style():
    plt.rcParams.update(_STYLE)


def plot_experiment_progression(progression_df: pd.DataFrame, out_dir: Path):
    _apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=200)

    x = np.arange(len(progression_df))
    labels = progression_df["experiment"].tolist()
    cv_r2 = progression_df["spatial_cv_r2"].tolist()
    test_r2 = progression_df["test_r2"].tolist()
    cv_rmse = progression_df["spatial_cv_rmse"].tolist()
    test_rmse = progression_df["test_rmse"].tolist()

    w = 0.35
    # R2 plot
    b1 = ax1.bar(x - w / 2, cv_r2, w, label="Spatial CV R² (2023)", color="#38bdf8", alpha=0.9)
    b2 = ax1.bar(x + w / 2, test_r2, w, label="Temporal Test R² (2024)", color="#34d399", alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax1.set_ylabel("R² Score", fontsize=11, fontweight="bold")
    ax1.set_title("Progression of Explanatory Power (R²)", fontsize=12, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", framealpha=0.3)
    ax1.grid(axis="y")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.annotate(f"{h:.3f}", (b.get_x() + b.get_width() / 2, h),
                     ha="center", va="bottom", fontsize=8, color="#f8fafc", xytext=(0, 2),
                     textcoords="offset points")

    # RMSE plot
    b3 = ax2.bar(x - w / 2, cv_rmse, w, label="Spatial CV RMSE", color="#fbbf24", alpha=0.9)
    b4 = ax2.bar(x + w / 2, test_rmse, w, label="Temporal Test RMSE", color="#f87171", alpha=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax2.set_ylabel("RMSE (µg/m³)", fontsize=11, fontweight="bold")
    ax2.set_title("Progression of Error (RMSE)", fontsize=12, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", framealpha=0.3)
    ax2.grid(axis="y")
    for b in list(b3) + list(b4):
        h = b.get_height()
        ax2.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h),
                     ha="center", va="bottom", fontsize=8, color="#f8fafc", xytext=(0, 2),
                     textcoords="offset points")

    plt.tight_layout()
    plt.savefig(out_dir / "experiment_progression.png")
    plt.close()


def plot_parity(y_true: np.ndarray, y_pred: np.ndarray, model_name: str, out_dir: Path):
    _apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 8), dpi=200)

    # Subsample for clear density visualization
    if len(y_true) > 20000:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(y_true), 20000, replace=False)
        yt, yp = y_true[idx], y_pred[idx]
    else:
        yt, yp = y_true, y_pred

    hb = ax.hexbin(yt, yp, gridsize=60, cmap="viridis", mincnt=1, bins="log")
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("Log Count", color="#cbd5e1")
    cb.ax.yaxis.set_tick_params(color="#cbd5e1")

    # 1:1 line
    lim = max(np.percentile(yt, 99.5), np.percentile(yp, 99.5))
    ax.plot([0, lim], [0, lim], "r--", linewidth=1.5, label="1:1 Perfect Prediction")

    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    ax.text(
        0.05, 0.90,
        f"2024 Test Set (N={len(y_true):,})\n"
        f"R² = {r2:.4f}\n"
        f"RMSE = {rmse:.2f} µg/m³\n"
        f"MAE = {mae:.2f} µg/m³",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#1e293b", edgecolor="#475569", alpha=0.9),
    )

    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Observed PM₂.₅ (µg/m³)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Predicted PM₂.₅ (µg/m³)", fontsize=11, fontweight="bold")
    ax.set_title(f"VAAYU D4.1 — 2024 Parity Plot ({model_name})", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower right")
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(out_dir / "parity_plot.png")
    plt.close()


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, model_name: str, out_dir: Path):
    _apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=200)

    resid = y_pred - y_true
    if len(y_true) > 20000:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(y_true), 20000, replace=False)
        yp, res = y_pred[idx], resid[idx]
    else:
        yp, res = y_pred, resid

    # Residual vs predicted
    ax1.scatter(yp, res, alpha=0.15, s=8, color="#38bdf8")
    ax1.axhline(0, color="r", linestyle="--", linewidth=1.2)
    ax1.set_xlabel("Predicted PM₂.₅ (µg/m³)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Residual (Predicted - Observed)", fontsize=11, fontweight="bold")
    ax1.set_title("Residuals vs Predicted Values", fontsize=12, fontweight="bold")
    ax1.grid(True)

    # Histogram of residuals
    ax2.hist(resid, bins=80, range=(-100, 100), color="#34d399", edgecolor="#1e293b", alpha=0.85)
    ax2.axvline(0, color="r", linestyle="--", linewidth=1.2)
    ax2.axvline(np.mean(resid), color="#fbbf24", linestyle=":", linewidth=1.5,
                label=f"Mean Bias = {np.mean(resid):.2f} µg/m³")
    ax2.set_xlabel("Residual (µg/m³)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Frequency", fontsize=11, fontweight="bold")
    ax2.set_title("Residual Distribution (2024 Test)", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper right")
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(out_dir / "residual_diagnostics.png")
    plt.close()


def plot_city_performance(city_errors: Dict[str, dict], out_dir: Path):
    _apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    cities = [c for c, m in city_errors.items() if m["r2"] is not None]
    cities.sort(key=lambda c: city_errors[c]["r2"] if city_errors[c]["r2"] is not None else -999)

    r2s = [city_errors[c]["r2"] for c in cities]
    rmses = [city_errors[c]["rmse"] for c in cities]

    fig, ax = plt.subplots(figsize=(10, 8), dpi=200)
    y_pos = np.arange(len(cities))
    bars = ax.barh(y_pos, r2s, color="#38bdf8", alpha=0.85, height=0.65)
    ax.axvline(0, color="#64748b", linestyle="-", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cities, fontsize=9)
    ax.set_xlabel("Test R² Score", fontsize=11, fontweight="bold")
    ax.set_title("VAAYU D4.1 — Spatial Generalization across Test Cities", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x")

    for i, (b, r, rm) in enumerate(zip(bars, r2s, rmses)):
        x_pos = max(r, 0) + 0.01 if r >= 0 else r - 0.01
        ha = "left" if r >= 0 else "right"
        ax.text(x_pos, b.get_y() + b.get_height() / 2, f"{r:.2f} (RMSE {rm:.1f})",
                va="center", ha=ha, fontsize=7.5, color="#cbd5e1")

    plt.tight_layout()
    plt.savefig(out_dir / "city_performance.png")
    plt.close()


def plot_seasonal_performance(season_errors: Dict[str, dict], out_dir: Path):
    _apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    seasons = [s for s in ["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"] if s in season_errors]
    r2s = [season_errors[s]["r2"] for s in seasons]
    rmses = [season_errors[s]["rmse"] for s in seasons]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=200)
    x = np.arange(len(seasons))

    ax1.bar(x, r2s, color="#38bdf8", alpha=0.85, width=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(seasons, fontsize=10)
    ax1.set_ylabel("Test R²", fontsize=11, fontweight="bold")
    ax1.set_title("Seasonal R² (2024 Test)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y")
    for i, v in enumerate(r2s):
        ax1.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color="#f8fafc")

    ax2.bar(x, rmses, color="#f87171", alpha=0.85, width=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(seasons, fontsize=10)
    ax2.set_ylabel("RMSE (µg/m³)", fontsize=11, fontweight="bold")
    ax2.set_title("Seasonal RMSE (2024 Test)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y")
    for i, v in enumerate(rmses):
        ax2.text(i, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color="#f8fafc")

    plt.tight_layout()
    plt.savefig(out_dir / "seasonal_performance.png")
    plt.close()
