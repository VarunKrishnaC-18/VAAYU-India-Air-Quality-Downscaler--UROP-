"""
VAAYU D5 — Scientific Figures & Publication-Quality Visualizations
=================================================================
Generates all 7 scientifically defensible figures for the research paper
and patent application using frozen D4.2 model outputs only.
Zero synthetic data. Accurate support/extrapolation labeling everywhere.
"""
import json
import logging
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import matplotlib.cm as cm
import numpy as np
import pandas as pd
from scipy import stats

from backend.training.d5.config import (
    CANONICAL_CITIES, D5_CITY_PRED, D5_FIGURES, D5_PAPER_FIGURES, D5_SPATIAL
)

log = logging.getLogger("d5.visualize")

# Scientific styling constants
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

WHO_PM25_AQG = 5.0
INDIA_NAAQS_24H = 60.0  # India annual mean PM2.5 standard
AQI_BINS = [0, 30, 60, 90, 120, 250, 500]
AQI_LABELS = ["Good\n(<30)", "Moderate\n(30–60)", "Poor\n(60–90)",
               "Unhealthy\n(90–120)", "Severe\n(120–250)", "Hazardous\n(>250)"]
AQI_COLORS = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c", "#9b59b6", "#7f8c8d"]


def _pm25_color(val: float) -> str:
    for i, limit in enumerate(AQI_BINS[1:]):
        if val < limit:
            return AQI_COLORS[i]
    return AQI_COLORS[-1]


def fig1_spatial_pm25_map():
    """
    Figure 1: Synoptic spatial PM2.5 prediction map across India.
    """
    df = pd.read_csv(D5_SPATIAL / "pm25_spatial_predictions.csv")
    cities_pred = pd.read_csv(D5_CITY_PRED / "city_predictions.csv")

    fig, ax = plt.subplots(1, 1, figsize=(10, 12))
    ax.set_facecolor("#ecf0f1")

    # Plot support classification background
    df_supported = df[df["support_flag"] == "SUPPORTED"]
    df_caution = df[df["support_flag"] == "CAUTION"]
    df_extrap = df[df["support_flag"] == "EXTRAPOLATION"]

    def scatter_by_aqi(data, zorder=3, alpha=0.85, size=80):
        for _, row in data.iterrows():
            c = _pm25_color(row["predicted_pm25"])
            ax.scatter(row["longitude"], row["latitude"], c=c, s=size, zorder=zorder, alpha=alpha, linewidths=0)

    scatter_by_aqi(df_supported, zorder=3, alpha=0.85, size=65)
    scatter_by_aqi(df_caution, zorder=2, alpha=0.60, size=55)
    scatter_by_aqi(df_extrap, zorder=1, alpha=0.35, size=45)

    # Plot city monitoring points with predicted values
    for _, city_row in cities_pred.iterrows():
        c = _pm25_color(city_row["predicted_pm25"])
        ax.scatter(city_row["longitude"], city_row["latitude"],
                   c=c, s=140, edgecolors="black", linewidths=1.4,
                   zorder=5, marker="D")
        ax.annotate(
            city_row["canonical_city"].replace("Thiruvananthapuram", "TVM"),
            (city_row["longitude"], city_row["latitude"]),
            xytext=(4, 4), textcoords="offset points",
            fontsize=7.5, fontweight="bold", color="#2c3e50",
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
        )

    # Legend — AQI categories
    legend_handles = [
        Patch(color=AQI_COLORS[i], label=f"PM₂.₅ {AQI_LABELS[i]}")
        for i in range(len(AQI_COLORS))
    ]
    legend_handles += [
        Line2D([0], [0], marker="D", color="w", markerfacecolor="gray",
               markeredgecolor="black", markersize=8, label="CPCB City Station"),
        Patch(color="gray", alpha=0.35, label="EXTRAPOLATION Zone"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", fontsize=8.5,
              framealpha=0.9, edgecolor="#bdc3c7", ncol=2)

    ax.set_xlim(67.5, 97.5)
    ax.set_ylim(7.0, 37.0)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(
        "VAAYU D5: Frozen D4.2 LightGBM PM₂.₅ Spatial Prediction\n"
        "India — Synoptic: 2024-11-15 06:30 UTC (12:00 IST)",
        fontsize=12, pad=12
    )
    ax.grid(True, linestyle=":", alpha=0.5, linewidth=0.6)
    ax.text(0.99, 0.01,
            "Meteorology: ECMWF ERA5 (0.25° native)\n"
            "Model: D4.2 LightGBM (162 estimators) — NO RETRAINING",
            transform=ax.transAxes, fontsize=7, ha="right",
            va="bottom", color="#7f8c8d", style="italic")

    for suffix, folder in [("fig1_spatial_map.png", D5_FIGURES), ("Figure_1_PM25_Spatial_Map.png", D5_PAPER_FIGURES)]:
        fig.savefig(folder / suffix)
    plt.close(fig)
    log.info("Figure 1 saved.")


def fig2_observed_vs_predicted_scatter():
    """
    Figure 2: Observed vs Predicted PM2.5 scatter plot for 2024 test period.
    """
    df = pd.read_csv(D5_CITY_PRED / "observed_vs_predicted_city.csv")

    fig, ax = plt.subplots(figsize=(7, 6))

    colors = plt.cm.tab20(np.linspace(0, 1, len(df)))
    for i, (_, row) in enumerate(df.iterrows()):
        ax.scatter(row["observed_mean"], row["predicted_mean"],
                   color=colors[i], s=90, zorder=3, label=row["city"])

    all_obs = df["observed_mean"].values
    all_pred = df["predicted_mean"].values
    lo = min(all_obs.min(), all_pred.min()) - 5
    hi = max(all_obs.max(), all_pred.max()) + 10

    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, zorder=2, alpha=0.5, label="1:1 line")

    slope, intercept, r_val, p_val, _ = stats.linregress(all_obs, all_pred)
    xs = np.linspace(lo, hi, 200)
    ax.plot(xs, slope * xs + intercept, "r-", linewidth=1.5, zorder=4,
            label=f"OLS fit (r={r_val:.3f})")

    r2 = r_val ** 2
    ax.text(0.05, 0.95,
            f"N cities = {len(df)}\n"
            f"r = {r_val:.3f}   r² = {r2:.3f}\n"
            f"Slope = {slope:.2f}",
            transform=ax.transAxes, fontsize=10, va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8))

    ax.set_xlabel("Observed Mean PM₂.₅ (µg/m³) — 2024 CPCB Annual Mean")
    ax.set_ylabel("D4.2 LightGBM Predicted Mean PM₂.₅ (µg/m³)")
    ax.set_title("Figure 2: City-Level Observed vs Predicted Annual Mean PM₂.₅ (2024)")
    ax.legend(fontsize=7, ncol=2, loc="upper left", framealpha=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.grid(True, linestyle=":", alpha=0.4)

    for suffix, folder in [("fig2_obs_vs_pred.png", D5_FIGURES), ("Figure_2_Obs_vs_Pred.png", D5_PAPER_FIGURES)]:
        fig.savefig(folder / suffix)
    plt.close(fig)
    log.info("Figure 2 saved.")


def fig3_city_bias_barplot():
    """
    Figure 3: Per-city mean bias (predicted − observed) for the 2024 test period.
    """
    df = pd.read_csv(D5_CITY_PRED / "observed_vs_predicted_city.csv")
    df = df.sort_values("bias")

    colors = ["#e74c3c" if b > 0 else "#3498db" for b in df["bias"]]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(df["city"], df["bias"], color=colors, edgecolor="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=1.2, linestyle="-")
    ax.set_xlabel("Mean Bias (Predicted − Observed) µg/m³")
    ax.set_title("Figure 3: Per-City Mean Bias — VAAYU D4.2 LightGBM (2024 Test Period)")
    ax.grid(True, axis="x", linestyle=":", alpha=0.4)

    ax.legend(
        handles=[
            Patch(color="#e74c3c", label="Positive Bias (Overprediction)"),
            Patch(color="#3498db", label="Negative Bias (Underprediction)"),
        ],
        loc="lower right", fontsize=9
    )

    for suffix, folder in [("fig3_city_bias.png", D5_FIGURES), ("Figure_3_City_Bias.png", D5_PAPER_FIGURES)]:
        fig.savefig(folder / suffix)
    plt.close(fig)
    log.info("Figure 3 saved.")


def fig4_city_r2_barplot():
    """
    Figure 4: Per-city R² score for the 2024 test period.
    """
    df = pd.read_csv(D5_CITY_PRED / "observed_vs_predicted_city.csv")
    df = df.sort_values("R2", ascending=True)

    colors = [("#2ecc71" if r2 >= 0.5 else "#f39c12" if r2 >= 0.25 else "#e74c3c") for r2 in df["R2"]]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(df["city"], df["R2"], color=colors, edgecolor="black", linewidth=0.5)
    ax.axvline(0.5, color="gray", linewidth=1.0, linestyle="--", alpha=0.7, label="R²=0.5 threshold")
    ax.set_xlabel("Temporal R² Score (2024 Hourly Data)")
    ax.set_title("Figure 4: Per-City Temporal R² — VAAYU D4.2 LightGBM (2024 Test Period)")
    ax.set_xlim(-0.5, 1.0)
    ax.grid(True, axis="x", linestyle=":", alpha=0.4)
    ax.legend(handles=[
        Patch(color="#2ecc71", label="R² ≥ 0.50 (Good)"),
        Patch(color="#f39c12", label="0.25 ≤ R² < 0.50 (Moderate)"),
        Patch(color="#e74c3c", label="R² < 0.25 (Low)"),
    ], loc="lower right", fontsize=9)

    for suffix, folder in [("fig4_city_r2.png", D5_FIGURES), ("Figure_4_City_R2.png", D5_PAPER_FIGURES)]:
        fig.savefig(folder / suffix)
    plt.close(fig)
    log.info("Figure 4 saved.")


def fig5_ml_vs_idw_comparison():
    """
    Figure 5: Spatial comparison — D4.2 ML predictions vs IDW baseline.
    """
    df_ml = pd.read_csv(D5_SPATIAL / "pm25_spatial_predictions.csv")
    df_idw = pd.read_csv(D5_SPATIAL / "idw_baseline.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 9))
    vmin, vmax = 0, 250

    for ax, data, col, title in [
        (axes[0], df_ml, "predicted_pm25", "D4.2 LightGBM ML (Frozen)"),
        (axes[1], df_idw, "idw_pm25", "IDW Baseline (CPCB Observations)"),
    ]:
        ax.set_facecolor("#ecf0f1")
        sc = ax.scatter(data["longitude"], data["latitude"],
                        c=data[col], cmap="RdYlGn_r", vmin=vmin, vmax=vmax,
                        s=60, alpha=0.85, linewidths=0)
        ax.set_xlim(67.5, 97.5)
        ax.set_ylim(7.0, 37.0)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_title(title, fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.4, linewidth=0.5)

    cbar_ax = fig.add_axes([0.93, 0.15, 0.015, 0.7])
    sm = plt.cm.ScalarMappable(cmap="RdYlGn_r", norm=mcolors.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    fig.colorbar(sm, cax=cbar_ax, label="PM₂.₅ (µg/m³)")

    fig.suptitle(
        "Figure 5: ML Spatial Inference vs IDW Baseline — India, 2024-11-15 06:30 UTC",
        fontsize=13, y=1.01
    )

    for suffix, folder in [("fig5_ml_vs_idw.png", D5_FIGURES), ("Figure_5_ML_vs_IDW.png", D5_PAPER_FIGURES)]:
        fig.savefig(folder / suffix)
    plt.close(fig)
    log.info("Figure 5 saved.")


def fig6_support_classification_map():
    """
    Figure 6: Prediction support/extrapolation classification map.
    """
    df = pd.read_csv(D5_SPATIAL / "pm25_spatial_predictions.csv")

    fig, ax = plt.subplots(figsize=(10, 12))
    ax.set_facecolor("#ecf0f1")

    flag_colors = {
        "SUPPORTED": ("#2ecc71", 0.85, 70),
        "CAUTION": ("#f39c12", 0.70, 60),
        "EXTRAPOLATION": ("#e74c3c", 0.55, 55),
    }
    for flag, (color, alpha, size) in flag_colors.items():
        sub = df[df["support_flag"] == flag]
        ax.scatter(sub["longitude"], sub["latitude"],
                   c=color, s=size, alpha=alpha, linewidths=0, zorder=3, label=flag)

    ax.set_xlim(67.5, 97.5)
    ax.set_ylim(7.0, 37.0)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(
        "Figure 6: Prediction Support Classification\n"
        "VAAYU D5 (0.50° grid, ERA5 0.25° native resolution)",
        fontsize=12
    )
    ax.grid(True, linestyle=":", alpha=0.5, linewidth=0.6)

    counts = df["support_flag"].value_counts()
    legend_labels = {
        "SUPPORTED": f"SUPPORTED ({counts.get('SUPPORTED', 0)} cells)",
        "CAUTION": f"CAUTION ({counts.get('CAUTION', 0)} cells)",
        "EXTRAPOLATION": f"EXTRAPOLATION ({counts.get('EXTRAPOLATION', 0)} cells)",
    }
    handles = [
        Patch(color=flag_colors[f][0], label=legend_labels[f])
        for f in ["SUPPORTED", "CAUTION", "EXTRAPOLATION"]
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=10, framealpha=0.9)

    ax.text(0.99, 0.01,
            "SUPPORTED: Core India landmass (lat<31°N, 72°–92.5°E)\n"
            "CAUTION: Foothills/border/NE corridor\n"
            "EXTRAPOLATION: High Himalayan terrain (lat>33.5°N)",
            transform=ax.transAxes, fontsize=7.5, ha="right",
            va="bottom", color="#7f8c8d", style="italic")

    for suffix, folder in [("fig6_support_map.png", D5_FIGURES), ("Figure_6_Support_Classification.png", D5_PAPER_FIGURES)]:
        fig.savefig(folder / suffix)
    plt.close(fig)
    log.info("Figure 6 saved.")


def fig7_pm25_distribution_histogram():
    """
    Figure 7: PM2.5 frequency distribution — predicted spatial vs observed 2024 CPCB cities.
    """
    df_spatial = pd.read_csv(D5_SPATIAL / "pm25_spatial_predictions.csv")
    df_city = pd.read_csv(D5_CITY_PRED / "observed_vs_predicted_city.csv")

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.hist(df_spatial["predicted_pm25"], bins=30, color="#3498db", alpha=0.65,
            edgecolor="white", linewidth=0.5, density=True, label="Spatial ML Predictions (India Grid)")
    ax.hist(df_city["observed_mean"], bins=12, color="#e74c3c", alpha=0.65,
            edgecolor="white", linewidth=0.5, density=True, label="Observed CPCB City Means (2024)")
    ax.hist(df_city["predicted_mean"], bins=12, color="#f39c12", alpha=0.65,
            edgecolor="white", linewidth=0.5, density=True, label="Predicted City Means (2024)")

    ax.axvline(INDIA_NAAQS_24H, color="#e74c3c", linewidth=1.5,
               linestyle="--", label=f"India NAAQS PM₂.₅ = {INDIA_NAAQS_24H} µg/m³")
    ax.axvline(WHO_PM25_AQG, color="#27ae60", linewidth=1.5,
               linestyle="--", label=f"WHO AQG = {WHO_PM25_AQG} µg/m³")

    ax.set_xlabel("PM₂.₅ Concentration (µg/m³)")
    ax.set_ylabel("Density")
    ax.set_title("Figure 7: PM₂.₅ Frequency Distribution — VAAYU D5 Spatial vs Observed")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.4)

    for suffix, folder in [("fig7_distribution.png", D5_FIGURES), ("Figure_7_Distribution.png", D5_PAPER_FIGURES)]:
        fig.savefig(folder / suffix)
    plt.close(fig)
    log.info("Figure 7 saved.")


def generate_all_figures():
    """Generate all 7 scientific publication figures."""
    log.info("Generating VAAYU D5 publication figures...")
    fig1_spatial_pm25_map()
    fig2_observed_vs_predicted_scatter()
    fig3_city_bias_barplot()
    fig4_city_r2_barplot()
    fig5_ml_vs_idw_comparison()
    fig6_support_classification_map()
    fig7_pm25_distribution_histogram()
    log.info("All 7 figures generated successfully.")
