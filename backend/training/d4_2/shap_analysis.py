"""
VAAYU D4.2 — SHAP Attribution Analysis
=======================================
Computes post-hoc model attributions on the frozen 2024 test holdout.
NOTE: SHAP describes statistical model association/contribution, NOT physical causation.
"""
import json
import logging
from pathlib import Path
from typing import Any, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def run_shap_analysis(
    model: Any,
    model_name: str,
    X_test: pd.DataFrame,
    feature_names: List[str],
    out_dir: Path,
    sample_size: int = 5000,
) -> dict:
    try:
        import shap
    except ImportError:
        log.warning("shap package not installed — skipping.")
        return {"status": "not_installed"}

    out_dir.mkdir(parents=True, exist_ok=True)

    if len(X_test) > sample_size:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X_test), sample_size, replace=False)
        X_sample = X_test.iloc[idx].reset_index(drop=True)
    else:
        X_sample = X_test.reset_index(drop=True)

    log.info("Computing TreeExplainer SHAP values on %d samples ...", len(X_sample))
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_sample)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]

    np.save(out_dir / "shap_values.npy", shap_vals)

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    ranking = sorted(
        zip(feature_names, [float(x) for x in mean_abs]),
        key=lambda x: x[1],
        reverse=True,
    )

    summary = {
        "model": model_name,
        "sample_size": len(X_sample),
        "causality_disclaimer": "SHAP values describe statistical model attribution and relative predictive contribution, not physical atmospheric causation.",
        "feature_importance": [
            {"rank": i + 1, "feature": f, "mean_abs_shap": round(v, 4)}
            for i, (f, v) in enumerate(ranking)
        ],
    }
    with open(out_dir / "shap_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # 1. Bar plot
    fig, ax = plt.subplots(figsize=(10, 8), dpi=200)
    top_feats = ranking[:15][::-1]
    y_pos = np.arange(len(top_feats))
    ax.barh(y_pos, [x[1] for x in top_feats], color="#38bdf8", height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in top_feats], fontsize=10)
    ax.set_xlabel("Mean |SHAP Value| (µg/m³ PM₂.₅ impact)", fontsize=11, fontweight="bold")
    ax.set_title(f"VAAYU D4.2 — Feature Attribution ({model_name})", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(out_dir / "shap_bar.png")
    plt.close()

    # 2. Summary plot
    try:
        fig, ax = plt.subplots(figsize=(10, 8), dpi=200)
        shap.summary_plot(shap_vals, X_sample, feature_names=feature_names, show=False, max_display=15)
        plt.title(f"VAAYU D4.2 — SHAP Summary Distribution ({model_name})", fontsize=12, fontweight="bold", pad=12)
        plt.tight_layout()
        plt.savefig(out_dir / "shap_summary.png")
        plt.close()
    except Exception as e:
        log.warning("Could not generate summary plot: %s", e)

    # 3. Dependence plot for top feature
    try:
        top_feature = ranking[0][0]
        fig, ax = plt.subplots(figsize=(8, 6), dpi=200)
        shap.dependence_plot(top_feature, shap_vals, X_sample, feature_names=feature_names, ax=ax, show=False)
        plt.title(f"VAAYU D4.2 — SHAP Dependence: {top_feature}", fontsize=11, fontweight="bold", pad=10)
        plt.tight_layout()
        plt.savefig(out_dir / "shap_dependence.png")
        plt.close()
    except Exception as e:
        log.warning("Could not generate dependence plot: %s", e)

    log.info("SHAP analysis successfully saved to %s", out_dir)
    return summary
