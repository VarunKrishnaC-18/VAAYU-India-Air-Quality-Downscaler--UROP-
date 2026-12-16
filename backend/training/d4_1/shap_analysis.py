"""
VAAYU D4.1 — SHAP Explainability
==================================
Generates SHAP attribution values for the final selected D4.1 model.
Saves:
  - shap_summary.png
  - shap_bar.png
  - shap_values.npy
  - shap_summary.json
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


def run_shap(
    model: Any,
    model_name: str,
    X_sample: pd.DataFrame,
    feature_names: List[str],
    out_dir: Path,
    max_samples: int = 5000,
) -> dict:
    try:
        import shap
    except ImportError:
        log.warning("shap not installed — skipping SHAP.")
        return {"status": "shap_not_installed"}

    out_dir.mkdir(parents=True, exist_ok=True)

    if len(X_sample) > max_samples:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X_sample), max_samples, replace=False)
        X_shap = X_sample.iloc[idx].reset_index(drop=True)
    else:
        X_shap = X_sample.reset_index(drop=True)

    log.info("Computing TreeExplainer SHAP for %s on %d samples ...", model_name, len(X_shap))
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_shap)
    except Exception as e:
        log.warning("TreeExplainer failed (%s), using Explainer fallback", e)
        explainer = shap.Explainer(model.predict, shap.maskers.Independent(X_shap.head(100)))
        shap_values = explainer(X_shap.head(500)).values

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    np.save(out_dir / "shap_values.npy", shap_values)

    # Calculate mean absolute SHAP
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    feat_importance = sorted(
        zip(feature_names, [float(x) for x in mean_abs_shap]),
        key=lambda x: x[1],
        reverse=True,
    )
    shap_summary = {
        "model": model_name,
        "n_samples": len(X_shap),
        "feature_importance_ranking": [
            {"rank": i + 1, "feature": f, "mean_abs_shap": round(val, 4)}
            for i, (f, val) in enumerate(feat_importance)
        ],
    }
    with open(out_dir / "shap_summary.json", "w") as f:
        json.dump(shap_summary, f, indent=2)

    # 1. Bar Plot
    fig, ax = plt.subplots(figsize=(10, 8), dpi=200)
    top_feats = feat_importance[:15][::-1]
    y_pos = np.arange(len(top_feats))
    ax.barh(y_pos, [x[1] for x in top_feats], color="#3b82f6", edgecolor="none", height=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in top_feats], fontsize=10)
    ax.set_xlabel("Mean |SHAP Value| (µg/m³ PM₂.₅ impact)", fontsize=11, fontweight="bold")
    ax.set_title(f"VAAYU D4.1 — Feature Attribution ({model_name})", fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(out_dir / "shap_bar.png")
    plt.close()

    # 2. Summary Dot Plot
    try:
        fig, ax = plt.subplots(figsize=(10, 8), dpi=200)
        shap.summary_plot(shap_values, X_shap, feature_names=feature_names, show=False, max_display=15)
        plt.title(f"VAAYU D4.1 — SHAP Summary ({model_name})", fontsize=12, fontweight="bold", pad=12)
        plt.tight_layout()
        plt.savefig(out_dir / "shap_summary.png")
        plt.close()
    except Exception as e:
        log.warning("Could not generate shap.summary_plot: %s", e)

    log.info("SHAP analysis complete and saved to %s", out_dir)
    return shap_summary
