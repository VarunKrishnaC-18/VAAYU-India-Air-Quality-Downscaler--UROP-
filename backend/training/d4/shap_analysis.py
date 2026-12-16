"""
VAAYU D4 — SHAP Explainability
================================
Generates SHAP values for the selected final D4 model ONLY.
NO legacy SHAP outputs are referenced.
Interpretation: model attribution (not causal effect).
"""
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = logging.getLogger(__name__)

_BG_FIG  = "#0f1117"
_BG_AXES = "#1a1d27"


def run_shap(model: Any, model_name: str,
             X_sample: pd.DataFrame, feature_names: list,
             out_dir: Path, max_samples: int = 5000):
    """
    Compute SHAP values for the final D4 model and save:
      - shap_summary.png
      - shap_bar.png
      - shap_values.npy (for reproducibility)
      - shap_dependence_<top2>.png

    Parameters
    ----------
    model       : fitted model (XGBoost, LightGBM, or RandomForest)
    model_name  : model identifier string
    X_sample    : feature DataFrame (subsample allowed for speed)
    feature_names : ordered list matching X_sample columns
    out_dir     : vaayu_ml/d4/shap/
    """
    try:
        import shap
    except ImportError:
        log.warning("shap not installed — skipping SHAP analysis.")
        return {"status": "shap_not_installed"}

    out_dir.mkdir(parents=True, exist_ok=True)

    # Subsample for speed
    if len(X_sample) > max_samples:
        idx = np.random.RandomState(42).choice(len(X_sample), max_samples, replace=False)
        X_shap = X_sample.iloc[idx].reset_index(drop=True)
    else:
        X_shap = X_sample.reset_index(drop=True)

    log.info("Computing SHAP values for %s on %d samples...", model_name, len(X_shap))

    # Choose explainer
    try:
        if model_name in ("XGBoost", "LightGBM"):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_shap)
        else:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_shap)
    except Exception as e:
        log.warning("SHAP TreeExplainer failed (%s) — trying KernelExplainer on 200 rows.", e)
        background = shap.maskers.Independent(X_shap.head(100))
        explainer = shap.Explainer(model.predict, background)
        shap_values = explainer(X_shap.head(200)).values

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    # Save raw SHAP values
    np.save(out_dir / "shap_values.npy", shap_values)

    # ── SHAP summary dot plot ─────────────────────────────────────────────────
    plt.rcParams.update({
        "figure.facecolor": _BG_FIG,
        "axes.facecolor":   _BG_AXES,
        "text.color":       "#e0e0e0",
        "axes.labelcolor":  "#e0e0e0",
        "xtick.color":      "#a0a0a0",
        "ytick.color":      "#a0a0a0",
    })
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor(_BG_FIG)
    shap.summary_plot(shap_values, X_shap, feature_names=feature_names,
                      show=False, plot_type="dot", max_display=20, color_bar=True)
    plt.title(f"VAAYU D4 — SHAP Summary ({model_name})\n"
              f"Model attribution — not causal effect", color="#e0e0e0", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=150, bbox_inches="tight",
                facecolor=_BG_FIG)
    plt.close()
    log.info("SHAP summary plot saved.")

    # ── SHAP bar (mean |SHAP|) ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor(_BG_FIG)
    shap.summary_plot(shap_values, X_shap, feature_names=feature_names,
                      show=False, plot_type="bar", max_display=20)
    plt.title(f"VAAYU D4 — SHAP Feature Contribution ({model_name})", color="#e0e0e0", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_bar.png", dpi=150, bbox_inches="tight",
                facecolor=_BG_FIG)
    plt.close()
    log.info("SHAP bar plot saved.")

    # ── SHAP dependence plots for top-2 features ──────────────────────────────
    mean_abs = np.abs(shap_values).mean(axis=0)
    top2_idx = np.argsort(mean_abs)[::-1][:2]

    for idx in top2_idx:
        feat_name = feature_names[idx]
        try:
            fig, ax = plt.subplots(figsize=(8, 5))
            fig.patch.set_facecolor(_BG_FIG)
            ax.set_facecolor(_BG_AXES)
            shap.dependence_plot(
                idx, shap_values, X_shap,
                feature_names=feature_names,
                show=False, ax=ax,
            )
            ax.set_title(f"SHAP Dependence: {feat_name} ({model_name})", color="#e0e0e0")
            plt.tight_layout()
            plt.savefig(out_dir / f"shap_dependence_{feat_name}.png", dpi=150,
                        bbox_inches="tight", facecolor=_BG_FIG)
            plt.close()
            log.info("SHAP dependence plot saved for %s", feat_name)
        except Exception as e:
            log.warning("SHAP dependence plot failed for %s: %s", feat_name, e)

    # Mean absolute SHAP per feature
    mean_shap = {feature_names[i]: round(float(mean_abs[i]), 6)
                 for i in range(len(feature_names))}
    sorted_shap = dict(sorted(mean_shap.items(), key=lambda x: -x[1]))

    result = {
        "model":          model_name,
        "n_samples":      int(len(X_shap)),
        "status":         "PASS",
        "mean_abs_shap":  sorted_shap,
    }

    with open(out_dir / "shap_summary.json", "w") as f:
        json.dump(result, f, indent=2)

    log.info("SHAP analysis complete for %s", model_name)
    return result
