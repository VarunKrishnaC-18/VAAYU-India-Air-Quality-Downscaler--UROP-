"""
VAAYU D4.2 — Final Temporal Holdout Evaluation
==============================================
Evaluates the final selected model ONCE on the frozen 2024 test dataset.
"""
from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score


def evaluate_temporal_holdout(
    model: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Evaluates trained model on the untouched 2024 test set.
    """
    preds = model.predict(X_test)

    r2 = float(r2_score(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))
    med_ae = float(median_absolute_error(y_test, preds))
    mbe = float(np.mean(preds - y_test))

    p_corr, _ = pearsonr(y_test, preds)
    s_corr, _ = spearmanr(y_test, preds)

    metrics = {
        "r2": round(r2, 6),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "median_absolute_error": round(med_ae, 4),
        "mean_bias_error": round(mbe, 4),
        "pearson_r": round(float(p_corr), 4),
        "spearman_rho": round(float(s_corr), 4),
        "n_samples": int(len(y_test)),
    }
    return metrics, preds
