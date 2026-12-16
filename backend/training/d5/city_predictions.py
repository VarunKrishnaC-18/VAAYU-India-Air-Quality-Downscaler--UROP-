"""
VAAYU D5 — City-Level Inference & Diagnostic Validation
======================================================
Generates frozen model predictions at canonical city monitoring locations
and evaluates diagnostic performance against observed CPCB ground truth.
Zero retraining. Pure .predict() inference.
"""
import json
import logging
from pathlib import Path
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from backend.training.d4_2.features import FEATURE_NAMES, build_features
from backend.training.d5.config import (
    CANONICAL_CITIES, D3_DATASET, D42_EXPECTED_HASH, D42_MODEL_PATH,
    D5_CITY_PRED, TARGET, TARGET_TIMESTAMP_UTC, verify_file_hash
)

log = logging.getLogger("d5.city_predictions")


def load_frozen_model():
    """Verify cryptographic hash and load the frozen D4.2 LightGBM model."""
    actual_hash = verify_file_hash(D42_MODEL_PATH, D42_EXPECTED_HASH)
    log.info("Loading frozen D4.2 model (SHA-256: %s)", actual_hash)
    model = joblib.load(D42_MODEL_PATH)
    assert hasattr(model, "predict"), "Model must implement predict() method!"
    return model, actual_hash


def generate_synoptic_city_predictions(model, model_hash: str) -> pd.DataFrame:
    """
    Generates PM2.5 predictions for the 22 canonical cities at the synoptic target timestamp.
    """
    df_joined = pd.read_csv(D3_DATASET, low_memory=False)
    df_joined["timestamp_utc"] = pd.to_datetime(df_joined["timestamp_utc"], utc=True)
    target_dt = pd.to_datetime(TARGET_TIMESTAMP_UTC, utc=True)

    # Filter to exact synoptic hour
    sub = df_joined[df_joined["timestamp_utc"] == target_dt].copy()

    # For any city missing in joined dataset at this specific hour (e.g. Gangtok/Shillong in 2024),
    # construct row from authoritative meteorology
    present_cities = set(sub["canonical_city"].unique())
    missing_cities = set(CANONICAL_CITIES.keys()) - present_cities

    if missing_cities:
        log.info("Imputing meteorology for non-monitored cities at synoptic hour: %s", missing_cities)
        df_meteo = pd.read_csv(D3_DATASET.parent / "authoritative_meteorology_hourly.csv")
        df_meteo["timestamp_utc"] = pd.to_datetime(df_meteo["timestamp_utc"], utc=True)
        # Match nearest hour (06:00:00Z)
        m_sub = df_meteo[
            (df_meteo["timestamp_utc"] == pd.to_datetime("2024-11-15T06:00:00Z", utc=True)) &
            (df_meteo["city"].isin(missing_cities))
        ].copy()
        m_sub["canonical_city"] = m_sub["city"]
        m_sub["timestamp_utc"] = target_dt
        m_sub["pm25_city_mean"] = np.nan
        sub = pd.concat([sub, m_sub], ignore_index=True)

    # Sort deterministically
    sub = sub.sort_values("canonical_city").reset_index(drop=True)

    # Build frozen 23-feature matrix
    X_city = build_features(sub)
    assert list(X_city.columns) == FEATURE_NAMES

    # Execute frozen model prediction only
    preds = model.predict(X_city)

    out_df = pd.DataFrame({
        "canonical_city": sub["canonical_city"].values,
        "latitude": sub["latitude"].values,
        "longitude": sub["longitude"].values,
        "timestamp": TARGET_TIMESTAMP_UTC,
        "predicted_pm25": np.round(preds, 2),
        "observed_pm25": np.round(sub["pm25_city_mean"].values, 2),
        "model_version": "D4.2-LightGBM",
        "model_hash": model_hash,
    })

    # Save CSV
    csv_path = D5_CITY_PRED / "city_predictions.csv"
    out_df.to_csv(csv_path, index=False)
    log.info("Saved synoptic city predictions: %s", csv_path)

    # Save GeoJSON
    features = []
    for _, row in out_df.iterrows():
        feat = {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(row["longitude"]), float(row["latitude"])],
            },
            "properties": {
                "canonical_city": row["canonical_city"],
                "latitude": float(row["latitude"]),
                "longitude": float(row["longitude"]),
                "timestamp": row["timestamp"],
                "predicted_pm25": float(row["predicted_pm25"]),
                "observed_pm25": None if np.isnan(row["observed_pm25"]) else float(row["observed_pm25"]),
                "model_version": row["model_version"],
                "model_hash": row["model_hash"],
            },
        }
        features.append(feat)

    geojson_doc = {
        "type": "FeatureCollection",
        "metadata": {
            "title": "VAAYU D5 Synoptic City Predictions",
            "timestamp": TARGET_TIMESTAMP_UTC,
            "crs": "EPSG:4326",
            "model_version": "D4.2-LightGBM",
            "model_hash": model_hash,
            "feature_count": len(FEATURE_NAMES),
        },
        "features": features,
    }

    geojson_path = D5_CITY_PRED / "city_predictions.geojson"
    with open(geojson_path, "w") as f:
        json.dump(geojson_doc, f, indent=2)
    log.info("Saved synoptic city GeoJSON: %s", geojson_path)

    # Save JSON
    json_path = D5_CITY_PRED / "city_predictions.json"
    with open(json_path, "w") as f:
        json.dump(out_df.to_dict(orient="records"), f, indent=2)
    log.info("Saved synoptic city JSON: %s", json_path)

    return out_df


def evaluate_2024_city_diagnostics(model, model_hash: str) -> pd.DataFrame:
    """
    Computes diagnostic evaluation metrics across all cities in the untouched 2024 test period.
    Pure post-hoc reporting — no tuning or modification.
    """
    df = pd.read_csv(D3_DATASET, low_memory=False)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df_2024 = df[df["timestamp_utc"].dt.year == 2024].dropna(
        subset=[TARGET, "canonical_city", "timestamp_utc"]
    ).reset_index(drop=True)

    X_2024 = build_features(df_2024)
    y_true = df_2024[TARGET].values.astype(np.float64)
    y_pred = model.predict(X_2024)

    df_2024["y_true"] = y_true
    df_2024["y_pred"] = y_pred

    diagnostics = []
    features_geojson = []

    for city, grp in df_2024.groupby("canonical_city"):
        c_true = grp["y_true"].values
        c_pred = grp["y_pred"].values
        n = len(grp)
        obs_mean = float(np.mean(c_true))
        pred_mean = float(np.mean(c_pred))
        bias = float(pred_mean - obs_mean)
        rmse = float(np.sqrt(mean_squared_error(c_true, c_pred)))
        mae = float(mean_absolute_error(c_true, c_pred))
        r2 = float(r2_score(c_true, c_pred)) if np.var(c_true) > 1e-6 else float("nan")

        coords = CANONICAL_CITIES.get(city, {"lat": float(grp["latitude"].iloc[0]), "lon": float(grp["longitude"].iloc[0])})

        diag_row = {
            "city": city,
            "latitude": coords["lat"],
            "longitude": coords["lon"],
            "observed_mean": round(obs_mean, 2),
            "predicted_mean": round(pred_mean, 2),
            "bias": round(bias, 2),
            "RMSE": round(rmse, 2),
            "MAE": round(mae, 2),
            "R2": round(r2, 4),
            "N": int(n),
        }
        diagnostics.append(diag_row)

        features_geojson.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(coords["lon"]), float(coords["lat"])],
            },
            "properties": diag_row,
        })

    diag_df = pd.DataFrame(diagnostics).sort_values("city").reset_index(drop=True)
    csv_path = D5_CITY_PRED / "observed_vs_predicted_city.csv"
    diag_df.to_csv(csv_path, index=False)
    log.info("Saved 2024 city diagnostic CSV: %s", csv_path)

    geojson_path = D5_CITY_PRED / "city_validation.geojson"
    with open(geojson_path, "w") as f:
        json.dump({
            "type": "FeatureCollection",
            "metadata": {
                "title": "VAAYU D5 2024 City Diagnostic Evaluation",
                "evaluation_period": "2024-01-01 to 2024-12-31",
                "purpose": "Post-hoc scientific validation; zero model tuning",
                "model_version": "D4.2-LightGBM",
                "model_hash": model_hash,
            },
            "features": features_geojson,
        }, f, indent=2)
    log.info("Saved 2024 city validation GeoJSON: %s", geojson_path)

    return diag_df
