"""
VAAYU D5 — Independent IDW (Inverse Distance Weighting) Baseline
================================================================
Generates an unblended, strictly segregated spatial interpolation baseline
from observed CPCB ground monitoring stations.
NEVER blended with ML model predictions.
"""
import json
import logging
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from backend.training.d5.config import (
    D3_DATASET, D5_SPATIAL, GRID_CRS, TARGET_TIMESTAMP_UTC
)
from backend.training.d5.grid_inference import build_india_grid

log = logging.getLogger("d5.idw_baseline")


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great circle distance in kilometers between two geographic points."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0)**2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return r * c


def run_idw_baseline(power: float = 2.0):
    """
    Interpolates observed city PM2.5 concentrations to the prediction grid
    using Inverse Distance Weighting. Kept completely separate from ML predictions.
    """
    log.info("Computing unblended IDW spatial baseline (power=%.1f)...", power)
    df_joined = pd.read_csv(D3_DATASET, low_memory=False)
    df_joined["timestamp_utc"] = pd.to_datetime(df_joined["timestamp_utc"], utc=True)
    target_dt = pd.to_datetime(TARGET_TIMESTAMP_UTC, utc=True)

    sub = df_joined[df_joined["timestamp_utc"] == target_dt].dropna(subset=["pm25_city_mean"])
    obs_lats = sub["latitude"].values
    obs_lons = sub["longitude"].values
    obs_pm25 = sub["pm25_city_mean"].values

    log.info("IDW source observations: %d valid CPCB cities at %s", len(obs_pm25), TARGET_TIMESTAMP_UTC)

    grid_pts = build_india_grid()
    idw_results = []
    geojson_features = []

    for lat, lon in grid_pts:
        dists = np.array([haversine_distance_km(lat, lon, o_lat, o_lon) for o_lat, o_lon in zip(obs_lats, obs_lons)])
        # If exact match or very close (< 2 km), take exact observation
        min_idx = np.argmin(dists)
        if dists[min_idx] < 2.0:
            val = float(obs_pm25[min_idx])
        else:
            weights = 1.0 / (dists ** power)
            val = float(np.sum(weights * obs_pm25) / np.sum(weights))

        val = round(val, 2)
        idw_results.append({
            "latitude": lat,
            "longitude": lon,
            "idw_pm25": val,
            "timestamp": TARGET_TIMESTAMP_UTC,
        })

        geojson_features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(lon), float(lat)],
            },
            "properties": {
                "latitude": float(lat),
                "longitude": float(lon),
                "idw_pm25": float(val),
                "timestamp": TARGET_TIMESTAMP_UTC,
                "method": "Inverse Distance Weighting (p=2.0)",
            },
        })

    geojson_path = D5_SPATIAL / "idw_baseline.geojson"
    with open(geojson_path, "w") as f:
        json.dump({
            "type": "FeatureCollection",
            "metadata": {
                "title": "VAAYU D5 Independent IDW Spatial Baseline",
                "purpose": "Academic baseline comparison; completely unblended with ML",
                "timestamp": TARGET_TIMESTAMP_UTC,
                "crs": GRID_CRS,
                "source_cities_count": len(obs_pm25),
                "power": power,
            },
            "features": geojson_features,
        }, f, indent=2)

    df_idw = pd.DataFrame(idw_results)
    df_idw.to_csv(D5_SPATIAL / "idw_baseline.csv", index=False)
    log.info("Saved IDW baseline: %s (%d cells)", geojson_path, len(df_idw))
    return df_idw
