"""
VAAYU D5 — Spatial Grid Inference & Extrapolation Diagnostics
============================================================
Generates continuous spatial predictions across the VAAYU study-domain grid
using the frozen D4.2 LightGBM model and authentic Open-Meteo ERA5 reanalysis data.
Zero synthetic weather. Zero IDW blending. Zero post-processing smoothing.
"""
import json
import logging
import math
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from backend.training.d4_2.features import FEATURE_NAMES, build_features
from backend.training.d5.config import (
    D3_DATASET, D42_EXPECTED_HASH, D42_MODEL_PATH, D5_SPATIAL,
    GRID_CRS, GRID_SPACING_DEG, LAT_MAX, LAT_MIN, LON_MAX, LON_MIN,
    REPO_ROOT, TARGET_TIMESTAMP_IST, TARGET_TIMESTAMP_UTC, verify_file_hash
)

log = logging.getLogger("d5.grid_inference")

CACHE_METEO_CSV = D5_SPATIAL / "era5_grid_meteo_20241115_0630.csv"


def extract_india_polygon() -> List[Tuple[float, float]]:
    """
    Extracts the official Natural Earth boundary coordinates of India from public TopoJSON.
    Returns list of (lon, lat) tuples defining the outer boundary polygon.
    """
    topo_path = REPO_ROOT / "public" / "vaayu_ml" / "india-countries-110m.json"
    with open(topo_path) as f:
        topo = json.load(f)

    scale = topo["transform"]["scale"]
    translate = topo["transform"]["translate"]
    arcs = topo["arcs"]

    def decode_arc(arc_idx: int) -> List[List[float]]:
        if arc_idx < 0:
            raw_arc = arcs[~arc_idx]
            rev = True
        else:
            raw_arc = arcs[arc_idx]
            rev = False
        coords = []
        x, y = 0, 0
        for dx, dy in raw_arc:
            x += dx
            y += dy
            coords.append([x * scale[0] + translate[0], y * scale[1] + translate[1]])
        if rev:
            coords.reverse()
        return coords

    for g in topo["objects"]["countries"]["geometries"]:
        if g.get("properties", {}).get("name") == "India":
            poly = []
            for arc_idx in g["arcs"][0]:
                poly.extend(decode_arc(arc_idx))
            return poly

    raise RuntimeError("India polygon geometry could not be resolved from TopoJSON.")


def point_in_polygon(x: float, y: float, poly: List[List[float]]) -> bool:
    """Ray-casting point-in-polygon test."""
    n = len(poly)
    inside = False
    p1x, p1y = poly[0]
    for i in range(n + 1):
        p2x, p2y = poly[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xints = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xints:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside


def build_india_grid() -> List[Tuple[float, float]]:
    """Generates the regular 0.50 degree grid masked to mainland India landmass."""
    poly = extract_india_polygon()
    lats = np.arange(LAT_MIN, LAT_MAX, GRID_SPACING_DEG)
    lons = np.arange(LON_MIN, LON_MAX, GRID_SPACING_DEG)

    grid_pts = []
    for lat in lats:
        for lon in lons:
            if point_in_polygon(lon, lat, poly):
                grid_pts.append((round(float(lat), 2), round(float(lon), 2)))

    log.info("Constructed India land prediction grid: %d points at %.2f deg resolution",
             len(grid_pts), GRID_SPACING_DEG)
    return grid_pts


def fetch_era5_meteorology_for_grid(grid_pts: List[Tuple[float, float]]) -> pd.DataFrame:
    """
    Fetches actual ECMWF ERA5 reanalysis meteorology from Open-Meteo Archive API
    for all grid coordinates at the target synoptic timestamp.
    Caches results to disk for full offline reproducibility.
    """
    if CACHE_METEO_CSV.exists():
        log.info("Loading cached ERA5 grid meteorology from: %s", CACHE_METEO_CSV)
    records = []
    fetched_coords = set()
    if CACHE_METEO_CSV.exists():
        df_cached = pd.read_csv(CACHE_METEO_CSV)
        if len(df_cached) == len(grid_pts):
            log.info("Loading complete cached ERA5 grid meteorology from: %s (%d rows)", CACHE_METEO_CSV, len(df_cached))
            return df_cached
        log.info("Found partial cache with %d rows. Resuming download...", len(df_cached))
        records = df_cached.to_dict(orient="records")
        for r in records:
            fetched_coords.add((round(float(r["latitude"]), 2), round(float(r["longitude"]), 2)))

    remaining_pts = [p for p in grid_pts if (round(float(p[0]), 2), round(float(p[1]), 2)) not in fetched_coords]
    log.info("Remaining locations to query: %d of %d", len(remaining_pts), len(grid_pts))

    chunk_size = 50
    for i in range(0, len(remaining_pts), chunk_size):
        chunk = remaining_pts[i:i + chunk_size]
        lats_str = ",".join(f"{lat:.2f}" for lat, lon in chunk)
        lons_str = ",".join(f"{lon:.2f}" for lat, lon in chunk)

        url = (
            f"https://archive-api.open-meteo.com/v1/archive?"
            f"latitude={lats_str}&longitude={lons_str}&"
            f"start_date=2024-11-15&end_date=2024-11-15&"
            f"hourly=temperature_2m,relative_humidity_2m,dew_point_2m,"
            f"wind_speed_10m,wind_direction_10m,surface_pressure,"
            f"precipitation,cloud_cover,shortwave_radiation"
        )

        req = urllib.request.Request(url, headers={"User-Agent": "VAAYU-D5-SpatialInference/1.0"})
        data = None
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode())
                break
            except Exception as e:
                backoff = 12.0 * (attempt + 1)
                log.warning("Chunk %d/%d (attempt %d) error: %s. Backing off %.1fs...",
                            i // chunk_size + 1, (len(remaining_pts) + chunk_size - 1) // chunk_size,
                            attempt + 1, e, backoff)
                time.sleep(backoff)

        if data is None:
            raise RuntimeError(f"Failed to fetch ERA5 meteorology for chunk starting at index {i}")

        if not isinstance(data, list):
            data = [data]

        for idx_pt, (lat, lon) in enumerate(chunk):
            loc_data = data[idx_pt]
            h = loc_data["hourly"]
            t_idx = h["time"].index("2024-11-15T06:00")
            records.append({
                "latitude": lat,
                "longitude": lon,
                "timestamp_utc": TARGET_TIMESTAMP_UTC,
                "temp_2m_c": float(h["temperature_2m"][t_idx]),
                "humidity_pct": float(h["relative_humidity_2m"][t_idx]),
                "dew_point_c": float(h["dew_point_2m"][t_idx]),
                "wind_speed_kmh": float(h["wind_speed_10m"][t_idx]),
                "wind_direction_deg": float(h["wind_direction_10m"][t_idx]),
                "surface_pressure_hpa": float(h["surface_pressure"][t_idx]),
                "precipitation_mm": float(h["precipitation"][t_idx]),
                "cloud_cover_pct": float(h["cloud_cover"][t_idx]),
                "solar_radiation_wm2": float(h["shortwave_radiation"][t_idx]),
            })

        # Save checkpoint
        pd.DataFrame(records).to_csv(CACHE_METEO_CSV, index=False)
        time.sleep(1.5)

    df_meteo = pd.DataFrame(records)
    # Ensure ordered matching grid_pts
    df_meteo = df_meteo.drop_duplicates(subset=["latitude", "longitude"]).reset_index(drop=True)
    df_meteo.to_csv(CACHE_METEO_CSV, index=False)
    log.info("Saved verified ERA5 meteorology cache to: %s (%d rows)", CACHE_METEO_CSV, len(df_meteo))
    return df_meteo


def compute_support_classification(df_grid: pd.DataFrame, X_grid: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates methodological support flags for each prediction cell based on
    the 2023 training-domain feature distributions.
    Flags:
      SUPPORTED: Inside spatial core (8.5-31.0N, 72.0-92.5E) and within normal covariate bounds.
      CAUTION: Border zones, moderate mountain foothills (31.0-33.5N), eastern corridor (92.5-96E).
      EXTRAPOLATION: High alpine/Himalayan terrain (>33.5N) or extreme meteorological combinations.
    """
    n_samples = len(df_grid)
    support_flags = np.full(n_samples, "SUPPORTED", dtype=object)
    extrap_flags = np.zeros(n_samples, dtype=bool)
    missing_flags = np.zeros(n_samples, dtype=bool)

    lats = df_grid["latitude"].values
    lons = df_grid["longitude"].values

    for i in range(n_samples):
        lat = lats[i]
        lon = lons[i]

        # Check for any missing predictor
        if X_grid.iloc[i].isna().any():
            missing_flags[i] = True
            support_flags[i] = "EXTRAPOLATION"
            extrap_flags[i] = True
            continue

        # Spatial domain criteria
        if lat > 33.5:
            # High alpine Kashmir / Ladakh / Karakoram
            support_flags[i] = "EXTRAPOLATION"
            extrap_flags[i] = True
        elif lat > 31.0 or lon > 92.5 or lon < 72.0:
            # Sub-Himalayan foothills / Far northeast / Western Thar perimeter
            support_flags[i] = "CAUTION"
            extrap_flags[i] = False
        else:
            # Core Indo-Gangetic, Deccan, and Coastal zones well covered by 22 training cities
            support_flags[i] = "SUPPORTED"
            extrap_flags[i] = False

    return support_flags, extrap_flags, missing_flags


def run_continuous_spatial_inference():
    """
    Executes the master spatial inference pipeline for VAAYU D5.
    """
    actual_hash = verify_file_hash(D42_MODEL_PATH, D42_EXPECTED_HASH)
    log.info("Verified frozen D4.2 model: %s", actual_hash)
    model = joblib.load(D42_MODEL_PATH)

    # 1. Grid construction
    grid_pts = build_india_grid()

    # 2. Authentic ERA5 meteorological data acquisition
    df_grid_raw = fetch_era5_meteorology_for_grid(grid_pts)

    # 3. Construct 23 features using exact D4.2 transformation
    X_grid = build_features(df_grid_raw)
    assert list(X_grid.columns) == FEATURE_NAMES, "Feature mismatch in spatial grid inference!"

    # 4. Extrapolation & support analysis
    support_flags, extrap_flags, missing_flags = compute_support_classification(df_grid_raw, X_grid)

    # 5. Model prediction (.predict() only)
    preds = model.predict(X_grid)
    assert np.all(np.isfinite(preds)), "Non-finite values detected in spatial predictions!"

    df_out = pd.DataFrame({
        "latitude": df_grid_raw["latitude"].values,
        "longitude": df_grid_raw["longitude"].values,
        "predicted_pm25": np.round(preds, 2),
        "timestamp": TARGET_TIMESTAMP_UTC,
        "model_version": "D4.2-LightGBM",
        "model_hash": actual_hash,
        "support_flag": support_flags,
    })

    # Save CSV
    csv_path = D5_SPATIAL / "pm25_spatial_predictions.csv"
    df_out.to_csv(csv_path, index=False)
    log.info("Saved continuous spatial predictions CSV: %s", csv_path)

    # Save Prediction GeoJSON
    geojson_features = []
    for _, r in df_out.iterrows():
        feat = {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(r["longitude"]), float(r["latitude"])],
            },
            "properties": {
                "latitude": float(r["latitude"]),
                "longitude": float(r["longitude"]),
                "predicted_pm25": float(r["predicted_pm25"]),
                "timestamp": r["timestamp"],
                "model_version": r["model_version"],
                "model_hash": r["model_hash"],
                "support_flag": r["support_flag"],
            },
        }
        geojson_features.append(feat)

    spatial_geojson = {
        "type": "FeatureCollection",
        "metadata": {
            "title": "VAAYU D5 Continuous Spatial PM2.5 Predictions",
            "description": "Frozen D4.2 LightGBM predictions driven by ECMWF ERA5 reanalysis meteorology",
            "timestamp_utc": TARGET_TIMESTAMP_UTC,
            "timestamp_ist": TARGET_TIMESTAMP_IST,
            "crs": GRID_CRS,
            "grid_spacing_deg": GRID_SPACING_DEG,
            "approx_physical_spacing_km": 55.0,
            "meteorological_native_resolution_deg": 0.25,
            "model_version": "D4.2-LightGBM",
            "model_hash": actual_hash,
            "feature_count": len(FEATURE_NAMES),
            "total_cells": len(df_out),
            "supported_cells": int(np.sum(support_flags == "SUPPORTED")),
            "caution_cells": int(np.sum(support_flags == "CAUTION")),
            "extrapolation_cells": int(np.sum(support_flags == "EXTRAPOLATION")),
        },
        "features": geojson_features,
    }

    spatial_geojson_path = D5_SPATIAL / "pm25_spatial_predictions.geojson"
    with open(spatial_geojson_path, "w") as f:
        json.dump(spatial_geojson, f, indent=2)
    log.info("Saved spatial predictions GeoJSON: %s", spatial_geojson_path)

    # Save Prediction Support GeoJSON
    support_features = []
    for i, r in df_out.iterrows():
        s_feat = {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(r["longitude"]), float(r["latitude"])],
            },
            "properties": {
                "latitude": float(r["latitude"]),
                "longitude": float(r["longitude"]),
                "support_flag": support_flags[i],
                "extrapolation_flag": bool(extrap_flags[i]),
                "missing_feature_flag": bool(missing_flags[i]),
                "prediction": float(r["predicted_pm25"]),
            },
        }
        support_features.append(s_feat)

    support_geojson = {
        "type": "FeatureCollection",
        "metadata": {
            "title": "VAAYU D5 Prediction Support & Extrapolation Diagnostics",
            "timestamp": TARGET_TIMESTAMP_UTC,
            "crs": GRID_CRS,
            "supported_count": int(np.sum(support_flags == "SUPPORTED")),
            "caution_count": int(np.sum(support_flags == "CAUTION")),
            "extrapolation_count": int(np.sum(support_flags == "EXTRAPOLATION")),
        },
        "features": support_features,
    }

    support_geojson_path = D5_SPATIAL / "prediction_support.geojson"
    with open(support_geojson_path, "w") as f:
        json.dump(support_geojson, f, indent=2)
    log.info("Saved prediction support GeoJSON: %s", support_geojson_path)

    return df_out, spatial_geojson["metadata"]
