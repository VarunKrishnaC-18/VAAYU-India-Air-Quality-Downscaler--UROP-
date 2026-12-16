"""
VAAYU Training Pipeline - Generate Artifacts Module

Generates spatial GeoJSON grid predictions and city-level predictions JSON.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / 'vaayu_ml'
TRAINING_DATA_FILE = OUTPUT_DIR / 'training_data.csv'

# India geographic bounds
INDIA_BOUNDS = {
    'lat_min': 8.0,
    'lat_max': 37.0,
    'lon_min': 68.0,
    'lon_max': 97.0,
}

GRID_RESOLUTION = 0.5  # degrees


def load_model_and_scaler():
    """Load the final advanced model and its matching scaler."""
    model_path = OUTPUT_DIR / 'model_best_advanced.pkl'
    scaler_path = OUTPUT_DIR / 'scaler_advanced.pkl'
    
    if not model_path.exists() or not scaler_path.exists():
        logger.error(f"Model or scaler not found. Run: python backend/training/train_models.py")
        return None, None
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    logger.info(f"Loaded model and scaler")
    return model, scaler


def load_features_list():
    """Load feature list from JSON."""
    features_json = OUTPUT_DIR / 'features.json'
    if features_json.exists():
        with open(features_json, 'r') as f:
            return json.load(f)
    
    # Fallback
    return [
        'aod', 'aod_wind_interact', 'aod_humidity', 'aod_clearsky',
        'temp', 'humidity', 'wind_speed', 'wind_dir', 'pressure',
        'precip', 'cloud_cover', 'visibility', 'radiation',
        'ventilation', 'inversion_risk', 'washout_flag', 'dew_depression',
        'lat', 'lon', 'igp_distance', 'zone',
        'month_sin', 'month_cos', 'doy_sin', 'doy_cos', 'season', 'month',
    ]


def create_synthetic_features(lat: float, lon: float, features_list: list) -> dict:
    """
    Create synthetic feature values for a grid point.
    Uses simple geospatial and seasonal patterns.
    """
    # IGP center
    igp_lat, igp_lon = 26.5, 81.0
    
    features = {}
    
    # Temperature pattern (decreases toward south/coast)
    features['temp'] = 25.0 + 5.0 * np.sin(np.radians(lat * 3.2)) + 2.0 * np.cos(np.radians(lon * 2.0))
    
    # Humidity (higher in coastal regions)
    features['humidity'] = 55.0 + 15.0 * (1.0 - np.abs(lon - 82.0) / 30.0)
    
    # Wind speed
    features['wind_speed'] = 2.5 + 1.5 * np.abs(np.sin(np.radians((lat + lon) * 2.0)))
    
    # Wind direction
    features['wind_dir'] = (lat * 7.0 + lon * 5.0) % 360.0
    
    # Pressure
    features['pressure'] = 1008.0 + 2.0 * np.cos(np.radians(lat * 2.5))
    
    # Precipitation (monsoon pattern)
    features['precip'] = max(0.0, 3.0 + 2.0 * np.sin(np.radians(lon * 1.5)))
    
    # Cloud cover
    features['cloud_cover'] = 50.0 + 20.0 * np.sin(np.radians(lon * 1.7))
    
    # Visibility (km)
    features['visibility'] = 10.0 + 15.0 * np.cos(np.radians(lat * 2.0))
    
    # Radiation
    features['radiation'] = 180.0 + 50.0 * np.sin(np.radians(lat * 3.0))
    
    # AOD proxy (higher in IGP)
    dist_igp = np.sqrt((lat - igp_lat)**2 + (lon - igp_lon)**2)
    features['aod'] = max(0.05, 0.5 - 0.05 * dist_igp)
    
    # Aerosol interactions
    features['aod_wind_interact'] = features['aod'] / max(features['wind_speed'], 0.5)
    features['aod_humidity'] = features['aod'] * (features['humidity'] / 100.0)
    features['aod_clearsky'] = features['aod'] * (1.0 - (features['cloud_cover'] / 100.0) * 0.3)
    
    # Derived physical
    features['ventilation'] = features['wind_speed'] * (1000.0 / features['pressure'])
    features['inversion_risk'] = 1.0 if (features['temp'] < 15.0 and features['wind_speed'] < 3.0) else 0.0
    features['washout_flag'] = 1.0 if features['precip'] > 5.0 else 0.0
    features['dew_depression'] = max(0.0, features['temp'] - (features['temp'] - (100.0 - features['humidity']) / 5.0))
    
    # Geographic
    features['lat'] = lat
    features['lon'] = lon
    features['igp_distance'] = dist_igp
    
    # Zone encoding
    if lat > 25.0 and lon > 75.0 and lon < 88.0:
        features['zone'] = 0  # North
    elif lat < 20.0:
        features['zone'] = 1  # South
    elif lon < 75.0:
        features['zone'] = 2  # West
    elif lon > 88.0:
        features['zone'] = 3  # East
    else:
        features['zone'] = 4  # NE
    
    # Temporal (assume current month/season - in real use, would be dynamic)
    month = 1  # January for reproducibility
    doy = 15
    features['month_sin'] = np.sin(2 * np.pi * month / 12)
    features['month_cos'] = np.cos(2 * np.pi * month / 12)
    features['doy_sin'] = np.sin(2 * np.pi * doy / 365)
    features['doy_cos'] = np.cos(2 * np.pi * doy / 365)
    features['season'] = (month % 12 // 3)
    features['month'] = month
    
    return features


def generate_spatial_grid(model, scaler, features_list: list):
    """
    Generate predictions over the offline 0.5° grid covering India.

    The API uses a separate city-focused 0.01° generator at request/startup
    time; both paths use the same final model and feature ordering.
    """
    logger.info(f"Generating spatial grid predictions...")
    
    # Create grid
    lats = np.arange(INDIA_BOUNDS['lat_min'], INDIA_BOUNDS['lat_max'] + GRID_RESOLUTION, GRID_RESOLUTION)
    lons = np.arange(INDIA_BOUNDS['lon_min'], INDIA_BOUNDS['lon_max'] + GRID_RESOLUTION, GRID_RESOLUTION)
    
    logger.info(f"  Grid dimensions: {len(lats)} × {len(lons)} = {len(lats) * len(lons)} points")
    
    features = []
    
    for lat in lats:
        for lon in lons:
            feat_dict = create_synthetic_features(lat, lon, features_list)
            features.append(feat_dict)
    
    features_df = pd.DataFrame(features)[features_list]
    
    # Scale and predict
    features_scaled = scaler.transform(features_df)
    predictions_log = model.predict(features_scaled)
    predictions = np.expm1(predictions_log)  # Inverse log transform
    
    # Create GeoJSON
    geojson_features = []
    for i, (lat, lon) in enumerate([(l, lo) for l in lats for lo in lons]):
        pm25 = float(predictions[i])
        
        # AQI calculation (approximation)
        aqi = int(np.clip(pm25 * 1.9 + 12.0, 0, 500))
        
        # Category
        if pm25 <= 50:
            category = 'Good'
        elif pm25 <= 100:
            category = 'Satisfactory'
        elif pm25 <= 200:
            category = 'Moderate'
        elif pm25 <= 300:
            category = 'Poor'
        elif pm25 <= 400:
            category = 'Very Poor'
        else:
            category = 'Severe'
        
        feature = {
            'type': 'Feature',
            'geometry': {
                'type': 'Point',
                'coordinates': [lon, lat],
            },
            'properties': {
                'pm25': pm25,
                'aqi': aqi,
                'category': category,
            }
        }
        geojson_features.append(feature)
    
    geojson = {
        'type': 'FeatureCollection',
        'properties': {
            'description': 'VAAYU PM2.5 Downscaled Spatial Grid (0.5° resolution)',
            'resolution_deg': GRID_RESOLUTION,
            'grid_points': len(geojson_features),
            'crs': 'EPSG:4326',
        },
        'features': geojson_features,
    }
    
    logger.info(f"  Generated {len(geojson_features)} predictions")
    
    # Save GeoJSON
    output_file = OUTPUT_DIR / 'spatial_map.geojson'
    with open(output_file, 'w') as f:
        json.dump(geojson, f)
    
    logger.info(f"  ✓ Saved to {output_file}")
    
    return geojson


def generate_city_predictions(model, scaler, features_list: list):
    """
    Generate city-level predictions based on training data.
    """
    logger.info(f"Generating city-level predictions...")
    
    if not TRAINING_DATA_FILE.exists():
        logger.warning(f"Training data file not found: {TRAINING_DATA_FILE}")
        return []
    
    df = pd.read_csv(TRAINING_DATA_FILE)
    
    # Get latest data per city
    city_data = df.sort_values('date').groupby('city').tail(1)
    
    city_predictions = []
    
    for _, row in city_data.iterrows():
        feat_dict = {feat: row[feat] for feat in features_list if feat in row}
        feat_df = pd.DataFrame([feat_dict])[features_list]
        
        # Scale and predict
        feat_scaled = scaler.transform(feat_df)
        pred_log = model.predict(feat_scaled)[0]
        pred_pm25 = float(np.expm1(pred_log))
        
        # AQI
        aqi = int(np.clip(pred_pm25 * 1.9 + 12.0, 0, 500))
        
        # Category
        if pred_pm25 <= 50:
            category = 'Good'
        elif pred_pm25 <= 100:
            category = 'Satisfactory'
        elif pred_pm25 <= 200:
            category = 'Moderate'
        elif pred_pm25 <= 300:
            category = 'Poor'
        elif pred_pm25 <= 400:
            category = 'Very Poor'
        else:
            category = 'Severe'
        
        city_predictions.append({
            'city': row['city'],
            'lat': row['lat'],
            'lon': row['lon'],
            'pm25_predicted': pred_pm25,
            'aqi': aqi,
            'category': category,
            'date': str(row['date']),
        })
    
    logger.info(f"  Generated predictions for {len(city_predictions)} cities")
    
    # Save JSON
    output_file = OUTPUT_DIR / 'city_predictions.json'
    with open(output_file, 'w') as f:
        json.dump(city_predictions, f, indent=2)
    
    logger.info(f"  ✓ Saved to {output_file}")
    
    return city_predictions


def main():
    """Main artifact generation workflow."""
    logger.info("=== Generating Artifacts ===\n")
    
    # Load model and scaler
    model, scaler = load_model_and_scaler()
    if model is None or scaler is None:
        logger.error("Failed to load model or scaler")
        return
    
    # Load features
    features_list = load_features_list()
    logger.info(f"Using {len(features_list)} features\n")
    
    # Generate spatial grid
    spatial_geojson = generate_spatial_grid(model, scaler, features_list)
    
    # Generate city predictions
    city_preds = generate_city_predictions(model, scaler, features_list)
    
    logger.info(f"\n✓ Artifact generation complete!")


if __name__ == '__main__':
    main()
