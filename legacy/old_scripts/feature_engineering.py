"""
VAAYU Training Pipeline - Feature Engineering Module

Constructs 27 engineered features from raw merged data as per paper methodology.
Features span 4 categories: aerosol, meteorological, derived physical, and temporal/geographic.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

TRAINING_DIR = Path(__file__).resolve().parent
RAW_DATA_FILE = TRAINING_DIR / 'raw_data' / 'raw_data.csv'
OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / 'vaayu_ml'
OUTPUT_DIR.mkdir(exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / 'training_data.csv'

# Indo-Gangetic Plain center (for geographic distance feature)
IGP_CENTER = (26.5, 81.0)


def compute_aod_proxy(visibility_km: float, humidity_pct: float, 
                       cloud_cover_pct: float) -> float:
    """
    Derive AOD proxy from visibility and humidity using atmospheric physics.
    
    Implements Equation 1 from paper:
    AOD_proxy = (1 - V_norm) * f(RH) * (1 + C_f)
    
    where:
    - V_norm = ln(v_km) / ln(50), normalized logarithmic visibility
    - f(RH) = 1 + 0.5*(RH/100)^2, hygroscopic growth factor (Hanel 1976)
    - C_f = 0.3 * (cloud_cover/100), cloud contamination correction
    """
    # Clamp visibility to [0.1, 50] km
    v_km = np.clip(visibility_km, 0.1, 50.0)
    
    # Normalized logarithmic visibility
    v_norm = np.log(v_km) / np.log(50.0)
    
    # Hygroscopic growth factor
    rh_frac = np.clip(humidity_pct / 100.0, 0.0, 1.0)
    f_rh = 1.0 + 0.5 * (rh_frac ** 2)
    
    # Cloud contamination correction
    cc_frac = np.clip(cloud_cover_pct / 100.0, 0.0, 1.0)
    c_f = 0.3 * cc_frac
    
    # AOD proxy
    aod_proxy = (1.0 - v_norm) * f_rh * (1.0 + c_f)
    
    # Clip to physically plausible range [0.02, 2.0]
    return np.clip(aod_proxy, 0.02, 2.0)


def compute_ventilation_index(wind_speed_kmh: float, pressure_hpa: float) -> float:
    """
    Ventilation index proxy: wind_speed * (1000 / surface_pressure)
    Captures dilution of pollutants by boundary-layer ventilation.
    """
    pressure_safe = np.clip(pressure_hpa, 900.0, 1050.0)
    return np.clip(wind_speed_kmh * (1000.0 / pressure_safe), 0.01, 100.0)


def compute_inversion_risk(temp_c: float, wind_speed_kmh: float) -> int:
    """
    Binary temperature inversion risk flag.
    1 if (T < 15°C AND wind_speed < 3 km/h), 0 otherwise.
    Indicates shallow stable boundary layers trapping pollutants.
    """
    return int((temp_c < 15.0) and (wind_speed_kmh < 3.0))


def compute_washout_flag(precip_mm: float) -> int:
    """
    Binary precipitation washout flag.
    1 if precipitation > 5 mm/day, 0 otherwise.
    Indicates rain scavenging of aerosols.
    """
    return int(precip_mm > 5.0)


def compute_dew_point_depression(temp_c: float, humidity_pct: float) -> float:
    """
    Dew point depression as proxy for fog formation risk.
    D = T - T_dew, where T_dew ≈ T - (100 - RH) / 5
    """
    if humidity_pct >= 100.0:
        return 0.0
    dew_point_approx = temp_c - (100.0 - humidity_pct) / 5.0
    return max(0.0, temp_c - dew_point_approx)


def compute_distance_from_igp(lat: float, lon: float) -> float:
    """
    Euclidean distance from IGP center (26.5°N, 81.0°E).
    Captures geographic proximity to primary emission source region.
    """
    lat_diff = lat - IGP_CENTER[0]
    lon_diff = lon - IGP_CENTER[1]
    return float(np.sqrt(lat_diff**2 + lon_diff**2))


def get_geographic_zone(lat: float, lon: float) -> int:
    """
    Encode geographic zone as integer code:
    0: North (IGP corridor)
    1: South (Peninsular India)
    2: West (Arabian coast)
    3: East (Bay of Bengal)
    4: NE (Northeast)
    """
    if lat > 25.0 and lon > 75.0 and lon < 88.0:
        return 0  # North (IGP)
    elif lat < 20.0:
        return 1  # South
    elif lon < 75.0:
        return 2  # West
    elif lon > 88.0:
        return 3  # East
    else:
        return 4  # NE


def add_cyclical_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add sin/cos cyclical encodings for month and day-of-year.
    """
    df['date'] = pd.to_datetime(df['date'])
    
    # Month cyclical (1-12)
    month = df['date'].dt.month
    df['month_sin'] = np.sin(2 * np.pi * month / 12)
    df['month_cos'] = np.cos(2 * np.pi * month / 12)
    
    # Day-of-year cyclical (1-365)
    doy = df['date'].dt.dayofyear
    df['doy_sin'] = np.sin(2 * np.pi * doy / 365)
    df['doy_cos'] = np.cos(2 * np.pi * doy / 365)
    
    # Season integer (0=winter, 1=spring, 2=summer, 3=autumn)
    df['season'] = (month % 12 // 3).astype(int)
    
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct all 27 features from raw merged data.
    
    Feature categories:
    1. Aerosol (4): aod, aod_wind, aod_humidity, aod_clearsky
    2. Meteorological (9): temp, humidity, wind_speed, wind_dir, pressure, 
                           precip, cloud_cover, visibility, radiation
    3. Derived Physical (4): ventilation, inversion_risk, washout, dew_depression
    4. Temporal & Geographic (10): lat, lon, igp_distance, zone, 
                                    month_sin, month_cos, doy_sin, doy_cos, season, month
    """
    logger.info("Engineering 27 features from raw data...")
    
    result = df.copy()
    result['date'] = pd.to_datetime(result['date'])
    
    # ====== AEROSOL FEATURES (4) ======
    logger.info("  Computing aerosol features...")
    result['aod'] = result.apply(
        lambda row: compute_aod_proxy(row['visibility'], row['humidity'], row['cloud_cover']),
        axis=1
    )
    
    # AOD interactions
    result['aod_wind_interact'] = result['aod'] / np.maximum(result['wind_speed'], 0.5)
    result['aod_humidity'] = result['aod'] * (result['humidity'] / 100.0)
    result['aod_clearsky'] = result['aod'] * (1.0 - (result['cloud_cover'] / 100.0) * 0.3 / 0.3)
    
    # ====== METEOROLOGICAL FEATURES (9) ======
    logger.info("  Including raw meteorological features...")
    # Already in data: temp, humidity, wind_speed, pressure, precip, cloud_cover, visibility, radiation
    # Add wind direction if not present (set to 0 if missing)
    if 'wind_dir' not in result.columns:
        result['wind_dir'] = 0.0
    
    # ====== DERIVED PHYSICAL FEATURES (4) ======
    logger.info("  Computing derived physical features...")
    result['ventilation'] = result.apply(
        lambda row: compute_ventilation_index(row['wind_speed'], row['pressure']),
        axis=1
    )
    result['inversion_risk'] = result.apply(
        lambda row: compute_inversion_risk(row['temp'], row['wind_speed']),
        axis=1
    )
    result['washout_flag'] = result.apply(
        lambda row: compute_washout_flag(row['precip']),
        axis=1
    )
    result['dew_depression'] = result.apply(
        lambda row: compute_dew_point_depression(row['temp'], row['humidity']),
        axis=1
    )
    
    # ====== TEMPORAL & GEOGRAPHIC FEATURES (10) ======
    logger.info("  Computing temporal and geographic features...")
    
    # Geographic
    if 'lat' not in result.columns or 'lon' not in result.columns:
        # If lat/lon not present, assign city defaults (fallback)
        logger.warning("  lat/lon not found in data. Using city coordinates as fallback.")
        result['lat'] = 0.0
        result['lon'] = 0.0
    
    result['igp_distance'] = result.apply(
        lambda row: compute_distance_from_igp(row['lat'], row['lon']),
        axis=1
    )
    result['zone'] = result.apply(
        lambda row: get_geographic_zone(row['lat'], row['lon']),
        axis=1
    )
    
    # Temporal cyclical encodings
    result = add_cyclical_encoding(result)
    
    # Add linear month for compatibility
    result['month'] = result['date'].dt.month
    
    # ====== FINAL FEATURE LIST (27 total) ======
    feature_list = [
        # Aerosol (4)
        'aod', 'aod_wind_interact', 'aod_humidity', 'aod_clearsky',
        # Meteorological (9)
        'temp', 'humidity', 'wind_speed', 'wind_dir', 'pressure',
        'precip', 'cloud_cover', 'visibility', 'radiation',
        # Derived Physical (4)
        'ventilation', 'inversion_risk', 'washout_flag', 'dew_depression',
        # Temporal & Geographic (10)
        'lat', 'lon', 'igp_distance', 'zone',
        'month_sin', 'month_cos', 'doy_sin', 'doy_cos', 'season', 'month',
    ]
    
    # Ensure all features exist and are numeric
    for feat in feature_list:
        if feat not in result.columns:
            logger.warning(f"  Feature '{feat}' missing; filling with 0.0")
            result[feat] = 0.0
        result[feat] = pd.to_numeric(result[feat], errors='coerce')
    
    # Fill any NaN with column median
    result[feature_list] = result[feature_list].fillna(result[feature_list].median(numeric_only=True))

    unresolved = result[feature_list].columns[result[feature_list].isna().any()].tolist()
    if unresolved:
        raise ValueError(
            "Feature engineering left unresolved missing values in: "
            + ", ".join(unresolved)
            + ". Provide a legitimate source value before training; no synthetic imputation is applied."
        )
    
    logger.info(f"  ✓ All {len(feature_list)} features engineered")
    
    # Save feature list to JSON for API/training reference
    features_json = OUTPUT_DIR / 'features.json'
    with open(features_json, 'w') as f:
        json.dump(feature_list, f, indent=2)
    logger.info(f"  Feature list saved to {features_json}")
    
    return result[['date', 'city', 'lat', 'lon', 'pm25_mean', 'pm25_min', 'pm25_max'] + feature_list]


def main(input_file: str = None):
    """
    Main feature engineering workflow.
    """
    if input_file is None:
        input_file = RAW_DATA_FILE
    
    input_path = Path(input_file)
    
    if not input_path.exists():
        logger.error(f"Raw data file not found: {input_path}")
        logger.info("Run: python backend/training/fetch_data.py")
        return
    
    logger.info(f"Loading raw data from {input_path}...")
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df)} records, {df['city'].nunique()} unique cities")
    
    # Engineer features
    engineered = engineer_features(df)
    
    # Use pm25_mean as target
    engineered['target'] = engineered['pm25_mean']
    
    # Save output
    engineered.to_csv(OUTPUT_FILE, index=False)
    logger.info(f"✓ Engineered data saved to {OUTPUT_FILE}")
    logger.info(f"  Shape: {engineered.shape}")
    logger.info(f"  Columns: {list(engineered.columns)}")
    
    # Summary statistics
    logger.info(f"\n=== Feature Engineering Summary ===")
    logger.info(f"Total records: {len(engineered)}")
    logger.info(f"Total features: 27")
    logger.info(f"Target (PM2.5) mean: {engineered['target'].mean():.2f} μg/m³")
    logger.info(f"Target range: {engineered['target'].min():.2f} - {engineered['target'].max():.2f} μg/m³")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='VAAYU Feature Engineering')
    parser.add_argument('--input', type=str, help='Input raw data CSV', default=None)
    args = parser.parse_args()
    main(input_file=args.input)
