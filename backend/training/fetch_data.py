"""
LEGACY / NON-AUTHORITATIVE — VAAYU D3 DEPRECATION NOTICE
==========================================================

This module was the original VAAYU data fetcher. It has been superseded by the
D3 authoritative data pipeline located at:
  backend/training/data_pipeline/

CRITICAL ISSUE — OpenAQ API v2 is RETIRED:
  This module uses OpenAQ API v2 endpoints (api.openaq.org/v2/...).
  OpenAQ v2 was permanently retired on January 31, 2025.
  All v2 API calls in this module will return HTTP 404 / connection errors.
  DO NOT attempt to run this fetcher for new data.

The D3 authoritative pipeline uses OpenAQ API v3 (api.openaq.org/v3/)
and the OpenAQ AWS S3 public archive (s3://openaq-data-archive/).

Do NOT use this module for any new model training, validation, or publication.
See: vaayu_ml/raw_kaggle/DEPRECATION_NOTICE.md
See: backend/training/data_pipeline/ for the D3 authoritative pipeline
"""

import warnings
warnings.warn(
    "fetch_data.py is DEPRECATED and NON-AUTHORITATIVE (VAAYU D3). "
    "This module uses OpenAQ API v2 which was retired January 31, 2025. "
    "Use backend.training.data_pipeline for all new data acquisition. "
    "See vaayu_ml/raw_kaggle/DEPRECATION_NOTICE.md for details.",
    DeprecationWarning,
    stacklevel=2,
)

import json
import os
from datetime import datetime, timedelta
from pathlib import Path
import argparse
import logging

import pandas as pd
import numpy as np
import requests

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Indian cities to monitor (lat, lon)
CITIES = {
    'Delhi': (28.6139, 77.2090),
    'Kanpur': (26.4499, 80.3319),
    'Patna': (25.5941, 85.1376),
    'Lucknow': (26.8467, 80.9462),
    'Mumbai': (19.0760, 72.8777),
    'Pune': (18.5204, 73.8567),
    'Bangalore': (12.9716, 77.5946),
    'Kochi': (9.9312, 76.2673),
    'Guwahati': (26.1445, 91.7362),
    'Chennai': (13.0827, 80.2707),
    'Hyderabad': (17.3850, 78.4867),
    'Jaipur': (26.9124, 75.7873),
    'Indore': (22.7196, 75.8577),
    'Varanasi': (25.3200, 82.9789),
    'Ahmedabad': (23.0225, 72.5714),
    'Kolkata': (22.5726, 88.3639),
    'Nagpur': (21.1458, 79.0882),
    'Pune': (18.5204, 73.8567),
    'Visakhapatnam': (17.6869, 83.2185),
    'Agra': (27.1767, 78.0081),
    'Meerut': (28.9845, 77.7064),
    'Noida': (28.5355, 77.3910),
    'Gurugram': (28.4595, 77.0266),
    'Surat': (21.1702, 72.8311),
    'Thane': (19.2183, 72.9781),
}

OUTPUT_DIR = Path(__file__).resolve().parent / 'raw_data'
OUTPUT_DIR.mkdir(exist_ok=True)


def fetch_openaq_pm25(city_name: str, lat: float, lon: float, 
                       start_date: str, end_date: str, max_results: int = 10000) -> pd.DataFrame:
    """
    Fetch PM2.5 data from OpenAQ API for a given city and date range.
    
    Args:
        city_name: City name (for filtering)
        lat, lon: Coordinates (as fallback filter)
        start_date: YYYY-MM-DD
        end_date: YYYY-MM-DD
        max_results: Max number of records to fetch
    
    Returns:
        DataFrame with columns: [date, pm25_mean, pm25_min, pm25_max, num_readings]
    """
    # Use the OpenAQ measurements endpoint to fetch historical PM2.5 records
    url = "https://api.openaq.org/v2/measurements"
    limit = 100  # page size
    page = 1
    records = []

    params_base = {
        'city': city_name,
        'parameter': 'pm25',
        'date_from': start_date,
        'date_to': end_date,
        'limit': limit,
        'page': page,
        'order_by': 'date',
        'sort': 'asc',
    }

    try:
        logger.info(f"Fetching OpenAQ historical measurements for {city_name} ({start_date} to {end_date})...")
        while True:
            params = params_base.copy()
            params['page'] = page
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            results = data.get('results', [])
            if not results:
                break

            for meas in results:
                # measurement date may be nested
                dt = None
                if isinstance(meas.get('date'), dict):
                    dt = meas['date'].get('utc') or meas['date'].get('local')
                else:
                    dt = meas.get('date')

                try:
                    date_val = pd.to_datetime(dt).date()
                except Exception:
                    continue

                records.append({
                    'city': city_name,
                    'date': date_val,
                    'pm25_value': meas.get('value'),
                    'unit': meas.get('unit'),
                })

            meta = data.get('meta', {})
            found = meta.get('found', None)
            if found is None:
                # fallback: stop if fewer than page size
                if len(results) < limit:
                    break
            else:
                # compute if there are more pages
                if page * limit >= found:
                    break

            page += 1

        if not records:
            logger.warning(f"No historical PM2.5 data found for {city_name}")
            return pd.DataFrame()

        df = pd.DataFrame(records)
        # Aggregate daily
        daily_agg = df.groupby('date')['pm25_value'].agg(['mean', 'min', 'max', 'count']).reset_index()
        daily_agg.columns = ['date', 'pm25_mean', 'pm25_min', 'pm25_max', 'num_readings']
        daily_agg['city'] = city_name

        logger.info(f"  → Fetched {len(daily_agg)} days of data for {city_name} (records: {len(df)})")
        return daily_agg

    except Exception as e:
        logger.error(f"Error fetching OpenAQ data for {city_name}: {e}")
        return pd.DataFrame()


def fetch_era5_meteorology(lat: float, lon: float, 
                            start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch ERA5 meteorological data from Open-Meteo API.
    
    Args:
        lat, lon: Coordinates
        start_date: YYYY-MM-DD
        end_date: YYYY-MM-DD
    
    Returns:
        DataFrame with columns: [date, temp, humidity, wind_speed, pressure, precip, 
                                  cloud_cover, visibility, radiation]
    """
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        'latitude': lat,
        'longitude': lon,
        'start_date': start_date,
        'end_date': end_date,
        'daily': 'temperature_2m_mean,relative_humidity_2m_mean,windspeed_10m_mean,'
                 'surface_pressure,precipitation_sum,cloudcover_mean,visibility,shortwave_radiation_sum',
        'temperature_unit': 'celsius',
        'windspeed_unit': 'kmh',
        'timezone': 'UTC',
    }
    
    try:
        logger.info(f"Fetching ERA5 data for lat={lat}, lon={lon}...")
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        daily_data = data.get('daily', {})
        df = pd.DataFrame({
            'date': pd.to_datetime(daily_data['time']),
            'temp': daily_data['temperature_2m_mean'],
            'humidity': daily_data['relative_humidity_2m_mean'],
            'wind_speed': daily_data['windspeed_10m_mean'],
            'pressure': daily_data['surface_pressure'],
            'precip': daily_data['precipitation_sum'],
            'cloud_cover': daily_data['cloudcover_mean'],
            'visibility': daily_data['visibility'],
            'radiation': daily_data['shortwave_radiation_sum'],
        })
        
        logger.info(f"  → Fetched {len(df)} days of ERA5 data")
        return df
        
    except Exception as e:
        logger.error(f"Error fetching ERA5 data: {e}")
        return pd.DataFrame()


def merge_and_filter(pm25_df: pd.DataFrame, era5_df: pd.DataFrame, 
                      min_readings: int = 4) -> pd.DataFrame:
    """
    Merge PM2.5 and ERA5 data, apply quality filters.
    
    Args:
        pm25_df: OpenAQ PM2.5 data
        era5_df: ERA5 meteorological data
        min_readings: Minimum hourly readings per day to keep
    
    Returns:
        Merged and filtered DataFrame
    """
    if pm25_df.empty or era5_df.empty:
        logger.warning("One or both DataFrames are empty. Returning empty result.")
        return pd.DataFrame()
    
    # Merge on date and city to avoid cross-city mixing
    merged = pd.merge(pm25_df, era5_df, on=['date','city'], how='inner')
    
    # Filter: at least min_readings per day
    merged = merged[merged['num_readings'] >= min_readings].copy()
    
    # Filter: PM2.5 in plausible range [0, 1000] μg/m³
    merged = merged[(merged['pm25_mean'] >= 0) & (merged['pm25_mean'] <= 1000)].copy()
    
    # Remove NaN values
    merged = merged.dropna()
    
    logger.info(f"After quality filtering: {len(merged)} records")
    return merged


def main(start_date: str = None, end_date: str = None, dry_run: bool = False):
    """
    Main data fetch workflow.
    """
    # Default to recent 90 days
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')
    if start_date is None:
        start_dt = datetime.strptime(end_date, '%Y-%m-%d') - timedelta(days=90)
        start_date = start_dt.strftime('%Y-%m-%d')
    
    logger.info(f"Fetching data from {start_date} to {end_date} for {len(CITIES)} cities")
    
    all_pm25 = []
    all_era5 = []
    
    # Fetch data for each city
    for city_name, (lat, lon) in CITIES.items():
        pm25_data = fetch_openaq_pm25(city_name, lat, lon, start_date, end_date)
        era5_data = fetch_era5_meteorology(lat, lon, start_date, end_date)
        
        if not pm25_data.empty and not era5_data.empty:
            all_pm25.append(pm25_data)
            era5_data['city'] = city_name
            era5_data['lat'] = lat
            era5_data['lon'] = lon
            all_era5.append(era5_data)
    
    if not all_pm25 or not all_era5:
        logger.error("Failed to fetch data for any city")
        return
    
    pm25_combined = pd.concat(all_pm25, ignore_index=True)
    era5_combined = pd.concat(all_era5, ignore_index=True)
    
    logger.info(f"Total PM2.5 records: {len(pm25_combined)}")
    logger.info(f"Total ERA5 records: {len(era5_combined)}")
    
    # Merge and filter
    merged = merge_and_filter(pm25_combined, era5_combined)
    
    if merged.empty:
        logger.error("No data remains after filtering")
        return
    
    # Save to CSV
    output_file = OUTPUT_DIR / 'raw_data.csv'
    if not dry_run:
        merged.to_csv(output_file, index=False)
        logger.info(f"Raw data saved to {output_file}")
    else:
        logger.info(f"[DRY RUN] Would save {len(merged)} records to {output_file}")
    
    # Summary statistics
    logger.info(f"\n=== Data Summary ===")
    logger.info(f"Cities with data: {merged['city'].nunique()}")
    logger.info(f"PM2.5 Mean: {merged['pm25_mean'].mean():.2f} μg/m³")
    logger.info(f"PM2.5 Range: {merged['pm25_mean'].min():.2f} - {merged['pm25_mean'].max():.2f} μg/m³")
    logger.info(f"Temperature Range: {merged['temp'].min():.2f} - {merged['temp'].max():.2f} °C")
    logger.info(f"Humidity Range: {merged['humidity'].min():.2f} - {merged['humidity'].max():.2f} %")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fetch VAAYU training data from OpenAQ & ERA5')
    parser.add_argument('--start-date', type=str, help='Start date (YYYY-MM-DD)', default=None)
    parser.add_argument('--end-date', type=str, help='End date (YYYY-MM-DD)', default=None)
    parser.add_argument('--dry-run', action='store_true', help='Simulate without saving')
    
    args = parser.parse_args()
    main(start_date=args.start_date, end_date=args.end_date, dry_run=args.dry_run)
