"""
LEGACY / NON-AUTHORITATIVE — VAAYU D3 DEPRECATION NOTICE
==========================================================

This module loads Kaggle-sourced CSV files (Dataset A and Dataset B) that were
used for legacy VAAYU model training prior to the D3 authoritative data pipeline.

THESE FILES ARE QUARANTINED AS NON-AUTHORITATIVE:
  - vaayu_ml/raw_kaggle/vaayu_kaggle_air_quality/INDIA_AQI_COMPLETE_20251126.csv
  - vaayu_ml/raw_kaggle/vaayu_kaggle_air_quality/aqi_india_38cols_knn_final.csv

Forensic audit (VAAYU D1–D1.6) identified the following disqualifying issues:
  - Unknown / unverifiable provenance for PM2.5 observations
  - PM2.5 values contain KNN-imputed entries
  - AOD proxy values are physically inconsistent with satellite retrieval physics
  - Station attribution is ambiguous and cannot be traced to CPCB/SPCB sources

The authoritative PM2.5 and meteorology datasets are located under:
  vaayu_ml/authoritative_data/

Do NOT use this module for any new model training, validation, or publication.
See: vaayu_ml/raw_kaggle/DEPRECATION_NOTICE.md
See: backend/training/data_pipeline/ for the D3 authoritative pipeline
"""

import warnings
warnings.warn(
    "import_kaggle.py is DEPRECATED and NON-AUTHORITATIVE (VAAYU D3). "
    "The Kaggle CSV datasets have been quarantined. "
    "Use vaayu_ml/authoritative_data/ for all training. "
    "See vaayu_ml/raw_kaggle/DEPRECATION_NOTICE.md for details.",
    DeprecationWarning,
    stacklevel=2,
)

from pathlib import Path
import pandas as pd
import numpy as np

# Try repo-root relative path first
ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / 'vaayu_ml' / 'raw_kaggle' / 'vaayu_kaggle_air_quality'
if not INPUT_DIR.exists():
    # fallback to backend/vaayu_ml (older relative layouts)
    INPUT_DIR = Path(__file__).resolve().parent.parent / 'vaayu_ml' / 'raw_kaggle' / 'vaayu_kaggle_air_quality'
OUTPUT_DIR = Path(__file__).resolve().parent / 'raw_data'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_GLOBS = list(INPUT_DIR.glob('*.csv'))
if not CSV_GLOBS:
    print(f"No CSV files found in {INPUT_DIR}")
    raise SystemExit(1)

# Columns we need (if missing, will be ignored)
need_cols = [
    'City','Latitude','Longitude','Datetime','PM2_5_ugm3',
    'Temp_2m_C','Humidity_Percent','Wind_Speed_10m_kmh',
    'Surface_Pressure_hPa','Pressure_MSL_hPa','Precipitation_mm',
    'Rain_mm','Cloud_Cover_Percent','Solar_Radiation_Wm2','AOD'
]

partial_aggs = []
for csv_path in CSV_GLOBS:
    print(f"Processing {csv_path}...")
    for chunk in pd.read_csv(csv_path, chunksize=200_000):
        # normalize columns to lowercase
        df = chunk.rename(columns=lambda c: c.strip().lower())
        # detect pm25 column (variants)
        pm25_col = None
        for cand in ['pm2_5_ugm3','pm2_5','pm25','pm25_ugm3']:
            if cand in df.columns:
                pm25_col = cand
                break
        if pm25_col is None:
            print(f"Skipping chunk without PM2.5 column in {csv_path}")
            continue
        # detect datetime column
        dt_col = None
        for cand in ['datetime','date','time']:
            if cand in df.columns:
                dt_col = cand
                break
        if dt_col is None:
            print(f"Skipping chunk without datetime column in {csv_path}")
            continue
        df = df.dropna(subset=['city', dt_col])
        df['date'] = pd.to_datetime(df[dt_col], errors='coerce').dt.date
        # pressure
        if 'surface_pressure_hpa' in df.columns:
            df['pressure'] = df['surface_pressure_hpa']
        elif 'pressure_msl_hpa' in df.columns:
            df['pressure'] = df['pressure_msl_hpa']
        else:
            df['pressure'] = np.nan
        # precipitation
        if 'precipitation_mm' in df.columns:
            df['precip'] = df['precipitation_mm'].fillna(0.0)
        elif 'rain_mm' in df.columns:
            df['precip'] = df['rain_mm'].fillna(0.0)
        else:
            df['precip'] = 0.0
        # radiation
        if 'solar_radiation_wm2' in df.columns:
            df['radiation'] = df['solar_radiation_wm2'].fillna(0.0)
        else:
            df['radiation'] = np.nan
        # visibility
        df['visibility'] = df.get('visibility', np.nan)
        # wind_speed
        if 'wind_speed_10m_kmh' in df.columns:
            df['wind_speed'] = df['wind_speed_10m_kmh']
        elif 'wind_speed' in df.columns:
            df['wind_speed'] = df['wind_speed']
        else:
            df['wind_speed'] = np.nan
        # humidity and temp
        df['temp'] = df.get('temp_2m_c', df.get('temp', np.nan))
        df['humidity'] = df.get('humidity_percent', df.get('humidity', np.nan))
        # lat/lon
        df['lat'] = df.get('latitude', df.get('lat', np.nan))
        df['lon'] = df.get('longitude', df.get('lon', np.nan))
        # aod
        df['aod'] = df.get('aod', np.nan)
        # aggregate by city+date
        agg = df.groupby(['city','date']).agg(
            pm25_mean = (pm25_col,'mean'),
            pm25_min = (pm25_col,'min'),
            pm25_max = (pm25_col,'max'),
            num_readings = (pm25_col,'count'),
            temp = ('temp','mean'),
            humidity = ('humidity','mean'),
            wind_speed = ('wind_speed','mean'),
            pressure = ('pressure','mean'),
            precip = ('precip','sum'),
            cloud_cover = ('cloud_cover_percent','mean') if 'cloud_cover_percent' in df.columns else ('cloud_cover_percent', 'mean'),
            visibility = ('visibility','mean'),
            radiation = ('radiation','sum'),
            aod = ('aod','mean'),
            lat = ('lat','first'),
            lon = ('lon','first')
        ).reset_index()
        partial_aggs.append(agg)

# concatenate partial aggregates and re-aggregate in case of duplicates across files
if not partial_aggs:
    print('No aggregated data produced')
    raise SystemExit(1)
all_aggs = pd.concat(partial_aggs, ignore_index=True)
# combine duplicates
final = all_aggs.groupby(['city','date']).agg(
    pm25_mean=('pm25_mean','mean'),
    pm25_min=('pm25_min','min'),
    pm25_max=('pm25_max','max'),
    num_readings=('num_readings','sum'),
    temp=('temp','mean'),
    humidity=('humidity','mean'),
    wind_speed=('wind_speed','mean'),
    pressure=('pressure','mean'),
    precip=('precip','sum'),
    cloud_cover=('cloud_cover','mean'),
    visibility=('visibility','mean'),
    radiation=('radiation','sum'),
    aod=('aod','mean'),
    lat=('lat','first'),
    lon=('lon','first')
).reset_index()

# save pm25_df and era5_df like shapes
pm25_df = final[['city','date','pm25_mean','pm25_min','pm25_max','num_readings']]
era5_df = final[['date','city','temp','humidity','wind_speed','pressure','precip','cloud_cover','visibility','radiation','lat','lon']]

# Save to raw_data/raw_data.csv expected by feature_engineering
out_file = OUTPUT_DIR / 'raw_data.csv'
merged = pd.merge(pm25_df, era5_df, on=['date','city'], how='inner')
merged.to_csv(out_file, index=False)
print(f"Saved merged raw_data to {out_file} with {len(merged)} rows")
