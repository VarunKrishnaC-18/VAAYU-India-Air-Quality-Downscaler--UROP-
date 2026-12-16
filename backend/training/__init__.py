"""
VAAYU Backend Training Pipeline

Modules:
- fetch_data.py: Fetch PM2.5 from OpenAQ and meteorological data from ERA5/Open-Meteo
- feature_engineering.py: Construct 27 engineered features (4 categories)
- train_models.py: Train XGBoost, LightGBM, Random Forest with temporal split
- generate_artifacts.py: Generate spatial GeoJSON and city predictions

Usage:
    python backend/training/fetch_data.py
    python backend/training/feature_engineering.py
    python backend/training/train_models.py
    python backend/training/generate_artifacts.py
"""

__version__ = '1.0.0'
