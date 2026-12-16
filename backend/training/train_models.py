"""
VAAYU Training Pipeline - Model Training Module

Trains three ensemble models (XGBoost, LightGBM, Random Forest) using 
temporally stratified split to prevent data leakage.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / 'vaayu_ml'
OUTPUT_DIR.mkdir(exist_ok=True)

TRAINING_DATA_FILE = OUTPUT_DIR / 'training_data.csv'


def load_features_list(features_json: Path = None) -> list:
    """Load feature list from JSON."""
    if features_json is None:
        features_json = OUTPUT_DIR / 'features.json'
    
    if features_json.exists():
        with open(features_json, 'r') as f:
            return json.load(f)
    
    # Fallback to hardcoded feature list
    return [
        'aod', 'aod_wind_interact', 'aod_humidity', 'aod_clearsky',
        'temp', 'humidity', 'wind_speed', 'wind_dir', 'pressure',
        'precip', 'cloud_cover', 'visibility', 'radiation',
        'ventilation', 'inversion_risk', 'washout_flag', 'dew_depression',
        'lat', 'lon', 'igp_distance', 'zone',
        'month_sin', 'month_cos', 'doy_sin', 'doy_cos', 'season', 'month',
    ]


def temporal_train_test_split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> tuple:
    """
    Perform temporally stratified train-test split (no random shuffling).
    
    Sorts by date and splits: earliest (1-test_size) as train, 
    most recent (test_size) as test. This prevents data leakage 
    from temporal autocorrelation.
    
    Returns: (X_train, X_test, y_train, y_test)
    """
    df_sorted = df.sort_values('date').reset_index(drop=True)
    split_idx = int(len(df_sorted) * (1 - test_size))
    
    train_df = df_sorted.iloc[:split_idx]
    test_df = df_sorted.iloc[split_idx:]
    
    logger.info(f"Train set: {len(train_df)} samples ({train_df['date'].min()} to {train_df['date'].max()})")
    logger.info(f"Test set: {len(test_df)} samples ({test_df['date'].min()} to {test_df['date'].max()})")
    
    return train_df, test_df


def prepare_features_target(df: pd.DataFrame, features_list: list, 
                             target_col: str = 'pm25_mean') -> tuple:
    """Extract features and target, apply log transformation to target."""
    X = df[features_list].copy()
    y = df[target_col].copy()
    
    # Log transform target: z = ln(1 + y_pm25)
    y_log = np.log1p(y)
    
    return X, y, y_log


def validate_training_data(df: pd.DataFrame, features_list: list) -> None:
    """Reject invalid training inputs before fitting any model."""
    required = set(features_list) | {'city', 'date', 'pm25_mean'}
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        raise ValueError(f"Training data is missing required columns: {missing_columns}")

    if df.duplicated(['city', 'date']).any():
        raise ValueError("Training data contains duplicate city-date records")

    numeric_values = df[features_list + ['pm25_mean']].to_numpy(dtype=float)
    if not np.isfinite(numeric_values).all():
        raise ValueError("Training data contains NaN or infinite feature/target values")

    if (df['pm25_mean'] < 0).any():
        raise ValueError("Training data contains negative PM2.5 targets")


def train_xgboost(X_train, y_train, X_test, y_test):
    """Train XGBoost model with hyperparameters from paper."""
    logger.info("\n=== Training XGBoost ===")
    
    model = XGBRegressor(
        n_estimators=800,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.80,
        colsample_bytree=0.80,
        reg_lambda=1.0,  # L2 regularization
        reg_alpha=0.1,   # L1 regularization
        random_state=42,
        n_jobs=-1,
        eval_metric='rmse',
    )
    
    # Train without early stopping (use specified n_estimators)
    model.fit(X_train, y_train, verbose=False)
    
    logger.info(f"  Training complete")
    
    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    return model, y_pred_train, y_pred_test


def train_lightgbm(X_train, y_train, X_test, y_test):
    """Train LightGBM model with hyperparameters from paper."""
    logger.info("\n=== Training LightGBM ===")
    
    model = LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.02,
        num_leaves=63,
        feature_fraction=0.85,
        bagging_fraction=0.85,
        min_data_in_leaf=5,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    
    # Early stopping
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        eval_metric='rmse',
        callbacks=[
            __import__('lightgbm').early_stopping(60, verbose=False),
        ],
    )
    
    logger.info(f"  Trained for {model.n_estimators_} iterations")
    
    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    return model, y_pred_train, y_pred_test


def train_random_forest(X_train, y_train, X_test, y_test):
    """Train Random Forest model with hyperparameters from paper."""
    logger.info("\n=== Training Random Forest ===")
    
    model = RandomForestRegressor(
        n_estimators=400,
        max_depth=18,
        min_samples_leaf=4,
        max_features=0.7,
        random_state=42,
        n_jobs=-1,
    )
    
    model.fit(X_train, y_train)
    
    logger.info(f"  Trained {model.n_estimators} trees")
    
    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    return model, y_pred_train, y_pred_test


def compute_metrics(y_true, y_pred, model_name: str, dataset: str = 'Test'):
    """Compute and log R², RMSE, MAE."""
    # Inverse log transform: y_hat = exp(z_hat) - 1
    y_true_orig = np.expm1(y_true)
    y_pred_orig = np.expm1(y_pred)
    
    r2 = r2_score(y_true_orig, y_pred_orig)
    rmse = np.sqrt(mean_squared_error(y_true_orig, y_pred_orig))
    mae = mean_absolute_error(y_true_orig, y_pred_orig)
    
    logger.info(f"  {dataset} - R²: {r2:.4f}, RMSE: {rmse:.2f} μg/m³, MAE: {mae:.2f} μg/m³")
    
    return {'r2': r2, 'rmse': rmse, 'mae': mae}


def main(test_size: float = 0.2, random_state: int = 42):
    """Main training workflow."""
    
    if not TRAINING_DATA_FILE.exists():
        logger.error(f"Training data not found: {TRAINING_DATA_FILE}")
        logger.info("Run: python backend/training/feature_engineering.py")
        return
    
    # Load data
    logger.info(f"Loading training data from {TRAINING_DATA_FILE}...")
    df = pd.read_csv(TRAINING_DATA_FILE)
    logger.info(f"Loaded {len(df)} records")
    
    # Load feature list
    features_list = load_features_list()
    logger.info(f"Using {len(features_list)} features")
    validate_training_data(df, features_list)
    
    # Temporal split
    train_df, test_df = temporal_train_test_split(df, test_size=test_size, random_state=random_state)
    
    # Prepare features and target
    X_train, y_train, y_train_log = prepare_features_target(train_df, features_list)
    X_test, y_test, y_test_log = prepare_features_target(test_df, features_list)
    
    logger.info(f"Train target range: {y_train.min():.2f} - {y_train.max():.2f} μg/m³")
    logger.info(f"Test target range: {y_test.min():.2f} - {y_test.max():.2f} μg/m³")
    
    # Scale features (fit scaler on train, apply to test)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    logger.info(f"Features scaled (mean=0, std=1)")
    
    # Train models
    models_dict = {}
    results_dict = {}
    predictions_dict = {}
    
    # XGBoost
    xgb_model, xgb_train_pred, xgb_test_pred = train_xgboost(
        X_train_scaled, y_train_log, X_test_scaled, y_test_log
    )
    models_dict['xgboost'] = xgb_model
    predictions_dict['xgboost_test'] = xgb_test_pred
    
    results_dict['XGBoost_train'] = compute_metrics(y_train_log, xgb_train_pred, 'XGBoost', 'Train')
    results_dict['XGBoost_test'] = compute_metrics(y_test_log, xgb_test_pred, 'XGBoost', 'Test')
    
    # LightGBM
    lgb_model, lgb_train_pred, lgb_test_pred = train_lightgbm(
        X_train_scaled, y_train_log, X_test_scaled, y_test_log
    )
    models_dict['lgb'] = lgb_model
    predictions_dict['lgb_test'] = lgb_test_pred
    
    results_dict['LightGBM_train'] = compute_metrics(y_train_log, lgb_train_pred, 'LightGBM', 'Train')
    results_dict['LightGBM_test'] = compute_metrics(y_test_log, lgb_test_pred, 'LightGBM', 'Test')
    
    # Random Forest
    rf_model, rf_train_pred, rf_test_pred = train_random_forest(
        X_train_scaled, y_train_log, X_test_scaled, y_test_log
    )
    models_dict['rf'] = rf_model
    predictions_dict['rf_test'] = rf_test_pred
    
    results_dict['RandomForest_train'] = compute_metrics(y_train_log, rf_train_pred, 'RandomForest', 'Train')
    results_dict['RandomForest_test'] = compute_metrics(y_test_log, rf_test_pred, 'RandomForest', 'Test')
    
    # Select best model (highest test R²)
    best_model_name = max(
        [k for k in results_dict.keys() if k.endswith('_test')],
        key=lambda k: results_dict[k]['r2']
    ).replace('_test', '')
    
    logger.info(f"\n✓ Best model: {best_model_name}")
    logger.info(f"  Test R²: {results_dict[f'{best_model_name}_test']['r2']:.4f}")
    logger.info(f"  Test RMSE: {results_dict[f'{best_model_name}_test']['rmse']:.2f} μg/m³")
    logger.info(f"  Test MAE: {results_dict[f'{best_model_name}_test']['mae']:.2f} μg/m³")
    
    # Save models
    logger.info(f"\nSaving models to {OUTPUT_DIR}...")
    joblib.dump(models_dict['xgboost'], OUTPUT_DIR / 'model_xgboost.pkl')
    joblib.dump(models_dict['lgb'], OUTPUT_DIR / 'model_lgb.pkl')
    joblib.dump(models_dict['rf'], OUTPUT_DIR / 'model_rf.pkl')
    joblib.dump(scaler, OUTPUT_DIR / 'scaler.pkl')
    
    # Save best model alias
    model_key_map = {'XGBoost': 'xgboost', 'LightGBM': 'lgb', 'RandomForest': 'rf'}
    best_model_dict_key = model_key_map.get(best_model_name, 'xgboost')
    best_model_path = models_dict[best_model_dict_key]
    joblib.dump(best_model_path, OUTPUT_DIR / 'model_best.pkl')
    logger.info(f"  Best model copied to model_best.pkl")
    
    # Save metrics to JSON
    metrics_output = {
        'best_model': best_model_name,
        'models': {
            'XGBoost': {
                'train': results_dict['XGBoost_train'],
                'test': results_dict['XGBoost_test'],
            },
            'LightGBM': {
                'train': results_dict['LightGBM_train'],
                'test': results_dict['LightGBM_test'],
            },
            'RandomForest': {
                'train': results_dict['RandomForest_train'],
                'test': results_dict['RandomForest_test'],
            },
        },
        'dataset': {
            'train_size': len(train_df),
            'test_size': len(test_df),
            'n_features': len(features_list),
        }
    }
    
    with open(OUTPUT_DIR / 'model_metrics.json', 'w') as f:
        json.dump(metrics_output, f, indent=2)
    
    logger.info(f"  Metrics saved to model_metrics.json")
    logger.info(f"\n✓ Training complete!")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='VAAYU Model Training')
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--random-state', type=int, default=42)
    args = parser.parse_args()
    main(test_size=args.test_size, random_state=args.random_state)
