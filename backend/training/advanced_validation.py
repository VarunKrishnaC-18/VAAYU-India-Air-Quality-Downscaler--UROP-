"""
VAAYU Advanced Validation Pipeline.

Adds location-aware validation and compact hyperparameter search on top of the
existing training workflow:
- Group-aware cross-validation by city to reduce spatial leakage.
- Compact hyperparameter search for XGBoost, LightGBM, and Random Forest.
- Optional stacked ensemble evaluation on the temporal holdout split.

This script reuses the engineered training table produced by
backend/training/feature_engineering.py.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from train_models import (
    compute_metrics,
    load_features_list,
    prepare_features_target,
    temporal_train_test_split,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / 'vaayu_ml'
TRAINING_DATA_FILE = OUTPUT_DIR / 'training_data.csv'
ADVANCED_OUTPUT_FILE = OUTPUT_DIR / 'advanced_model_metrics.json'
SPATIAL_CV_FILE = OUTPUT_DIR / 'spatial_cv_metrics.json'


def build_candidate_grid() -> dict[str, list[dict]]:
    """Return a compact set of candidate hyperparameters for each model."""
    return {
        'XGBoost': [
            {
                'n_estimators': 350,
                'learning_rate': 0.05,
                'max_depth': 5,
                'subsample': 0.85,
                'colsample_bytree': 0.85,
                'reg_lambda': 1.0,
                'reg_alpha': 0.1,
            },
            {
                'n_estimators': 450,
                'learning_rate': 0.03,
                'max_depth': 6,
                'subsample': 0.80,
                'colsample_bytree': 0.80,
                'reg_lambda': 1.5,
                'reg_alpha': 0.2,
            },
        ],
        'LightGBM': [
            {
                'n_estimators': 500,
                'learning_rate': 0.04,
                'num_leaves': 31,
                'feature_fraction': 0.85,
                'bagging_fraction': 0.85,
                'min_data_in_leaf': 10,
            },
            {
                'n_estimators': 700,
                'learning_rate': 0.02,
                'num_leaves': 63,
                'feature_fraction': 0.80,
                'bagging_fraction': 0.80,
                'min_data_in_leaf': 5,
            },
        ],
        'RandomForest': [
            {
                'n_estimators': 300,
                'max_depth': 16,
                'min_samples_leaf': 4,
                'max_features': 0.70,
            },
            {
                'n_estimators': 500,
                'max_depth': 20,
                'min_samples_leaf': 2,
                'max_features': 0.80,
            },
        ],
    }


def make_model(model_name: str, params: dict) -> object:
    """Instantiate a model with the shared training defaults."""
    if model_name == 'XGBoost':
        return XGBRegressor(
            random_state=42,
            n_jobs=-1,
            eval_metric='rmse',
            **params,
        )
    if model_name == 'LightGBM':
        return LGBMRegressor(
            random_state=42,
            n_jobs=-1,
            verbose=-1,
            **params,
        )
    if model_name == 'RandomForest':
        return RandomForestRegressor(
            random_state=42,
            n_jobs=-1,
            **params,
        )
    raise ValueError(f'Unsupported model: {model_name}')


def inverse_regression_metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    """Return regression metrics after reversing the log1p target transform."""
    y_true = np.expm1(np.asarray(y_true_log))
    y_pred = np.expm1(np.asarray(y_pred_log))
    return {
        'r2': float(r2_score(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'mae': float(mean_absolute_error(y_true, y_pred)),
    }


def score_candidate_by_city_groups(
    X: pd.DataFrame,
    y_log: pd.Series,
    groups: pd.Series,
    model_name: str,
    params: dict,
    n_splits: int,
) -> dict:
    """Evaluate one parameter candidate with city-group cross-validation."""
    unique_groups = groups.nunique()
    effective_splits = min(n_splits, unique_groups)
    if effective_splits < 2:
        raise ValueError('Need at least two unique groups for spatial CV.')

    splitter = GroupKFold(n_splits=effective_splits)
    fold_metrics: list[dict[str, float]] = []

    for fold_id, (train_idx, valid_idx) in enumerate(splitter.split(X, y_log, groups), start=1):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X.iloc[train_idx])
        X_valid = scaler.transform(X.iloc[valid_idx])
        y_train = y_log.iloc[train_idx]
        y_valid = y_log.iloc[valid_idx]

        model = make_model(model_name, params)
        model.fit(X_train, y_train)
        fold_pred = model.predict(X_valid)
        metrics = inverse_regression_metrics(y_valid, fold_pred)
        metrics['fold'] = fold_id
        fold_metrics.append(metrics)

    summary = {
        'model': model_name,
        'params': params,
        'folds': fold_metrics,
        'mean_r2': float(np.mean([m['r2'] for m in fold_metrics])),
        'mean_rmse': float(np.mean([m['rmse'] for m in fold_metrics])),
        'mean_mae': float(np.mean([m['mae'] for m in fold_metrics])),
    }
    return summary


def tune_with_spatial_cv(
    X: pd.DataFrame,
    y_log: pd.Series,
    groups: pd.Series,
    n_splits: int,
) -> dict[str, dict]:
    """Select the best parameters for each model using city-group CV."""
    candidate_grid = build_candidate_grid()
    results: dict[str, dict] = {}

    for model_name, candidates in candidate_grid.items():
        logger.info('Evaluating %s candidates with spatial CV...', model_name)
        scored_candidates = []
        for candidate in candidates:
            summary = score_candidate_by_city_groups(
                X=X,
                y_log=y_log,
                groups=groups,
                model_name=model_name,
                params=candidate,
                n_splits=n_splits,
            )
            scored_candidates.append(summary)
            logger.info(
                '  %s params %s -> CV R² %.4f, RMSE %.2f, MAE %.2f',
                model_name,
                candidate,
                summary['mean_r2'],
                summary['mean_rmse'],
                summary['mean_mae'],
            )

        best_candidate = max(scored_candidates, key=lambda item: item['mean_r2'])
        results[model_name] = {
            'best_params': best_candidate['params'],
            'spatial_cv': best_candidate,
        }
        logger.info(
            '  Selected %s with spatial CV R² %.4f',
            model_name,
            best_candidate['mean_r2'],
        )

    return results


def fit_final_model(X_train: pd.DataFrame, y_train_log: pd.Series, model_name: str, params: dict) -> tuple[object, StandardScaler]:
    """Fit the final model on all temporal training data."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    model = make_model(model_name, params)
    model.fit(X_train_scaled, y_train_log)
    return model, scaler


def evaluate_model_on_temporal_holdout(
    model: object,
    scaler: StandardScaler,
    X_train: pd.DataFrame,
    y_train_log: pd.Series,
    X_test: pd.DataFrame,
    y_test_log: pd.Series,
    model_name: str,
) -> dict:
    """Compute train/test metrics for a fitted model."""
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    train_pred = model.predict(X_train_scaled)
    test_pred = model.predict(X_test_scaled)

    return {
        'train': compute_metrics(y_train_log, train_pred, model_name, 'Train'),
        'test': compute_metrics(y_test_log, test_pred, model_name, 'Test'),
    }


def fit_stacking_ensemble(X_train: pd.DataFrame, y_train_log: pd.Series, tuned_models: dict[str, dict]) -> StackingRegressor:
    """Fit a stacked ensemble built from the tuned base models."""
    estimators = []
    for model_name, tuned in tuned_models.items():
        estimator_name = model_name.lower()
        estimators.append((estimator_name, make_model(model_name, tuned['best_params'])))

    ensemble = StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(alpha=1.0),
        n_jobs=-1,
        passthrough=False,
        cv=3,
    )
    ensemble.fit(X_train, y_train_log)
    return ensemble


def main(test_size: float = 0.2, n_splits: int = 3, enable_stacking: bool = True) -> None:
    """Run compact spatial tuning, temporal refit, and optional stacking."""
    if not TRAINING_DATA_FILE.exists():
        logger.error('Training data not found: %s', TRAINING_DATA_FILE)
        logger.info('Run: python backend/training/feature_engineering.py')
        return

    logger.info('Loading training data from %s...', TRAINING_DATA_FILE)
    df = pd.read_csv(TRAINING_DATA_FILE)
    if 'city' not in df.columns:
        raise ValueError('The training table must include a city column for spatial CV.')

    features_list = load_features_list()
    train_df, test_df = temporal_train_test_split(df, test_size=test_size)
    X_train, y_train, y_train_log = prepare_features_target(train_df, features_list)
    X_test, y_test, y_test_log = prepare_features_target(test_df, features_list)
    groups = train_df['city'].astype(str)

    logger.info('Temporal split sizes: train=%d, test=%d', len(train_df), len(test_df))
    logger.info('Unique spatial groups in train split: %d', groups.nunique())

    tuning_results = tune_with_spatial_cv(X_train, y_train_log, groups, n_splits=n_splits)

    final_metrics: dict[str, dict] = {}
    fitted_models: dict[str, tuple[object, StandardScaler]] = {}

    for model_name, tuned in tuning_results.items():
        model, scaler = fit_final_model(X_train, y_train_log, model_name, tuned['best_params'])
        fitted_models[model_name] = (model, scaler)
        final_metrics[model_name] = evaluate_model_on_temporal_holdout(
            model=model,
            scaler=scaler,
            X_train=X_train,
            y_train_log=y_train_log,
            X_test=X_test,
            y_test_log=y_test_log,
            model_name=model_name,
        )

    if enable_stacking:
        logger.info('Training stacked ensemble on temporal train split...')
        stack_model = fit_stacking_ensemble(X_train, y_train_log, tuning_results)
        stack_train_pred = stack_model.predict(X_train)
        stack_test_pred = stack_model.predict(X_test)
        final_metrics['StackingEnsemble'] = {
            'train': compute_metrics(y_train_log, stack_train_pred, 'StackingEnsemble', 'Train'),
            'test': compute_metrics(y_test_log, stack_test_pred, 'StackingEnsemble', 'Test'),
        }
        joblib.dump(stack_model, OUTPUT_DIR / 'model_stacking.pkl')

    best_model_name = max(final_metrics.keys(), key=lambda name: final_metrics[name]['test']['r2'])
    logger.info('Best advanced model: %s', best_model_name)
    logger.info('  Advanced test R²: %.4f', final_metrics[best_model_name]['test']['r2'])
    logger.info('  Advanced test RMSE: %.2f μg/m³', final_metrics[best_model_name]['test']['rmse'])
    logger.info('  Advanced test MAE: %.2f μg/m³', final_metrics[best_model_name]['test']['mae'])

    advanced_output = {
        'best_model': best_model_name,
        'models': final_metrics,
        'dataset': {
            'train_size': len(train_df),
            'test_size': len(test_df),
            'n_features': len(features_list),
            'spatial_groups': groups.nunique(),
            'cv_folds': min(n_splits, groups.nunique()),
        },
        'spatial_tuning': tuning_results,
    }

    with open(ADVANCED_OUTPUT_FILE, 'w') as f:
        json.dump(advanced_output, f, indent=2)

    with open(SPATIAL_CV_FILE, 'w') as f:
        json.dump(tuning_results, f, indent=2)

    for model_name, (model, scaler) in fitted_models.items():
        joblib.dump(model, OUTPUT_DIR / f'{model_name.lower()}_advanced.pkl')
        if model_name == best_model_name:
            joblib.dump(model, OUTPUT_DIR / 'model_best_advanced.pkl')
            joblib.dump(scaler, OUTPUT_DIR / 'scaler_advanced.pkl')

    logger.info('Spatial CV summary saved to %s', SPATIAL_CV_FILE)
    logger.info('Advanced metrics saved to %s', ADVANCED_OUTPUT_FILE)
    logger.info('✓ Advanced validation complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='VAAYU Advanced Validation')
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--n-splits', type=int, default=3)
    parser.add_argument('--no-stacking', action='store_true')
    args = parser.parse_args()
    main(test_size=args.test_size, n_splits=args.n_splits, enable_stacking=not args.no_stacking)