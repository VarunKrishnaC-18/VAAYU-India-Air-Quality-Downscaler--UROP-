"""
VAAYU Training Pipeline - Model Explainability Module

Computes SHAP (SHapley Additive exPlanations) values for model interpretability.
Generates feature importance rankings used by the API and frontend.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import shap

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / 'vaayu_ml'
TRAINING_DATA_FILE = OUTPUT_DIR / 'training_data.csv'


def compute_shap_values(model, X_test, features_list: list, n_samples: int = 500):
    """
    Compute SHAP values for the best model.
    
    Args:
        model: Trained model (XGBoost, LightGBM, or RF)
        X_test: Test feature matrix (scaled)
        features_list: List of feature names
        n_samples: Number of samples for SHAP computation (for speed)
    
    Returns:
        shap_values, expected_value
    """
    logger.info(f"Computing SHAP values for {len(X_test)} test samples (using {n_samples} for explainer)...")
    
    # Limit samples for faster computation
    X_sample = X_test.iloc[:min(n_samples, len(X_test))].values
    
    # Create SHAP explainer (type depends on model)
    try:
        if hasattr(model, 'predict') and hasattr(model, 'booster'):
            # XGBoost
            explainer = shap.TreeExplainer(model)
        elif hasattr(model, 'predict') and hasattr(model, '_Booster'):
            # LightGBM
            explainer = shap.TreeExplainer(model)
        else:
            # Fallback: Random Forest or other
            explainer = shap.TreeExplainer(model)
        
        # Compute SHAP values
        shap_values = explainer.shap_values(X_sample)
        expected_value = explainer.expected_value
        
        logger.info(f"  ✓ SHAP computation complete")
        
        return shap_values, expected_value, explainer
        
    except Exception as e:
        logger.error(f"Error computing SHAP: {e}")
        return None, None, None


def compute_feature_importance(shap_values, expected_value, features_list: list, 
                               X_test, top_n: int = 15) -> dict:
    """
    Compute feature importance from SHAP values.
    Returns top features by mean absolute SHAP value.
    """
    if shap_values is None:
        logger.warning("SHAP values not available")
        return {}
    
    # Handle SHAP output (may be array or list)
    if isinstance(shap_values, list):
        shap_vals = shap_values[0] if len(shap_values) > 0 else shap_values
    else:
        shap_vals = shap_values
    
    # Compute mean absolute SHAP per feature
    feature_importance = np.abs(shap_vals).mean(axis=0)
    
    # Sort and get top features
    sorted_idx = np.argsort(feature_importance)[::-1]
    
    importance_dict = {}
    cumulative_importance = 0.0
    
    for rank, idx in enumerate(sorted_idx[:top_n]):
        feat_name = features_list[idx]
        feat_importance = float(feature_importance[idx])
        cumulative_importance += feat_importance
        
        # Get feature statistics
        feat_values = X_test.iloc[:, idx].values if hasattr(X_test, 'iloc') else X_test[:, idx]
        
        importance_dict[feat_name] = {
            'rank': rank + 1,
            'importance': feat_importance,
            'cumulative': cumulative_importance,
            'mean_value': float(np.mean(feat_values)),
            'std_value': float(np.std(feat_values)),
            'min_value': float(np.min(feat_values)),
            'max_value': float(np.max(feat_values)),
        }
    
    logger.info(f"  Top 5 features by importance:")
    for i, (feat, stats) in enumerate(list(importance_dict.items())[:5]):
        logger.info(f"    {i+1}. {feat}: {stats['importance']:.4f}")
    
    return importance_dict


def generate_shap_summary(model, scaler, X_test, y_test, features_list: list):
    """
    Generate comprehensive SHAP analysis summary.
    """
    logger.info("=== SHAP Explainability Analysis ===\n")
    
    # Scale test data
    X_test_scaled = scaler.transform(X_test)
    
    # Compute SHAP values
    shap_vals, expected_val, explainer = compute_shap_values(
        model, 
        pd.DataFrame(X_test_scaled, columns=features_list),
        features_list
    )
    
    if shap_vals is None:
        logger.error("SHAP computation failed")
        return None
    
    # Compute feature importance
    importance_dict = compute_feature_importance(
        shap_vals,
        expected_val,
        features_list,
        pd.DataFrame(X_test_scaled, columns=features_list),
        top_n=15
    )
    
    # Summary statistics
    summary = {
        'model_type': type(model).__name__,
        'expected_value': float(expected_val) if hasattr(expected_val, '__iter__') and len(expected_val) > 0 else float(expected_val),
        'n_samples': len(X_test),
        'n_features': len(features_list),
        'feature_importance': importance_dict,
    }
    
    return summary


def main(model_name: str = 'best'):
    """
    Main SHAP explainability workflow.
    """
    # Load model, scaler, and training data
    if model_name in {'best', 'advanced'}:
        model_path = OUTPUT_DIR / 'model_best_advanced.pkl'
        scaler_path = OUTPUT_DIR / 'scaler_advanced.pkl'
    else:
        model_path = OUTPUT_DIR / f'model_{model_name}.pkl'
        scaler_path = OUTPUT_DIR / 'scaler.pkl'
    
    if not model_path.exists() or not scaler_path.exists():
        logger.error(f"Model or scaler not found")
        logger.info("Run: python backend/training/train_models.py first")
        return
    
    logger.info(f"Loading model from {model_path}...")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    # Load feature list
    features_json = OUTPUT_DIR / 'features.json'
    if features_json.exists():
        with open(features_json, 'r') as f:
            features_list = json.load(f)
    else:
        logger.error("Features list not found")
        return
    
    # Load training data to get test set
    if not TRAINING_DATA_FILE.exists():
        logger.error(f"Training data not found: {TRAINING_DATA_FILE}")
        return
    
    df = pd.read_csv(TRAINING_DATA_FILE)
    df = df.sort_values('date').reset_index(drop=True)
    
    # Split on time (same as training)
    split_idx = int(len(df) * 0.8)
    test_df = df.iloc[split_idx:]
    
    X_test = test_df[features_list]
    X_test_scaled = scaler.transform(X_test)
    X_test_df = pd.DataFrame(X_test_scaled, columns=features_list)
    
    # Generate SHAP analysis
    summary = generate_shap_summary(model, scaler, X_test, test_df['target'], features_list)
    
    if summary:
        # Save to JSON
        output_file = OUTPUT_DIR / 'feature_importance.json'
        with open(output_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"\n✓ SHAP analysis saved to {output_file}")
        logger.info(f"\nTop Features:")
        for feat, stats in list(summary['feature_importance'].items())[:10]:
            print(f"  {stats['rank']:2d}. {feat:25s} → {stats['importance']:.4f}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='VAAYU SHAP Explainability')
    parser.add_argument('--model', type=str, default='best', help='Model name (best, advanced, xgboost, lgb, rf)')
    args = parser.parse_args()
    main(model_name=args.model)
