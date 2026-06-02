# Advanced Parameter Optimization with K-Fold CV and Feature Engineering

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import KFold
import warnings

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(__file__))
from hilomot import Hilomot


def load_data():
    """Load the CSV data"""
    csv_path = r"\\v2c2.at\daten\Projects\P33F11\3_work\AP5000_Ersatzmodellierung\SAP_5400\10_Datenquellen_2WS_Modelle\10_Connection_Failure\10_Daten_aus_Detailsimulationen\20_Modell_Plug_Shear\steel\ps_05.csv"
    try:
        with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
            sample = f.read(4096)
        delimiter = ';' if ';' in sample else ','

        df = pd.read_csv(csv_path, sep=delimiter, header=None, engine='python')
        if df.shape[1] == 1:
            df = df[0].str.split(r'[;,]', expand=True)

        if df.shape[1] != 3:
            raise ValueError(f'Unexpected number of columns: {df.shape[1]}')

        df.columns = ['y', 'x1', 'x2']
        X = df[['x1', 'x2']].astype(float).values
        y = df['y'].astype(float).values
        return X, y
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return None, None


def add_features(X):
    """Create polynomial and interaction features"""
    x1, x2 = X[:, 0], X[:, 1]
    
    # Polynomial features
    x1_2 = x1 ** 2
    x2_2 = x2 ** 2
    x1_x2 = x1 * x2
    
    # Interaction with reciprocal
    eps = 1e-8
    x1_inv = 1.0 / (np.abs(x1) + eps)
    x2_inv = 1.0 / (np.abs(x2) + eps)
    
    # Normalized combinations
    r2 = x1**2 + x2**2
    r2_inv = 1.0 / (r2 + eps)
    
    return np.column_stack([x1, x2, x1_2, x2_2, x1_x2, x1_inv, x2_inv, r2, r2_inv])


def evaluate_model_cv(X, y, scaler_name, use_features, model_params, n_splits=5):
    """Evaluate model using K-Fold cross-validation"""
    # Apply feature engineering if enabled
    if use_features:
        X_transformed = add_features(X)
    else:
        X_transformed = X.copy()
    
    # Apply scaler
    scalers = {
        'standard': StandardScaler(),
        'minmax': MinMaxScaler(),
        'robust': RobustScaler(),
        'none': None
    }
    scaler = scalers[scaler_name]
    
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    mse_scores = []
    mae_scores = []
    
    try:
        for train_idx, val_idx in kfold.split(X_transformed):
            X_train, X_val = X_transformed[train_idx], X_transformed[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Scale if needed
            if scaler is not None:
                X_train = scaler.fit_transform(X_train)
                X_val = scaler.transform(X_val)
            
            # Train model
            model = Hilomot(**model_params)
            model.fit(X_train, y_train)
            
            # Evaluate
            y_pred = model.predict(X_val)
            mse = np.mean((y_val - y_pred) ** 2)
            mae = np.mean(np.abs(y_val - y_pred))
            
            mse_scores.append(mse)
            mae_scores.append(mae)
        
        return {
            'mean_mse': np.mean(mse_scores),
            'std_mse': np.std(mse_scores),
            'mean_mae': np.mean(mae_scores),
            'std_mae': np.std(mae_scores),
            'scaler': scaler_name,
            'features': use_features,
            'params': model_params
        }
    except Exception as e:
        return None


def main():
    X, y = load_data()
    if X is None:
        return
    
    print(f"Data loaded: shape={X.shape}")
    print(f"\nPhase 1: Testing different scalers and feature engineering...")
    print("="*80)
    
    # Test different configurations
    best_overall = None
    best_mse = float('inf')
    
    # Best parameters from previous grid search
    best_params = {
        'max_leafs': 15,
        'min_samples_per_leaf': 3,
        'smoothness': 1.0,
        'demanded_membership_value': 0.3,
        'oblique': True
    }
    
    scalers = ['standard', 'minmax', 'robust', 'none']
    features_options = [False, True]
    
    for scaler_name in scalers:
        for use_features in features_options:
            result = evaluate_model_cv(X, y, scaler_name, use_features, best_params, n_splits=5)
            if result is None:
                continue
            
            print(f"Scaler: {scaler_name:10} | Features: {str(use_features):5} | "
                  f"CV MSE: {result['mean_mse']:.6f} ± {result['std_mse']:.6f}")
            
            if result['mean_mse'] < best_mse:
                best_mse = result['mean_mse']
                best_overall = result
    
    print("\n" + "="*80)
    print("Phase 2: Local hyperparameter refinement around best parameters...")
    print("="*80)
    
    # Fine-grained search around best parameters
    refinement_params = {
        'max_leafs': [13, 14, 15, 16, 17],
        'min_samples_per_leaf': [2, 3, 4, 5],
        'smoothness': [0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
        'demanded_membership_value': [0.2, 0.25, 0.3, 0.35, 0.4],
        'oblique': [True]
    }
    
    best_refined = None
    best_refined_mse = float('inf')
    
    best_scaler = best_overall['scaler']
    best_features = best_overall['features']
    
    combo_count = 1
    for max_l in refinement_params['max_leafs']:
        for min_s in refinement_params['min_samples_per_leaf']:
            for smooth in refinement_params['smoothness']:
                for dem_mem in refinement_params['demanded_membership_value']:
                    params = {
                        'max_leafs': max_l,
                        'min_samples_per_leaf': min_s,
                        'smoothness': smooth,
                        'demanded_membership_value': dem_mem,
                        'oblique': True
                    }
                    
                    result = evaluate_model_cv(X, y, best_scaler, best_features, params, n_splits=5)
                    if result is None:
                        continue
                    
                    if combo_count % 25 == 0:
                        print(f"  Tested {combo_count} combinations...")
                    
                    if result['mean_mse'] < best_refined_mse:
                        best_refined_mse = result['mean_mse']
                        best_refined = result
                    
                    combo_count += 1
    
    print(f"\nTotal combinations tested: {combo_count}")
    
    print("\n" + "="*80)
    print("BEST CONFIGURATION FOUND:")
    print("="*80)
    print(f"CV MSE: {best_refined['mean_mse']:.6f} ± {best_refined['std_mse']:.6f}")
    print(f"CV MAE: {best_refined['mean_mae']:.6f} ± {best_refined['std_mae']:.6f}")
    print(f"Scaler: {best_refined['scaler']}")
    print(f"Features: {best_refined['features']}")
    print(f"\nParameters:")
    for k, v in best_refined['params'].items():
        print(f"  {k}: {v}")
    
    # Save best configuration
    with open('best_config_advanced.txt', 'w') as f:
        f.write("BEST ADVANCED CONFIGURATION:\n")
        f.write(f"CV MSE: {best_refined['mean_mse']:.6f} ± {best_refined['std_mse']:.6f}\n")
        f.write(f"CV MAE: {best_refined['mean_mae']:.6f} ± {best_refined['std_mae']:.6f}\n")
        f.write(f"Scaler: {best_refined['scaler']}\n")
        f.write(f"Features: {best_refined['features']}\n")
        f.write(f"\nParameters:\n")
        for k, v in best_refined['params'].items():
            f.write(f"  {k}: {v}\n")
    
    print("\nBest configuration saved to 'best_config_advanced.txt'")


if __name__ == "__main__":
    main()
