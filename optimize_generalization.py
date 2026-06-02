# Optimization for generalization - avoiding overfitting
# Uses train/validation/test split to detect overfitting

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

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


def evaluate_generalization(X_train, y_train, X_val, y_val, X_test, y_test, params, use_features=False):
    """Evaluate model and detect overfitting"""
    try:
        model = Hilomot(**params)
        model.fit(X_train, y_train)
        
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)
        y_test_pred = model.predict(X_test)
        
        train_mse = np.mean((y_train - y_train_pred) ** 2)
        val_mse = np.mean((y_val - y_val_pred) ** 2)
        test_mse = np.mean((y_test - y_test_pred) ** 2)
        
        # Overfitting indicator: gap between train and validation
        overfit_gap = val_mse - train_mse
        
        # Count leaves
        def count_leaves(node):
            if node.is_leaf:
                return 1
            return count_leaves(node.left) + count_leaves(node.right)
        
        n_leaves = count_leaves(model.root)
        
        return {
            'train_mse': train_mse,
            'val_mse': val_mse,
            'test_mse': test_mse,
            'overfit_gap': overfit_gap,
            'n_leaves': n_leaves,
            'model': model,
            'params': params
        }
    except Exception as e:
        return None


def main():
    X, y = load_data()
    if X is None:
        return
    
    print(f"Data loaded: shape={X.shape}")
    
    # Split: Train(60%), Validation(20%), Test(20%)
    np.random.seed(42)
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)
    
    print(f"Train/Val/Test split: {len(X_train)}/{len(X_val)}/{len(X_test)}")
    print(f"Data ranges: X1=[{X[:, 0].min():.2f}, {X[:, 0].max():.2f}], "
          f"X2=[{X[:, 1].min():.2f}, {X[:, 1].max():.2f}], "
          f"y=[{y.min():.3f}, {y.max():.3f}]")
    
    print("\n" + "="*90)
    print("SEARCHING FOR PARAMETERS WITH GOOD GENERALIZATION (minimal overfitting)")
    print("="*90)
    
    # Conservative parameter search - focus on simpler models
    test_configurations = [
        # (max_leafs, min_samples, smoothness, demanded_membership)
        (5, 8, 1.0, 0.5),
        (6, 7, 1.0, 0.5),
        (7, 6, 1.0, 0.5),
        (8, 6, 1.0, 0.5),
        (9, 5, 1.0, 0.5),
        (10, 5, 1.0, 0.5),
        (6, 8, 0.8, 0.4),
        (7, 7, 0.8, 0.4),
        (8, 6, 0.8, 0.4),
        (5, 10, 1.0, 0.6),
        (6, 9, 1.0, 0.6),
        (7, 8, 1.0, 0.6),
        (8, 7, 1.0, 0.6),
        (9, 6, 1.0, 0.5),
        (10, 5, 0.9, 0.5),
        (4, 12, 1.0, 0.6),
        (5, 10, 1.0, 0.7),
        (6, 8, 1.0, 0.6),
        (7, 7, 1.0, 0.5),
        (8, 6, 0.9, 0.5),
    ]
    
    results = []
    best_generalization = None
    best_gap = float('inf')
    
    for i, (max_l, min_s, smooth, dem_mem) in enumerate(test_configurations):
        params = {
            'max_leafs': max_l,
            'min_samples_per_leaf': min_s,
            'smoothness': smooth,
            'demanded_membership_value': dem_mem,
            'oblique': True
        }
        
        result = evaluate_generalization(X_train, y_train, X_val, y_val, X_test, y_test, params)
        if result is None:
            continue
        
        results.append(result)
        
        print(f"Config {i+1:2d}: max_leafs={max_l:2d}, min_samp={min_s:2d}, smooth={smooth:.1f}, dem_mem={dem_mem:.1f} | "
              f"Train:{result['train_mse']:.6f} Val:{result['val_mse']:.6f} Test:{result['test_mse']:.6f} | "
              f"Gap:{result['overfit_gap']:+.6f} | Leaves:{result['n_leaves']:2d}")
        
        # Prefer small generalization gap (train-val distance)
        if result['overfit_gap'] < best_gap:
            best_gap = result['overfit_gap']
            best_generalization = result
    
    print("\n" + "="*90)
    print("TOP CANDIDATES BY GENERALIZATION (smallest train-val gap):")
    print("="*90)
    
    results_sorted = sorted(results, key=lambda x: abs(x['overfit_gap']))
    
    for i, result in enumerate(results_sorted[:5]):
        print(f"\n{i+1}. Train MSE: {result['train_mse']:.6f}, Val MSE: {result['val_mse']:.6f}, "
              f"Test MSE: {result['test_mse']:.6f}")
        print(f"   Overfitting Gap: {result['overfit_gap']:+.6f} (should be small)")
        print(f"   Number of leaves: {result['n_leaves']}")
        for k, v in result['params'].items():
            print(f"   {k}: {v}")
    
    print("\n" + "="*90)
    print("RECOMMENDED CONFIGURATION (best generalization):")
    print("="*90)
    
    if best_generalization:
        print(f"Train MSE: {best_generalization['train_mse']:.6f}")
        print(f"Val MSE:   {best_generalization['val_mse']:.6f}")
        print(f"Test MSE:  {best_generalization['test_mse']:.6f}")
        print(f"Overfitting Gap: {best_generalization['overfit_gap']:+.6f}")
        print(f"Number of leaves: {best_generalization['n_leaves']}")
        print(f"\nParameters:")
        for k, v in best_generalization['params'].items():
            print(f"  {k}: {v}")
        
        # Save recommendation
        with open('best_generalization_config.txt', 'w') as f:
            f.write("RECOMMENDED CONFIGURATION (Best Generalization)\n")
            f.write("="*60 + "\n")
            f.write(f"Train MSE: {best_generalization['train_mse']:.6f}\n")
            f.write(f"Val MSE:   {best_generalization['val_mse']:.6f}\n")
            f.write(f"Test MSE:  {best_generalization['test_mse']:.6f}\n")
            f.write(f"Overfitting Gap: {best_generalization['overfit_gap']:+.6f}\n")
            f.write(f"Number of leaves: {best_generalization['n_leaves']}\n")
            f.write(f"\nParameters:\n")
            for k, v in best_generalization['params'].items():
                f.write(f"  {k}: {v}\n")
        
        print("\nConfiguration saved to 'best_generalization_config.txt'")


if __name__ == "__main__":
    main()
