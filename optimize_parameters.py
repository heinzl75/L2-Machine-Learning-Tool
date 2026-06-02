# LMNTool - Parameter Optimization Script

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from itertools import product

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


def evaluate_model(X, y, X_test, y_test, model_params):
    """Train and evaluate a model with given parameters"""
    try:
        model = Hilomot(**model_params)
        model.fit(X, y)
        
        y_pred_train = model.predict(X)
        y_pred_test = model.predict(X_test)
        
        train_mse = np.mean((y - y_pred_train) ** 2)
        test_mse = np.mean((y_test - y_pred_test) ** 2)
        train_mae = np.mean(np.abs(y - y_pred_train))
        test_mae = np.mean(np.abs(y_test - y_pred_test))
        
        # Count actual leaves created
        def count_leaves(node):
            if node.is_leaf:
                return 1
            return count_leaves(node.left) + count_leaves(node.right)
        
        n_leaves = count_leaves(model.root)
        
        return {
            'train_mse': train_mse,
            'test_mse': test_mse,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'n_leaves': n_leaves,
            'model': model,
            'params': model_params
        }
    except Exception as e:
        print(f"Error with params {model_params}: {e}")
        return None


def main():
    X, y = load_data()
    if X is None:
        print("Failed to load data")
        return
    
    print(f"Data loaded: shape={X.shape}, y range=[{y.min():.3f}, {y.max():.3f}]")
    
    # Split data into train and test (80/20)
    np.random.seed(42)
    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    split_idx = int(0.8 * n_samples)
    
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]
    
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    
    print(f"Train/Test split: {len(train_idx)}/{len(test_idx)}")
    
    # Parameter grid to search
    param_grid = {
        'max_leafs': [10, 15, 20, 25],
        'min_samples_per_leaf': [2, 3, 5, 8],
        'smoothness': [0.1, 0.3, 0.5, 1.0, 2.0],
        'demanded_membership_value': [0.3, 0.5, 0.7],
        'oblique': [True, False]
    }
    
    # Generate all combinations
    param_combinations = []
    keys = list(param_grid.keys())
    for values in product(*[param_grid[k] for k in keys]):
        param_combinations.append(dict(zip(keys, values)))
    
    print(f"\nTesting {len(param_combinations)} parameter combinations...")
    
    results = []
    best_result = None
    best_test_mse = float('inf')
    
    for i, params in enumerate(param_combinations):
        result = evaluate_model(X_train, y_train, X_test, y_test, params)
        if result is not None:
            results.append(result)
            
            if result['test_mse'] < best_test_mse:
                best_test_mse = result['test_mse']
                best_result = result
            
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(param_combinations)} combinations tested...")
    
    # Print top 10 results
    print("\n" + "="*80)
    print("TOP 10 RESULTS (by test MSE):")
    print("="*80)
    
    results_sorted = sorted(results, key=lambda x: x['test_mse'])
    for i, result in enumerate(results_sorted[:10]):
        print(f"\n{i+1}. Test MSE: {result['test_mse']:.6f}, Train MSE: {result['train_mse']:.6f}")
        print(f"   Test MAE: {result['test_mae']:.6f}, Train MAE: {result['train_mae']:.6f}")
        print(f"   Leaves: {result['n_leaves']}")
        for k, v in result['params'].items():
            print(f"   {k}: {v}")
    
    # Use best model
    if best_result is not None:
        print("\n" + "="*80)
        print("USING BEST MODEL FOR VISUALIZATION")
        print("="*80)
        
        model = best_result['model']
        y_pred = model.predict(X)
        print(f"Overall Training MSE: {np.mean((y - y_pred) ** 2):.6f}")
        
        # Save best parameters to file
        with open('best_parameters.txt', 'w') as f:
            f.write("Best Parameters Found:\n")
            for k, v in best_result['params'].items():
                f.write(f"{k}: {v}\n")
            f.write(f"\nTest MSE: {best_result['test_mse']:.6f}\n")
            f.write(f"Train MSE: {best_result['train_mse']:.6f}\n")
            f.write(f"Number of leaves: {best_result['n_leaves']}\n")
        
        print("\nBest parameters saved to 'best_parameters.txt'")


if __name__ == "__main__":
    main()
