# Optimization for reducing overshoots/oscillations in local models

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from hilomot import Hilomot


def load_data():
    """Load the CSV data"""
    csv_path = r"\\v2c2.at\daten\Projects\P33F11\3_work\AP5000_Ersatzmodellierung\SAP_5400\10_Datenquellen_2WS_Modelle\10_Connection_Failure\10_Daten_aus_Detailsimulationen\20_Modell_Plug_Shear\steel\ps_04.csv"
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


def evaluate_smoothness(X, y, params):
    """Evaluate model smoothness by measuring prediction oscillations"""
    try:
        model = Hilomot(**params)
        model.fit(X, y)

        # Create dense grid to check for oscillations
        x1_range = np.linspace(X[:, 0].min(), X[:, 0].max(), 50)
        x2_range = np.linspace(X[:, 1].min(), X[:, 1].max(), 50)
        x1_grid, x2_grid = np.meshgrid(x1_range, x2_range)
        X_grid = np.column_stack([x1_grid.ravel(), x2_grid.ravel()])

        y_pred_grid = model.predict(X_grid).reshape(x1_grid.shape)

        # Measure oscillations by looking at second derivatives
        # Higher smoothness = less oscillations
        dy_dx1 = np.abs(np.diff(y_pred_grid, axis=0))
        dy_dx2 = np.abs(np.diff(y_pred_grid, axis=1))

        # Average gradient magnitude (lower = smoother)
        smoothness_score = np.mean(dy_dx1) + np.mean(dy_dx2)

        # Also check for extreme local variations
        local_var = np.var(y_pred_grid[1:-1, 1:-1])  # Exclude boundaries

        # Training error
        y_pred = model.predict(X)
        mse = np.mean((y - y_pred) ** 2)

        # Count leaves
        def count_leaves(node):
            if node.is_leaf:
                return 1
            return count_leaves(node.left) + count_leaves(node.right)

        n_leaves = count_leaves(model.root)

        return {
            'smoothness_score': smoothness_score,
            'local_variance': local_var,
            'mse': mse,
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
    print("\n" + "="*80)
    print("OPTIMIZING FOR SMOOTHNESS (REDUCING OVERSHOOTS)")
    print("="*80)

    # Current best parameters
    base_params = {
        'max_leafs': 8,
        'min_samples_per_leaf': 6,
        'smoothness': 0.8,
        'demanded_membership_value': 0.4,
        'oblique': True
    }

    # Test configurations focused on reducing oscillations
    smoothness_configs = [
        # Increase smoothness for smoother transitions
        {'smoothness': 1.0, 'demanded_membership_value': 0.4},
        {'smoothness': 1.2, 'demanded_membership_value': 0.4},
        {'smoothness': 1.5, 'demanded_membership_value': 0.4},

        # Increase membership value for broader transition zones
        {'smoothness': 0.8, 'demanded_membership_value': 0.5},
        {'smoothness': 0.8, 'demanded_membership_value': 0.6},
        {'smoothness': 1.0, 'demanded_membership_value': 0.5},

        # Increase min_samples for more stable local models
        {'min_samples_per_leaf': 8, 'smoothness': 0.8, 'demanded_membership_value': 0.4},
        {'min_samples_per_leaf': 10, 'smoothness': 0.8, 'demanded_membership_value': 0.4},
        {'min_samples_per_leaf': 8, 'smoothness': 1.0, 'demanded_membership_value': 0.5},

        # Reduce max_leafs for simpler model
        {'max_leafs': 6, 'smoothness': 1.0, 'demanded_membership_value': 0.5},
        {'max_leafs': 7, 'smoothness': 1.0, 'demanded_membership_value': 0.5},
    ]

    results = []
    best_smoothness = None
    best_score = float('inf')

    print("Testing configurations for reduced oscillations...")
    print("Config | Smoothness | LocalVar | MSE     | Leaves")
    print("-" * 55)

    for i, config in enumerate(smoothness_configs):
        params = base_params.copy()
        params.update(config)

        result = evaluate_smoothness(X, y, params)
        if result is None:
            continue

        results.append(result)

        print("4d")

        # Prefer lower smoothness_score (less oscillations) with reasonable MSE
        combined_score = result['smoothness_score'] + result['mse'] * 1000  # Weight MSE

        if combined_score < best_score:
            best_score = combined_score
            best_smoothness = result

    print("\n" + "="*80)
    print("TOP CONFIGURATIONS BY SMOOTHNESS:")
    print("="*80)

    # Sort by smoothness score
    results_sorted = sorted(results, key=lambda x: x['smoothness_score'])

    for i, result in enumerate(results_sorted[:5]):
        print(f"\n{i+1}. Smoothness Score: {result['smoothness_score']:.4f}")
        print(f"   Local Variance: {result['local_variance']:.6f}")
        print(f"   MSE: {result['mse']:.6f}")
        print(f"   Leaves: {result['n_leaves']}")
        for k, v in result['params'].items():
            print(f"   {k}: {v}")

    print("\n" + "="*80)
    print("RECOMMENDED CONFIGURATION (best smoothness):")
    print("="*80)

    if best_smoothness:
        print(f"Smoothness Score: {best_smoothness['smoothness_score']:.4f}")
        print(f"Local Variance: {best_smoothness['local_variance']:.6f}")
        print(f"MSE: {best_smoothness['mse']:.6f}")
        print(f"Leaves: {best_smoothness['n_leaves']}")
        print(f"\nParameters:")
        for k, v in best_smoothness['params'].items():
            print(f"  {k}: {v}")

        # Save recommendation
        with open('best_smoothness_config.txt', 'w') as f:
            f.write("RECOMMENDED CONFIGURATION (Best Smoothness)\n")
            f.write("="*60 + "\n")
            f.write(f"Smoothness Score: {best_smoothness['smoothness_score']:.4f}\n")
            f.write(f"Local Variance: {best_smoothness['local_variance']:.6f}\n")
            f.write(f"MSE: {best_smoothness['mse']:.6f}\n")
            f.write(f"Leaves: {best_smoothness['n_leaves']}\n")
            f.write(f"\nParameters:\n")
            for k, v in best_smoothness['params'].items():
                f.write(f"  {k}: {v}\n")

        print("\nConfiguration saved to 'best_smoothness_config.txt'")


if __name__ == "__main__":
    main()
