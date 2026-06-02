# Optimization for higher accuracy while maintaining stability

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


def evaluate_accuracy(X, y, params):
    """Evaluate model accuracy with stability constraints"""
    try:
        model = Hilomot(**params)
        model.fit(X, y)

        # Training accuracy
        y_pred = model.predict(X)
        mse = np.mean((y - y_pred) ** 2)
        mae = np.mean(np.abs(y - y_pred))

        # Stability check: measure prediction smoothness
        x1_range = np.linspace(X[:, 0].min(), X[:, 0].max(), 30)
        x2_range = np.linspace(X[:, 1].min(), X[:, 1].max(), 30)
        x1_grid, x2_grid = np.meshgrid(x1_range, x2_range)
        X_grid = np.column_stack([x1_grid.ravel(), x2_grid.ravel()])

        y_pred_grid = model.predict(X_grid).reshape(x1_grid.shape)

        # Measure oscillations (high-frequency variations)
        dy_dx1 = np.diff(y_pred_grid, axis=0)
        dy_dx2 = np.diff(y_pred_grid, axis=1)
        oscillations = np.std(dy_dx1) + np.std(dy_dx2)

        # Count leaves
        def count_leaves(node):
            if node.is_leaf:
                return 1
            return count_leaves(node.left) + count_leaves(node.right)

        n_leaves = count_leaves(model.root)

        # Combined score: prioritize accuracy but penalize oscillations
        oscillation_penalty = oscillations * 10  # Moderate penalty
        combined_score = -mse - oscillation_penalty  # Negative because we want to maximize

        return {
            'mse': mse,
            'mae': mae,
            'oscillations': oscillations,
            'combined_score': combined_score,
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
    print("\n" + "="*90)
    print("OPTIMIZING FOR HIGHER ACCURACY WITH STABILITY")
    print("="*90)

    # Current parameters (sharp but stable)
    base_params = {
        'max_leafs': 8,
        'min_samples_per_leaf': 12,
        'smoothness': 0.5,
        'demanded_membership_value': 0.4,
        'oblique': True
    }

    # Test configurations for higher accuracy
    accuracy_configs = [
        # Increase max_leafs for more local models
        {'max_leafs': 10, 'min_samples_per_leaf': 10},
        {'max_leafs': 12, 'min_samples_per_leaf': 8},
        {'max_leafs': 15, 'min_samples_per_leaf': 6},
        {'max_leafs': 20, 'min_samples_per_leaf': 5},

        # Reduce min_samples_per_leaf for more flexibility
        {'max_leafs': 8, 'min_samples_per_leaf': 8},
        {'max_leafs': 8, 'min_samples_per_leaf': 6},
        {'max_leafs': 10, 'min_samples_per_leaf': 6},

        # Try axis-aligned splits (oblique=False)
        {'max_leafs': 12, 'min_samples_per_leaf': 8, 'oblique': False},
        {'max_leafs': 15, 'min_samples_per_leaf': 6, 'oblique': False},

        # Adjust smoothness for better fit
        {'max_leafs': 12, 'min_samples_per_leaf': 8, 'smoothness': 0.6},
        {'max_leafs': 15, 'min_samples_per_leaf': 6, 'smoothness': 0.7},
        {'max_leafs': 10, 'min_samples_per_leaf': 8, 'smoothness': 0.4},

        # Fine-tune membership value
        {'max_leafs': 12, 'min_samples_per_leaf': 8, 'demanded_membership_value': 0.3},
        {'max_leafs': 15, 'min_samples_per_leaf': 6, 'demanded_membership_value': 0.5},
    ]

    results = []
    best_accuracy = None
    best_combined = float('-inf')

    print("Testing configurations for higher accuracy with stability...")
    print("Config | MSE      | MAE      | Oscill.  | Combined | Leaves")
    print("-" * 65)

    for i, config in enumerate(accuracy_configs):
        params = base_params.copy()
        params.update(config)

        result = evaluate_accuracy(X, y, params)
        if result is None:
            continue

        results.append(result)

        print("5d")

        if result['combined_score'] > best_combined:
            best_combined = result['combined_score']
            best_accuracy = result

    print("\n" + "="*90)
    print("TOP CONFIGURATIONS BY ACCURACY + STABILITY:")
    print("="*90)

    # Sort by combined score
    results_sorted = sorted(results, key=lambda x: x['combined_score'], reverse=True)

    for i, result in enumerate(results_sorted[:5]):
        print(f"\n{i+1}. Combined Score: {result['combined_score']:.4f}")
        print(f"   MSE: {result['mse']:.6f}")
        print(f"   MAE: {result['mae']:.6f}")
        print(f"   Oscillations: {result['oscillations']:.6f}")
        print(f"   Leaves: {result['n_leaves']}")
        for k, v in result['params'].items():
            print(f"   {k}: {v}")

    print("\n" + "="*90)
    print("RECOMMENDED CONFIGURATION (higher accuracy, stable):")
    print("="*90)

    if best_accuracy:
        print(f"Combined Score: {best_accuracy['combined_score']:.4f}")
        print(f"MSE: {best_accuracy['mse']:.6f}")
        print(f"MAE: {best_accuracy['mae']:.6f}")
        print(f"Oscillations: {best_accuracy['oscillations']:.6f}")
        print(f"Leaves: {best_accuracy['n_leaves']}")
        print(f"\nParameters:")
        for k, v in best_accuracy['params'].items():
            print(f"  {k}: {v}")

        # Save recommendation
        with open('best_accuracy_config.txt', 'w') as f:
            f.write("RECOMMENDED CONFIGURATION (Higher Accuracy, Stable)\n")
            f.write("="*60 + "\n")
            f.write(f"Combined Score: {best_accuracy['combined_score']:.4f}\n")
            f.write(f"MSE: {best_accuracy['mse']:.6f}\n")
            f.write(f"MAE: {best_accuracy['mae']:.6f}\n")
            f.write(f"Oscillations: {best_accuracy['oscillations']:.6f}\n")
            f.write(f"Leaves: {best_accuracy['n_leaves']}\n")
            f.write(f"\nParameters:\n")
            for k, v in best_accuracy['params'].items():
                f.write(f"  {k}: {v}\n")

        print("\nConfiguration saved to 'best_accuracy_config.txt'")


if __name__ == "__main__":
    main()
