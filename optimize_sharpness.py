# Optimization for sharp transitions without overshoots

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


def evaluate_sharpness(X, y, params):
    """Evaluate model for sharp transitions with stability"""
    try:
        model = Hilomot(**params)
        model.fit(X, y)

        # Create dense grid to analyze transitions
        x1_range = np.linspace(X[:, 0].min(), X[:, 0].max(), 50)
        x2_range = np.linspace(X[:, 1].min(), X[:, 1].max(), 50)
        x1_grid, x2_grid = np.meshgrid(x1_range, x2_range)
        X_grid = np.column_stack([x1_grid.ravel(), x2_grid.ravel()])

        y_pred_grid = model.predict(X_grid).reshape(x1_grid.shape)

        # Measure transition sharpness by looking at gradients
        dy_dx1 = np.abs(np.diff(y_pred_grid, axis=0))
        dy_dx2 = np.abs(np.diff(y_pred_grid, axis=1))

        # Sharpness score: higher gradients = sharper transitions
        sharpness_score = np.mean(dy_dx1) + np.mean(dy_dx2)

        # Stability check: measure local oscillations
        # Look for high-frequency variations that indicate overshoots
        local_std = np.std(y_pred_grid[1:-1, 1:-1] - y_pred_grid[2:, 2:])  # High-frequency differences

        # Training error
        y_pred = model.predict(X)
        mse = np.mean((y - y_pred) ** 2)

        # Count leaves
        def count_leaves(node):
            if node.is_leaf:
                return 1
            return count_leaves(node.left) + count_leaves(node.right)

        n_leaves = count_leaves(model.root)

        # Combined score: high sharpness, low oscillations
        stability_penalty = local_std * 100  # Penalize oscillations heavily
        combined_score = sharpness_score - stability_penalty

        return {
            'sharpness_score': sharpness_score,
            'stability_score': local_std,
            'combined_score': combined_score,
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
    print("\n" + "="*90)
    print("OPTIMIZING FOR SHARP TRANSITIONS WITHOUT OVERSHOOTS")
    print("="*90)

    # Current best parameters
    base_params = {
        'max_leafs': 8,
        'min_samples_per_leaf': 8,
        'smoothness': 0.8,
        'demanded_membership_value': 0.4,
        'oblique': True
    }

    # Test configurations for sharper transitions with stability
    sharpness_configs = [
        # Reduce smoothness for sharper transitions, but maintain stability
        {'smoothness': 0.6, 'min_samples_per_leaf': 8},
        {'smoothness': 0.5, 'min_samples_per_leaf': 8},
        {'smoothness': 0.4, 'min_samples_per_leaf': 10},
        {'smoothness': 0.6, 'min_samples_per_leaf': 10},
        {'smoothness': 0.5, 'min_samples_per_leaf': 12},

        # Adjust membership value for sharper boundaries
        {'smoothness': 0.6, 'demanded_membership_value': 0.3, 'min_samples_per_leaf': 8},
        {'smoothness': 0.5, 'demanded_membership_value': 0.3, 'min_samples_per_leaf': 10},
        {'smoothness': 0.4, 'demanded_membership_value': 0.3, 'min_samples_per_leaf': 12},

        # Try different max_leafs for optimal partitioning
        {'max_leafs': 10, 'smoothness': 0.6, 'min_samples_per_leaf': 8},
        {'max_leafs': 12, 'smoothness': 0.5, 'min_samples_per_leaf': 10},
        {'max_leafs': 6, 'smoothness': 0.4, 'min_samples_per_leaf': 12},
    ]

    results = []
    best_sharpness = None
    best_combined = float('-inf')

    print("Testing configurations for sharp transitions with stability...")
    print("Config | Sharpness | Stability | Combined | MSE     | Leaves")
    print("-" * 65)

    for i, config in enumerate(sharpness_configs):
        params = base_params.copy()
        params.update(config)

        result = evaluate_sharpness(X, y, params)
        if result is None:
            continue

        results.append(result)

        print("5d")

        if result['combined_score'] > best_combined:
            best_combined = result['combined_score']
            best_sharpness = result

    print("\n" + "="*90)
    print("TOP CONFIGURATIONS BY SHARPNESS + STABILITY:")
    print("="*90)

    # Sort by combined score (sharpness - stability penalty)
    results_sorted = sorted(results, key=lambda x: x['combined_score'], reverse=True)

    for i, result in enumerate(results_sorted[:5]):
        print(f"\n{i+1}. Combined Score: {result['combined_score']:.4f}")
        print(f"   Sharpness: {result['sharpness_score']:.4f}")
        print(f"   Stability (oscillations): {result['stability_score']:.6f}")
        print(f"   MSE: {result['mse']:.6f}")
        print(f"   Leaves: {result['n_leaves']}")
        for k, v in result['params'].items():
            print(f"   {k}: {v}")

    print("\n" + "="*90)
    print("RECOMMENDED CONFIGURATION (sharp transitions, no overshoots):")
    print("="*90)

    if best_sharpness:
        print(f"Combined Score: {best_sharpness['combined_score']:.4f}")
        print(f"Sharpness: {best_sharpness['sharpness_score']:.4f}")
        print(f"Stability (oscillations): {best_sharpness['stability_score']:.6f}")
        print(f"MSE: {best_sharpness['mse']:.6f}")
        print(f"Leaves: {best_sharpness['n_leaves']}")
        print(f"\nParameters:")
        for k, v in best_sharpness['params'].items():
            print(f"  {k}: {v}")

        # Save recommendation
        with open('best_sharp_config.txt', 'w') as f:
            f.write("RECOMMENDED CONFIGURATION (Sharp Transitions, No Overshoots)\n")
            f.write("="*70 + "\n")
            f.write(f"Combined Score: {best_sharpness['combined_score']:.4f}\n")
            f.write(f"Sharpness: {best_sharpness['sharpness_score']:.4f}\n")
            f.write(f"Stability (oscillations): {best_sharpness['stability_score']:.6f}\n")
            f.write(f"MSE: {best_sharpness['mse']:.6f}\n")
            f.write(f"Leaves: {best_sharpness['n_leaves']}\n")
            f.write(f"\nParameters:\n")
            for k, v in best_sharpness['params'].items():
                f.write(f"  {k}: {v}\n")

        print("\nConfiguration saved to 'best_sharp_config.txt'")


if __name__ == "__main__":
    main()
