# LMNTool - Local Model Networks Toolbox in Python
# Ported from Matlab

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from hilomot import Hilomot


def plot_partition_boundaries(ax, model, x_range, y_range, color='black', linewidth=1.5):
    """Plot the split hyperplanes of the Hilomot tree on the x1-x2 plane."""
    def recurse(node):
        if node.is_leaf:
            return
        w = node.w
        if w is None:
            return
        a, b, c = w[0], w[1], w[2]
        if abs(b) > 1e-8:
            x1 = np.linspace(x_range[0], x_range[1], 200)
            x2 = -(a * x1 + c) / b
            ax.plot(x1, x2, color=color, linewidth=linewidth)
        elif abs(a) > 1e-8:
            x2 = np.linspace(y_range[0], y_range[1], 200)
            x1 = -(b * x2 + c) / a
            ax.plot(x1, x2, color=color, linewidth=linewidth)
        recurse(node.left)
        recurse(node.right)

    recurse(model.root)


def calculate_metrics(y_true, y_pred):
    """Compute common regression metrics for model comparison."""
    mse = np.mean((y_true - y_pred) ** 2)
    mae = np.mean(np.abs(y_true - y_pred))
    correlation = np.corrcoef(y_true, y_pred)[0, 1]
    r_squared = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)
    return {
        'mse': mse,
        'mae': mae,
        'correlation': correlation,
        'r_squared': r_squared,
    }


def main():
    print("LMNTool initialized")
    
    # Load data from CSV
    csv_path = r"\\v2c2.at\daten\Projects\P33F11\3_work\AP5000_Ersatzmodellierung\SAP_5400\10_Datenquellen_2WS_Modelle\10_Connection_Failure\10_Daten_aus_Detailsimulationen\20_Modell_Plug_Shear\steel\ps_04.csv"
    try:
        with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
            sample = f.read(4096)
        delimiter = ';' if ';' in sample else ','

        df = pd.read_csv(csv_path, sep=delimiter, header=None, engine='python')
        if df.shape[1] == 1:
            df = df[0].str.split(r'[;,]', expand=True)

        if df.shape[1] != 3:
            raise ValueError(f'Unexpected number of columns after parsing: {df.shape[1]}')

        df.columns = ['y', 'x1', 'x2']
        print(f"Loaded data with shape: {df.shape}")
        print(f"Detected delimiter: '{delimiter}'")
        print(f"Columns: {list(df.columns)}")
        print(df.head())

        X = df[['x1', 'x2']].astype(float).values
        y = df['y'].astype(float).values

    except Exception as e:
        print(f"Error loading CSV: {e}")
        # Fallback to synthetic data
        print("Using synthetic data instead")
        np.random.seed(42)
        X = np.random.uniform(-3, 3, (200, 2))
        y = np.sin(X[:, 0]) + np.cos(X[:, 1]) + 0.1 * np.random.randn(X.shape[0])

    # Split data to compare generalization instead of only in-sample fit
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\nTrain/Test split: train={len(X_train)}, test={len(X_test)}")

    # Train model with increased complexity for better correlation
    # Lower min_samples_per_leaf allows smaller partitions and more local models
    print("\nTraining Hilomot model with increased complexity...")
    model = Hilomot(max_leafs=25, min_samples_per_leaf=3, smoothness=0.8,
                    demanded_membership_value=0.4, oblique=True)
    model.fit(X_train, y_train)

    y_pred_hilomot_train = model.predict(X_train)
    y_pred_hilomot_test = model.predict(X_test)
    hilomot_train_metrics = calculate_metrics(y_train, y_pred_hilomot_train)
    hilomot_test_metrics = calculate_metrics(y_test, y_pred_hilomot_test)
    print(f"\nHilomot Train MSE: {hilomot_train_metrics['mse']:.6f}")
    print(f"Hilomot Train MAE: {hilomot_train_metrics['mae']:.6f}")
    
    # Count number of leaf nodes
    def count_leaves(node):
        if node.is_leaf:
            return 1
        return count_leaves(node.left) + count_leaves(node.right)
    
    n_leaves = count_leaves(model.root)
    print(f"Number of local models (leaves): {n_leaves}")

    print(f"Hilomot Test MSE: {hilomot_test_metrics['mse']:.6f}")
    print(f"Hilomot Test MAE: {hilomot_test_metrics['mae']:.6f}")
    print(f"Hilomot Test Correlation: {hilomot_test_metrics['correlation']:.6f}")
    print(f"Hilomot Test R²: {hilomot_test_metrics['r_squared']:.6f}")

    # Train a higher-capacity neural network on all available data points
    print("\nTraining high-capacity neural network (MLPRegressor) on all data...")
    nn_model = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(256, 128, 64),
            activation='relu',
            solver='adam',
            alpha=1e-5,
            learning_rate_init=5e-4,
            max_iter=5000,
            random_state=42,
            early_stopping=False,
            tol=1e-6,
        ),
    )
    nn_model.fit(X, y)
    y_pred_nn_all = nn_model.predict(X)
    nn_all_metrics = calculate_metrics(y, y_pred_nn_all)

    print(f"NN All-Data MSE: {nn_all_metrics['mse']:.6f}")
    print(f"NN All-Data MAE: {nn_all_metrics['mae']:.6f}")
    print(f"NN All-Data Correlation: {nn_all_metrics['correlation']:.6f}")
    print(f"NN All-Data R²: {nn_all_metrics['r_squared']:.6f}")

    # Train Support Vector Regression on all data for additional comparison
    print("\nTraining Support Vector Regression (SVR) on all data...")
    svr_model = make_pipeline(
        StandardScaler(),
        SVR(kernel='rbf', C=100.0, gamma='scale', epsilon=0.001),
    )
    svr_model.fit(X, y)
    y_pred_svr_all = svr_model.predict(X)
    svr_all_metrics = calculate_metrics(y, y_pred_svr_all)

    print(f"SVR All-Data MSE: {svr_all_metrics['mse']:.6f}")
    print(f"SVR All-Data MAE: {svr_all_metrics['mae']:.6f}")
    print(f"SVR All-Data Correlation: {svr_all_metrics['correlation']:.6f}")
    print(f"SVR All-Data R²: {svr_all_metrics['r_squared']:.6f}")

    # Train Gaussian Process Regression on all data
    # Subsample to max 800 points to keep O(n³) fitting tractable
    gpr_n_max = 800
    if len(X) > gpr_n_max:
        rng = np.random.default_rng(42)
        gpr_idx = rng.choice(len(X), size=gpr_n_max, replace=False)
        X_gpr, y_gpr = X[gpr_idx], y[gpr_idx]
        print(f"\nTraining Gaussian Process Regression (GPR) on {gpr_n_max} subsampled points...")
    else:
        X_gpr, y_gpr = X, y
        print("\nTraining Gaussian Process Regression (GPR) on all data...")

    gpr_kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.01)
    gpr_model = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=gpr_kernel,
            n_restarts_optimizer=3,
            normalize_y=True,
            random_state=42,
        ),
    )
    gpr_model.fit(X_gpr, y_gpr)
    y_pred_gpr_all = gpr_model.predict(X)
    gpr_all_metrics = calculate_metrics(y, y_pred_gpr_all)

    print(f"GPR All-Data MSE: {gpr_all_metrics['mse']:.6f}")
    print(f"GPR All-Data MAE: {gpr_all_metrics['mae']:.6f}")
    print(f"GPR All-Data Correlation: {gpr_all_metrics['correlation']:.6f}")
    print(f"GPR All-Data R²: {gpr_all_metrics['r_squared']:.6f}")

    print("\nModel comparison (Hilomot Test | NN + SVR + GPR All Data):")
    print("  Hilomot  | "
            f"MSE={hilomot_test_metrics['mse']:.6f}, "
            f"MAE={hilomot_test_metrics['mae']:.6f}, "
            f"Corr={hilomot_test_metrics['correlation']:.6f}, "
            f"R²={hilomot_test_metrics['r_squared']:.6f}")
    print("  NN (MLP) | "
            f"MSE={nn_all_metrics['mse']:.6f}, "
            f"MAE={nn_all_metrics['mae']:.6f}, "
            f"Corr={nn_all_metrics['correlation']:.6f}, "
            f"R²={nn_all_metrics['r_squared']:.6f}")
    print("  SVR      | "
            f"MSE={svr_all_metrics['mse']:.6f}, "
            f"MAE={svr_all_metrics['mae']:.6f}, "
            f"Corr={svr_all_metrics['correlation']:.6f}, "
            f"R²={svr_all_metrics['r_squared']:.6f}")
    print("  GPR      | "
            f"MSE={gpr_all_metrics['mse']:.6f}, "
            f"MAE={gpr_all_metrics['mae']:.6f}, "
            f"Corr={gpr_all_metrics['correlation']:.6f}, "
            f"R²={gpr_all_metrics['r_squared']:.6f}")

    # Export model parameters
    metrics = {
        'mse': hilomot_test_metrics['mse'],
        'mae': hilomot_test_metrics['mae'],
        'correlation': hilomot_test_metrics['correlation'],
        'r_squared': hilomot_test_metrics['r_squared'],
        'n_leaves': n_leaves,
        'hilomot_train_mse': hilomot_train_metrics['mse'],
        'hilomot_train_mae': hilomot_train_metrics['mae'],
        'hilomot_train_correlation': hilomot_train_metrics['correlation'],
        'hilomot_train_r_squared': hilomot_train_metrics['r_squared'],
        'hilomot_test_mse': hilomot_test_metrics['mse'],
        'hilomot_test_mae': hilomot_test_metrics['mae'],
        'hilomot_test_correlation': hilomot_test_metrics['correlation'],
        'hilomot_test_r_squared': hilomot_test_metrics['r_squared'],
        'nn_all_mse': nn_all_metrics['mse'],
        'nn_all_mae': nn_all_metrics['mae'],
        'nn_all_correlation': nn_all_metrics['correlation'],
        'nn_all_r_squared': nn_all_metrics['r_squared'],
        'svr_all_mse': svr_all_metrics['mse'],
        'svr_all_mae': svr_all_metrics['mae'],
        'svr_all_correlation': svr_all_metrics['correlation'],
        'svr_all_r_squared': svr_all_metrics['r_squared'],
        'gpr_all_mse': gpr_all_metrics['mse'],
        'gpr_all_mae': gpr_all_metrics['mae'],
        'gpr_all_correlation': gpr_all_metrics['correlation'],
        'gpr_all_r_squared': gpr_all_metrics['r_squared'],
    }

    try:
        from parameter_export import save_model_snapshot
        json_file, txt_file = save_model_snapshot(model, metrics, "Trained Hilomot model")
        print(f"\nModel parameters exported:")
        print(f"  JSON: {json_file}")
        print(f"  Text: {txt_file}")
    except ImportError:
        print("\nParameter export not available (parameter_export.py not found)")
    fig = plt.figure(figsize=(24, 18))
    
    # Subplot 1: Hilomot model predictions
    ax1 = fig.add_subplot(321, projection='3d')
    
    # Create grid for surface plot
    x1_grid, x2_grid = np.meshgrid(np.linspace(X[:, 0].min(), X[:, 0].max(), 60), 
                                   np.linspace(X[:, 1].min(), X[:, 1].max(), 60))
    X_grid = np.column_stack([x1_grid.ravel(), x2_grid.ravel()])
    y_grid_pred = model.predict(X_grid).reshape(x1_grid.shape)
    
    # Cut prediction surface for y-values < 0 (make invisible)
    y_grid_pred_masked = np.where(y_grid_pred < 0, np.nan, y_grid_pred)
    
    # Plot surface (negative values will be invisible due to NaN)
    surf = ax1.plot_surface(x1_grid, x2_grid, y_grid_pred_masked, cmap='viridis', alpha=0.8, edgecolor='none')
    ax1.scatter(X_train[:, 0], X_train[:, 1], y_train, c='red', alpha=0.6, label='Train Data')
    ax1.scatter(X_test[:, 0], X_test[:, 1], y_test, c='orange', alpha=0.6, label='Test Data')
    ax1.set_xlabel('Shear force')
    ax1.set_ylabel('Normal force')
    ax1.set_zlabel('Tilt angle')
    ax1.set_zlim(0, 0.5)
    ax1.set_title('Hilomot Model Predictions')
    ax1.legend()
    
    # Subplot 2: Neural network model predictions
    ax_nn = fig.add_subplot(322, projection='3d')

    y_grid_pred_nn = nn_model.predict(X_grid).reshape(x1_grid.shape)
    y_grid_pred_nn_masked = np.where(y_grid_pred_nn < 0, np.nan, y_grid_pred_nn)

    ax_nn.plot_surface(x1_grid, x2_grid, y_grid_pred_nn_masked, cmap='plasma', alpha=0.8, edgecolor='none')
    ax_nn.scatter(X_train[:, 0], X_train[:, 1], y_train, c='red', alpha=0.6, label='Train Data')
    ax_nn.scatter(X_test[:, 0], X_test[:, 1], y_test, c='orange', alpha=0.6, label='Test Data')
    ax_nn.set_xlabel('Shear force')
    ax_nn.set_ylabel('Normal force')
    ax_nn.set_zlabel('Tilt angle')
    ax_nn.set_zlim(0, 0.5)
    ax_nn.set_title('Neural Network (MLP) Predictions')
    ax_nn.legend()

    # Subplot 3: SVR model predictions
    ax_svr = fig.add_subplot(323, projection='3d')

    y_grid_pred_svr = svr_model.predict(X_grid).reshape(x1_grid.shape)
    y_grid_pred_svr_masked = np.where(y_grid_pred_svr < 0, np.nan, y_grid_pred_svr)

    ax_svr.plot_surface(x1_grid, x2_grid, y_grid_pred_svr_masked, cmap='cool', alpha=0.8, edgecolor='none')
    ax_svr.scatter(X_train[:, 0], X_train[:, 1], y_train, c='red', alpha=0.6, label='Train Data')
    ax_svr.scatter(X_test[:, 0], X_test[:, 1], y_test, c='orange', alpha=0.6, label='Test Data')
    ax_svr.set_xlabel('Shear force')
    ax_svr.set_ylabel('Normal force')
    ax_svr.set_zlabel('Tilt angle')
    ax_svr.set_zlim(0, 0.5)
    ax_svr.set_title('SVR Predictions')
    ax_svr.legend()

    # Subplot 4: GPR model predictions
    ax_gpr = fig.add_subplot(324, projection='3d')

    y_grid_pred_gpr = gpr_model.predict(X_grid).reshape(x1_grid.shape)
    y_grid_pred_gpr_masked = np.where(y_grid_pred_gpr < 0, np.nan, y_grid_pred_gpr)

    ax_gpr.plot_surface(x1_grid, x2_grid, y_grid_pred_gpr_masked, cmap='autumn', alpha=0.8, edgecolor='none')
    ax_gpr.scatter(X_train[:, 0], X_train[:, 1], y_train, c='red', alpha=0.6, label='Train Data')
    ax_gpr.scatter(X_test[:, 0], X_test[:, 1], y_test, c='orange', alpha=0.6, label='Test Data')
    ax_gpr.set_xlabel('Shear force')
    ax_gpr.set_ylabel('Normal force')
    ax_gpr.set_zlabel('Tilt angle')
    ax_gpr.set_zlim(0, 0.5)
    ax_gpr.set_title('GPR Predictions')
    ax_gpr.legend()

    # Subplot 5: Oblique partitioning into local models
    ax2 = fig.add_subplot(325)
    x1_grid2, x2_grid2 = np.meshgrid(np.linspace(X[:, 0].min(), X[:, 0].max(), 120),
                                     np.linspace(X[:, 1].min(), X[:, 1].max(), 120))
    partition_grid = np.column_stack([x1_grid2.ravel(), x2_grid2.ravel()])
    _, phi_grid = model._compute_leaf_validities(model._scale_input(partition_grid))
    partition_idx = np.argmax(phi_grid, axis=1).reshape(x1_grid2.shape)

    cmap = plt.get_cmap('tab10', np.max(partition_idx) + 1)
    mesh = ax2.pcolormesh(x1_grid2, x2_grid2, partition_idx, cmap=cmap, shading='auto', alpha=0.45)
    ax2.contour(x1_grid2, x2_grid2, partition_idx, levels=np.unique(partition_idx), colors='k', linewidths=0.5, alpha=0.6)

    # Show training points colored by their strongest local model
    _, phi_samples = model._compute_leaf_validities(model._scale_input(X))
    sample_idx = np.argmax(phi_samples, axis=1)
    ax2.scatter(X[:, 0], X[:, 1], c=sample_idx, cmap=cmap, edgecolor='k', s=40)

    # Label each partition region with its leaf index
    unique_regions = np.unique(partition_idx)
    for region in unique_regions:
        region_mask = partition_idx == region
        if np.sum(region_mask) < 10:
            continue
        centroid_x1 = x1_grid2[region_mask].mean()
        centroid_x2 = x2_grid2[region_mask].mean()
        ax2.text(centroid_x1, centroid_x2, f'LM {region}', color='white', fontsize=10,
                 ha='center', va='center', weight='bold',
                 bbox=dict(facecolor='black', alpha=0.55, boxstyle='round,pad=0.2'))

    # Plot actual oblique split hyperplanes
    x_range = (X[:, 0].min(), X[:, 0].max())
    y_range = (X[:, 1].min(), X[:, 1].max())
    # plot_partition_boundaries(ax2, model, x_range, y_range, color='black', linewidth=1.5)

    ax2.set_xlabel('Shear force')
    ax2.set_ylabel('Normal force')
    ax2.set_title('Oblique Partitioning')
    ax2.set_xlim(x_range)
    ax2.set_ylim(y_range)
    cbar = fig.colorbar(mesh, ax=ax2, shrink=0.7, aspect=10)
    cbar.set_label('Active Local Model Index')

    # Subplot 6: Correlation plot
    ax3 = fig.add_subplot(326)
    # Create correlation plot
    ax3.scatter(y_test, y_pred_hilomot_test, alpha=0.7, c='blue', edgecolors='k', s=40, label='Hilomot (Test)')
    ax3.scatter(y, y_pred_nn_all, alpha=0.55, c='green', marker='x', s=35, label='NN (MLP, All Data)')
    ax3.scatter(y, y_pred_svr_all, alpha=0.55, c='purple', marker='^', s=30, label='SVR (All Data)')
    ax3.scatter(y, y_pred_gpr_all, alpha=0.55, c='darkorange', marker='D', s=25, label='GPR (All Data)')
    
    # Add perfect correlation line
    min_val = min(y_test.min(), y_pred_hilomot_test.min(), y.min(), y_pred_nn_all.min(), y_pred_svr_all.min(), y_pred_gpr_all.min())
    max_val = max(y_test.max(), y_pred_hilomot_test.max(), y.max(), y_pred_nn_all.max(), y_pred_svr_all.max(), y_pred_gpr_all.max())
    ax3.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Correlation')
    
    # Add statistics for both models
    stats_text = (
        f"Hilomot Test R²: {hilomot_test_metrics['r_squared']:.4f}\n"
        f"NN All-Data R²:  {nn_all_metrics['r_squared']:.4f}\n"
        f"SVR All-Data R²: {svr_all_metrics['r_squared']:.4f}\n"
        f"GPR All-Data R²: {gpr_all_metrics['r_squared']:.4f}\n"
        f"Hilomot Corr: {hilomot_test_metrics['correlation']:.4f}\n"
        f"NN Corr:      {nn_all_metrics['correlation']:.4f}\n"
        f"SVR Corr:     {svr_all_metrics['correlation']:.4f}\n"
        f"GPR Corr:     {gpr_all_metrics['correlation']:.4f}"
    )
    ax3.text(0.05, 0.95, stats_text, transform=ax3.transAxes, fontsize=9, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax3.set_xlabel('Actual Values')
    ax3.set_ylabel('Predicted Values')
    ax3.set_title('Correlation Plot (Hilomot Test | NN + SVR + GPR All Data)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('model_3d_partition_comparison.png', dpi=300, bbox_inches='tight')
    print("3D/partition comparison saved as 'model_3d_partition_comparison.png'")
    # plt.show()  # Uncomment to show interactively

    # Create 10 cuts orthogonal to Shear Force axis
    fig2, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()  # Flatten to 1D array for easier iteration
    fig2.suptitle('Cuts Orthogonal to Shear Force Axis: Hilomot vs NN vs SVR vs GPR')

    # Select 10 evenly spaced x1 values
    x1_min, x1_max = X[:, 0].min(), X[:, 0].max()
    x1_cuts = np.linspace(x1_min, x1_max, 10)

    for i, x1_cut in enumerate(x1_cuts):
        ax = axes[i]
        
        # Filter data points close to this x1_cut (within 5% of range)
        tolerance = 0.05 * (x1_max - x1_min)
        mask = np.abs(X[:, 0] - x1_cut) < tolerance
        X_cut = X[mask]
        y_cut = y[mask]
        
        if len(X_cut) == 0:
            ax.text(0.5, 0.5, 'No data points', ha='center', va='center', transform=ax.transAxes)
            continue
        
        # Sort by x2 for plotting
        sort_idx = np.argsort(X_cut[:, 1])
        x2_sorted = X_cut[sort_idx, 1]
        y_actual_sorted = y_cut[sort_idx]
        
        # Model prediction for this cut: vary x2 at fixed x1
        x2_range = np.linspace(X[:, 1].min(), X[:, 1].max(), 100)
        X_pred = np.column_stack([np.full_like(x2_range, x1_cut), x2_range])
        y_pred_cut_hilomot = model.predict(X_pred)
        y_pred_cut_nn = nn_model.predict(X_pred)
        y_pred_cut_svr = svr_model.predict(X_pred)
        y_pred_cut_gpr = gpr_model.predict(X_pred)

        ax.scatter(x2_sorted, y_actual_sorted, color='red', alpha=0.7, label='Actual Data', s=20)
        
        # Plot model predictions
        ax.plot(x2_range, y_pred_cut_hilomot, color='blue', linewidth=2, label='Hilomot')
        ax.plot(x2_range, y_pred_cut_nn, color='green', linestyle='--', linewidth=2, label='NN (MLP)')
        ax.plot(x2_range, y_pred_cut_svr, color='purple', linestyle=':', linewidth=2, label='SVR')
        ax.plot(x2_range, y_pred_cut_gpr, color='darkorange', linestyle='-.', linewidth=2, label='GPR')
        
        ax.set_xlabel('Normal force')
        ax.set_ylabel('Tilt angle')
        ax.set_title(f'Cut at Shear force = {x1_cut:.2f}')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('shear_force_cuts_comparison.png', dpi=300, bbox_inches='tight')
    print("Shear force cuts comparison saved as 'shear_force_cuts_comparison.png'")
    plt.show()


if __name__ == "__main__":
    main()