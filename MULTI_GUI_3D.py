import os
import sys
import json
import textwrap
import shutil
import subprocess
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPalette, QColor
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QAction,
)



from hilomot import Hilomot
from lolimot import Lolimot


METHODS = ["HILOMOT", "LOLIMOT", "MLP", "SVR", "GPR"]

DEFAULT_DECISION_WEIGHTS = {
    "accuracy": 0.25,
    "linearity": 0.25,
    "efficiency": 0.25,
    "interpretability": 0.25,
}


class TensorFlowGaussianProcessRegressor:
    def __init__(
        self,
        length_scale=1.0,
        noise_level=1e-3,
        amplitude=1.0,
        n_restarts_optimizer=0,
        normalize_y=True,
        random_state=42,
        training_steps=160,
        learning_rate=0.05,
        jitter=1e-6,
    ):
        self.length_scale = float(length_scale)
        self.noise_level = float(noise_level)
        self.amplitude = float(amplitude)
        self.n_restarts_optimizer = int(n_restarts_optimizer)
        self.normalize_y = bool(normalize_y)
        self.random_state = int(random_state)
        self.training_steps = int(training_steps)
        self.learning_rate = float(learning_rate)
        self.jitter = float(jitter)

    @staticmethod
    def _require_tensorflow():
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise ImportError(
                "TensorFlow is required for the GPR method. Install the 'tensorflow' package in the active Python environment."
            ) from exc
        return tf

    @staticmethod
    def _rbf_kernel_np(X1, X2, amplitude, length_scale):
        length_scale = max(float(length_scale), 1e-6)
        amplitude = max(float(amplitude), 1e-6)
        sq_norms_1 = np.sum(X1 ** 2, axis=1)[:, None]
        sq_norms_2 = np.sum(X2 ** 2, axis=1)[None, :]
        sq_dist = np.maximum(sq_norms_1 + sq_norms_2 - 2.0 * X1 @ X2.T, 0.0)
        return (amplitude ** 2) * np.exp(-0.5 * sq_dist / (length_scale ** 2))

    def _rbf_kernel_tf(self, tf, X1, X2, amplitude, length_scale):
        sq_norms_1 = tf.reduce_sum(tf.square(X1), axis=1, keepdims=True)
        sq_norms_2 = tf.reduce_sum(tf.square(X2), axis=1, keepdims=True)
        sq_dist = tf.maximum(sq_norms_1 - 2.0 * tf.matmul(X1, X2, transpose_b=True) + tf.transpose(sq_norms_2), 0.0)
        return tf.square(amplitude) * tf.exp(-0.5 * sq_dist / tf.square(length_scale))

    def _negative_log_marginal_likelihood(self, tf, X_train, y_train, log_amplitude, log_length_scale, log_noise):
        amplitude = tf.exp(log_amplitude)
        length_scale = tf.exp(log_length_scale)
        noise_level = tf.exp(log_noise)
        n_samples = tf.shape(X_train)[0]
        covariance = self._rbf_kernel_tf(tf, X_train, X_train, amplitude, length_scale)
        covariance += tf.eye(n_samples, dtype=X_train.dtype) * (tf.square(noise_level) + self.jitter)
        chol = tf.linalg.cholesky(covariance)
        alpha = tf.linalg.cholesky_solve(chol, y_train)
        data_fit = 0.5 * tf.squeeze(tf.matmul(y_train, alpha, transpose_a=True))
        complexity = tf.reduce_sum(tf.math.log(tf.linalg.diag_part(chol)))
        constant = 0.5 * tf.cast(n_samples, X_train.dtype) * np.log(2.0 * np.pi)
        return data_fit + complexity + constant

    def fit(self, X, y):
        tf = self._require_tensorflow()

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if X.ndim != 2:
            raise ValueError("TensorFlowGaussianProcessRegressor expects a 2D feature matrix.")
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples.")

        self.x_mean_ = X.mean(axis=0)
        self.x_scale_ = X.std(axis=0)
        self.x_scale_[self.x_scale_ < 1e-12] = 1.0
        X_scaled = ((X - self.x_mean_) / self.x_scale_).astype(np.float64)

        if self.normalize_y:
            self.y_mean_ = float(np.mean(y))
            self.y_scale_ = float(np.std(y))
            if self.y_scale_ < 1e-12:
                self.y_scale_ = 1.0
            y_scaled = (y - self.y_mean_) / self.y_scale_
        else:
            self.y_mean_ = 0.0
            self.y_scale_ = 1.0
            y_scaled = y.copy()

        X_tf = tf.convert_to_tensor(X_scaled, dtype=tf.float64)
        y_tf = tf.reshape(tf.convert_to_tensor(y_scaled, dtype=tf.float64), (-1, 1))

        base_log_params = np.log(
            [
                max(self.amplitude, 1e-4),
                max(self.length_scale, 1e-4),
                max(self.noise_level, 1e-6),
            ]
        )
        rng = np.random.default_rng(self.random_state)
        best_loss = None
        best_params = None
        n_trials = max(1, self.n_restarts_optimizer + 1)

        for trial in range(n_trials):
            trial_init = base_log_params.copy()
            if trial:
                trial_init += rng.normal(loc=0.0, scale=[0.35, 0.35, 0.7], size=3)

            tf.random.set_seed(self.random_state + trial)
            log_amplitude = tf.Variable(trial_init[0], dtype=tf.float64)
            log_length_scale = tf.Variable(trial_init[1], dtype=tf.float64)
            log_noise = tf.Variable(trial_init[2], dtype=tf.float64)
            optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)

            for _ in range(self.training_steps):
                with tf.GradientTape() as tape:
                    loss = self._negative_log_marginal_likelihood(
                        tf,
                        X_tf,
                        y_tf,
                        log_amplitude,
                        log_length_scale,
                        log_noise,
                    )
                gradients = tape.gradient(loss, [log_amplitude, log_length_scale, log_noise])
                safe_gradients = []
                for grad, variable in zip(gradients, [log_amplitude, log_length_scale, log_noise]):
                    safe_gradients.append((tf.zeros_like(variable) if grad is None else grad, variable))
                optimizer.apply_gradients(safe_gradients)

            final_loss = float(
                self._negative_log_marginal_likelihood(
                    tf,
                    X_tf,
                    y_tf,
                    log_amplitude,
                    log_length_scale,
                    log_noise,
                ).numpy()
            )
            if np.isfinite(final_loss) and (best_loss is None or final_loss < best_loss):
                best_loss = final_loss
                best_params = (
                    float(log_amplitude.numpy()),
                    float(log_length_scale.numpy()),
                    float(log_noise.numpy()),
                )

        if best_params is None:
            raise RuntimeError("TensorFlow GPR optimization did not converge to finite hyperparameters.")

        self.amplitude_ = float(np.exp(best_params[0]))
        self.length_scale_ = float(np.exp(best_params[1]))
        self.noise_level_ = float(np.exp(best_params[2]))
        self.X_train_ = X_scaled
        self.y_train_scaled_ = y_scaled.astype(np.float64)
        self.fit_samples_ = int(len(X_scaled))

        covariance = self._rbf_kernel_np(self.X_train_, self.X_train_, self.amplitude_, self.length_scale_)
        covariance += np.eye(self.fit_samples_) * (self.noise_level_ ** 2 + self.jitter)
        self.cholesky_ = np.linalg.cholesky(covariance)
        self.alpha_ = np.linalg.solve(
            self.cholesky_.T,
            np.linalg.solve(self.cholesky_, self.y_train_scaled_),
        )
        return self

    def predict(self, X):
        if not hasattr(self, "X_train_"):
            raise RuntimeError("TensorFlowGaussianProcessRegressor must be fitted before prediction.")

        X = np.asarray(X, dtype=float)
        X_scaled = (X - self.x_mean_) / self.x_scale_
        cross_covariance = self._rbf_kernel_np(X_scaled, self.X_train_, self.amplitude_, self.length_scale_)
        y_pred_scaled = cross_covariance @ self.alpha_
        return y_pred_scaled * self.y_scale_ + self.y_mean_


class MatplotlibCanvas(FigureCanvas):
    def __init__(self, parent=None, width=9, height=6, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)


class SurfaceGridExportDialog(QDialog):
    """Dialog for configuring and saving the failure surface grid export.

    The dialog combines grid-parameter settings (x/y range and point count)
    with a file-path selector so that a single OK click triggers the export.

    Grid file format (comma-separated):
        Row 1  : pure column indices (0..nx+1)
        Row 2  : row index 1, then 0, then x-coordinates
        Rows 3+: row index i, x2 value, then z-values
    """

    def __init__(self, x1_label, x2_label, y_label,
                 x1_min, x1_max, x2_min, x2_max,
                 trained_methods, source_file=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export Failure Surface Grid")
        self.setMinimumWidth(480)

        root = QVBoxLayout(self)

        # --- Grid parameters ---
        param_group = QGroupBox("Grid Parameters")
        form = QFormLayout(param_group)

        self._x1_min = QDoubleSpinBox()
        self._x1_min.setDecimals(4)
        self._x1_min.setRange(-1e9, 1e9)
        self._x1_min.setValue(x1_min)

        self._x1_max = QDoubleSpinBox()
        self._x1_max.setDecimals(4)
        self._x1_max.setRange(-1e9, 1e9)
        self._x1_max.setValue(x1_max)

        self._x1_n = QSpinBox()
        self._x1_n.setRange(2, 1000)
        self._x1_n.setValue(10)

        x1_row = QHBoxLayout()
        x1_row.addWidget(QLabel("Min:"))
        x1_row.addWidget(self._x1_min)
        x1_row.addWidget(QLabel("Max:"))
        x1_row.addWidget(self._x1_max)
        x1_row.addWidget(QLabel("Points:"))
        x1_row.addWidget(self._x1_n)
        form.addRow(f"{x1_label} (x-Achse):", x1_row)

        self._x2_min = QDoubleSpinBox()
        self._x2_min.setDecimals(4)
        self._x2_min.setRange(-1e9, 1e9)
        self._x2_min.setValue(x2_min)

        self._x2_max = QDoubleSpinBox()
        self._x2_max.setDecimals(4)
        self._x2_max.setRange(-1e9, 1e9)
        self._x2_max.setValue(x2_max)

        self._x2_n = QSpinBox()
        self._x2_n.setRange(2, 1000)
        self._x2_n.setValue(10)

        x2_row = QHBoxLayout()
        x2_row.addWidget(QLabel("Min:"))
        x2_row.addWidget(self._x2_min)
        x2_row.addWidget(QLabel("Max:"))
        x2_row.addWidget(self._x2_max)
        x2_row.addWidget(QLabel("Points:"))
        x2_row.addWidget(self._x2_n)
        form.addRow(f"{x2_label} (y-Achse):", x2_row)

        root.addWidget(param_group)

        # --- Method selection ---
        method_group = QGroupBox("Modell")
        method_form = QFormLayout(method_group)
        self._method_combo = QComboBox()
        for m in trained_methods:
            self._method_combo.addItem(m)
        method_form.addRow("Trainiertes Modell:", self._method_combo)
        root.addWidget(method_group)

        # --- File path ---
        file_group = QGroupBox("Speicherpfad")
        file_layout = QHBoxLayout(file_group)
        self._path_edit = QLineEdit()
        self._path_edit.setPlaceholderText("Zieldatei wählen …")
        browse_btn = QPushButton("Durchsuchen …")
        browse_btn.clicked.connect(self._browse)
        file_layout.addWidget(self._path_edit, 1)
        file_layout.addWidget(browse_btn)
        root.addWidget(file_group)

        # --- Buttons ---
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self._y_label = y_label
        self._file_path = None
        self._source_stem = os.path.splitext(os.path.basename(source_file))[0] if source_file else "failure_surface"
        self._source_dir = os.path.dirname(source_file) if source_file else ""

        # Pre-populate path field with a suggested filename
        suggested = os.path.join(self._source_dir, f"{self._source_stem}_grid.txt")
        self._path_edit.setText(suggested)

    # ------------------------------------------------------------------
    def _browse(self):
        suggested = os.path.join(
            self._source_dir,
            f"{self._source_stem}_grid_{self._method_combo.currentText()}.txt",
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Versagensfläche speichern",
            suggested,
            "CSV Files (*.csv);;Text Files (*.txt);;All Files (*)",
        )
        if path:
            self._path_edit.setText(path)

    def _on_accept(self):
        if not self._path_edit.text().strip():
            QMessageBox.warning(self, "Fehlender Pfad", "Bitte einen Speicherpfad angeben.")
            return
        if self._x1_min.value() >= self._x1_max.value():
            QMessageBox.warning(self, "Ungültiger Bereich", "x-Min muss kleiner als x-Max sein.")
            return
        if self._x2_min.value() >= self._x2_max.value():
            QMessageBox.warning(self, "Ungültiger Bereich", "y-Min muss kleiner als y-Max sein.")
            return
        self._file_path = self._path_edit.text().strip()
        self.accept()

    # ------------------------------------------------------------------
    @property
    def file_path(self):
        return self._file_path

    @property
    def method(self):
        return self._method_combo.currentText()

    @property
    def x1_values(self):
        return np.linspace(self._x1_min.value(), self._x1_max.value(), self._x1_n.value())

    @property
    def x2_values(self):
        return np.linspace(self._x2_min.value(), self._x2_max.value(), self._x2_n.value())


class LMNToolMultiGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("L2 Machine Learning Surrogate Models - Multi-Method Comparison GUI")
        self.setGeometry(80, 80, 1500, 950)

        self.data = None
        self.raw_data = None
        self.current_file = None
        self.column_names = ["col1", "col2", "col3"]
        self.fixed_column_labels = {
            "col1": "Tilt angle",
            "col2": "Shear force",
            "col3": "Normal force",
        }
        self.current_model_formulation = "normal_from_shear_tilt"
        self.axis_source_columns = {"x1": "col2", "x2": "col1", "y": "col3"}
        self.axis_labels = {
            "x1": "Shear force",
            "x2": "Tilt angle",
            "y": "Normal force",
        }

        # method -> {'model': ..., 'y_pred': ..., 'metrics': ..., 'partition': bool}
        self.results = {}

        self.init_ui()

    def init_ui(self):
        self.create_menu_bar()

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        left = self.create_control_panel()
        right = self.create_results_panel()

        layout.addWidget(left, 1)
        layout.addWidget(right, 2)

    def create_menu_bar(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("File")
        load_action = QAction("Load CSV...", self)
        load_action.triggered.connect(self.load_csv)
        file_menu.addAction(load_action)

        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        action_menu = menubar.addMenu("Actions")
        self.train_selected_action = QAction("Train Active Method", self)
        self.train_selected_action.setEnabled(False)
        self.train_selected_action.triggered.connect(self.train_active_method)
        action_menu.addAction(self.train_selected_action)

        self.train_all_action = QAction("Train All Methods", self)
        self.train_all_action.setEnabled(False)
        self.train_all_action.triggered.connect(self.train_all_methods)
        action_menu.addAction(self.train_all_action)

        export_menu = menubar.addMenu("Export")
        self.export_report_all_action = QAction("Comparison Report (JSON + CSV + TXT)", self)
        self.export_report_all_action.setEnabled(False)
        self.export_report_all_action.triggered.connect(self.export_comparison_report_all)
        export_menu.addAction(self.export_report_all_action)

        self.export_report_latex_action = QAction("Comparison Report (LaTeX)", self)
        self.export_report_latex_action.setEnabled(False)
        self.export_report_latex_action.triggered.connect(self.export_comparison_report_latex)
        export_menu.addAction(self.export_report_latex_action)

        self.export_report_pdf_action = QAction("Comparison Report (PDF via LaTeX)", self)
        self.export_report_pdf_action.setEnabled(False)
        self.export_report_pdf_action.triggered.connect(self.export_comparison_report_pdf)
        export_menu.addAction(self.export_report_pdf_action)

        self.export_report_dual_action = QAction("Comparison Report (JSON + CSV)", self)
        self.export_report_dual_action.setEnabled(False)
        self.export_report_dual_action.triggered.connect(self.export_comparison_report_json_csv)
        export_menu.addAction(self.export_report_dual_action)

        self.export_report_json_action = QAction("Comparison Report (JSON)", self)
        self.export_report_json_action.setEnabled(False)
        self.export_report_json_action.triggered.connect(self.export_comparison_report_json)
        export_menu.addAction(self.export_report_json_action)

        self.export_report_csv_action = QAction("Comparison Report (CSV)", self)
        self.export_report_csv_action.setEnabled(False)
        self.export_report_csv_action.triggered.connect(self.export_comparison_report_csv)
        export_menu.addAction(self.export_report_csv_action)

        self.export_report_txt_action = QAction("Comparison Report (Text)", self)
        self.export_report_txt_action.setEnabled(False)
        self.export_report_txt_action.triggered.connect(self.export_comparison_report_text)
        export_menu.addAction(self.export_report_txt_action)

        self.export_hilomot_params_csv_action = QAction("HILOMOT Parameters (CSV)", self)
        self.export_hilomot_params_csv_action.setEnabled(False)
        self.export_hilomot_params_csv_action.triggered.connect(self.export_hilomot_parameters_csv)
        export_menu.addAction(self.export_hilomot_params_csv_action)

        export_menu.addSeparator()

        self.export_surface_grid_action = QAction("Versagensfläche als Grid-Datei …", self)
        self.export_surface_grid_action.setEnabled(False)
        self.export_surface_grid_action.triggered.connect(self.export_surface_grid)
        export_menu.addAction(self.export_surface_grid_action)

    def create_control_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)

        data_group = QGroupBox("Data Loading")
        data_layout = QVBoxLayout(data_group)

        self.file_label = QLabel("No file selected")
        self.data_info = QLabel("")

        load_btn = QPushButton("Load CSV File")
        load_btn.clicked.connect(self.load_csv)

        mapping_form = QFormLayout()
        self.model_formulation_combo = QComboBox()
        self.model_formulation_combo.setEnabled(False)
        self.model_formulation_combo.currentIndexChanged.connect(self._on_model_formulation_changed)
        mapping_form.addRow("Model formulation", self.model_formulation_combo)

        data_layout.addWidget(self.file_label)
        data_layout.addWidget(load_btn)
        data_layout.addLayout(mapping_form)
        data_layout.addWidget(self.data_info)

        layout.addWidget(data_group)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.create_tab_hilomot(), "HILOMOT")
        self.tabs.addTab(self.create_tab_lolimot(), "LOLIMOT")
        self.tabs.addTab(self.create_tab_mlp(), "MLP")
        self.tabs.addTab(self.create_tab_svr(), "SVR")
        self.tabs.addTab(self.create_tab_gpr(), "GPR")
        self.tabs.addTab(self.create_tab_decision_weights(), "Decision Weights")
        self.tabs.currentChanged.connect(self.sync_method_combo_with_tab)
        layout.addWidget(self.tabs)

        train_group = QGroupBox("Training")
        train_layout = QVBoxLayout(train_group)

        self.train_selected_btn = QPushButton("Train Active Method")
        self.train_selected_btn.setEnabled(False)
        self.train_selected_btn.clicked.connect(self.train_active_method)

        self.train_all_btn = QPushButton("Train All Methods")
        self.train_all_btn.setEnabled(False)
        self.train_all_btn.clicked.connect(self.train_all_methods)

        self.compare_formulations_check = QCheckBox("Alle 3 Formeln vergleichen (beste R² vorschlagen)")
        self.compare_formulations_check.setChecked(False)
        self.compare_formulations_check.setToolTip(
            "Trainiert beim Klick auf 'Train All Methods' alle drei Modellformulierungen\n"
            "und schlägt diejenige mit dem besten mittleren R² über alle Methoden vor.\n"
            "R² ist skalenunabhängig und daher geeignet, Formeln mit unterschiedlichen y-Einheiten zu vergleichen."
        )

        self.cleanup_latex_aux_check = QCheckBox("Cleanup LaTeX temp files after PDF export")
        self.cleanup_latex_aux_check.setChecked(True)

        cv_row = QHBoxLayout()
        cv_row.addWidget(QLabel("CV Folds:"))
        self.cv_folds_spin = QSpinBox()
        self.cv_folds_spin.setRange(2, 20)
        self.cv_folds_spin.setValue(5)
        self.cv_folds_spin.setFixedWidth(55)
        cv_row.addWidget(self.cv_folds_spin)
        cv_row.addStretch()

        self.status_label = QLabel("Status: idle")

        train_layout.addWidget(self.train_selected_btn)
        train_layout.addWidget(self.train_all_btn)
        train_layout.addWidget(self.compare_formulations_check)
        train_layout.addLayout(cv_row)
        train_layout.addWidget(self.cleanup_latex_aux_check)
        train_layout.addWidget(self.status_label)
        layout.addWidget(train_group)

        layout.addStretch()
        return panel

    def create_results_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)

        metrics_group = QGroupBox("Metrics")
        metrics_layout = QVBoxLayout(metrics_group)
        self.metrics_text = QTextEdit()
        self.metrics_text.setReadOnly(True)
        self.metrics_text.setMinimumHeight(150)
        metrics_layout.addWidget(self.metrics_text)
        layout.addWidget(metrics_group, 1)

        viz_group = QGroupBox("Visualization")
        viz_layout = QVBoxLayout(viz_group)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Plot Type:"))
        self.plot_combo = QComboBox()
        self.plot_combo.addItems([
            "3D Surface",
            "Training Data 3D",
            "Partition Map",
            "Tree Structure",
            "Correlation Plot",
            "Target Variable Cuts",
            "Evaluation Bars",
            "Evaluation Bars (Normalized)",
        ])
        self.plot_combo.currentTextChanged.connect(self._update_cuts_visibility)
        controls.addWidget(self.plot_combo)

        controls.addWidget(QLabel("Method:"))
        self.method_combo = QComboBox()
        self.method_combo.addItems(METHODS + ["Compare Methods"])
        controls.addWidget(self.method_combo)

        self.plot_btn = QPushButton("Generate Plot")
        self.plot_btn.clicked.connect(self.generate_plot)
        controls.addWidget(self.plot_btn)

        self.cuts_label = QLabel("Cuts:")
        self.cuts_spin = QSpinBox()
        self.cuts_spin.setRange(2, 20)
        self.cuts_spin.setValue(4)
        self.cuts_spin.setFixedWidth(55)
        self.cut_variant_label = QLabel("Cut variant:")
        self.cut_variant_combo = QComboBox()
        self.cut_variant_combo.addItem("Tilt angle = f(Shear force, Normal force)", "tilt_from_shear_normal")
        self.cut_variant_combo.addItem("Normal force = f(Shear force, Tilt angle)", "normal_from_shear_tilt")
        self.cut_variant_combo.addItem("Shear force = f(Normal force, Tilt angle)", "shear_from_normal_tilt")
        self.cut_variant_combo.setCurrentIndex(self.cut_variant_combo.findData("normal_from_shear_tilt"))
        controls.addWidget(self.cuts_label)
        controls.addWidget(self.cuts_spin)
        controls.addWidget(self.cut_variant_label)
        controls.addWidget(self.cut_variant_combo)

        controls.addStretch()
        viz_layout.addLayout(controls)

        self._update_cuts_visibility(self.plot_combo.currentText())

        self.canvas = MatplotlibCanvas(self, width=9, height=6)
        self.toolbar = NavigationToolbar(self.canvas, self)
        viz_layout.addWidget(self.canvas)
        viz_layout.addWidget(self.toolbar)

        layout.addWidget(viz_group)
        return panel

    # HILOMOT complexity levels: max_leaves, min_samples, smoothness, membership
    _HILO_COMPLEXITY = [
        (2,  5, 1.2, 0.3),
        (3,  5, 1.1, 0.35),
        (5,  4, 1.0, 0.35),
        (8,  3, 0.9, 0.4),
        (12, 3, 0.85, 0.4),
        (18, 3, 0.8, 0.4),
        (25, 3, 0.75, 0.4),
        (35, 2, 0.7,  0.45),
        (50, 2, 0.65, 0.45),
        (75, 1, 0.6,  0.5),
    ]

    def create_tab_hilomot(self):
        tab = QWidget()
        outer = QVBoxLayout(tab)

        # Complexity slider
        cplx_group = QGroupBox("Model Complexity")
        cplx_layout = QVBoxLayout(cplx_group)
        row = QHBoxLayout()
        row.addWidget(QLabel("Simple"))
        self.hilo_complexity_slider = QSlider(Qt.Horizontal)
        self.hilo_complexity_slider.setRange(1, 10)
        self.hilo_complexity_slider.setValue(4)
        self.hilo_complexity_slider.setTickPosition(QSlider.TicksBelow)
        self.hilo_complexity_slider.setTickInterval(1)
        row.addWidget(self.hilo_complexity_slider)
        row.addWidget(QLabel("Complex"))
        cplx_layout.addLayout(row)
        self.hilo_complexity_label = QLabel("Level 4 → Max Leaves: 8")
        self.hilo_complexity_label.setAlignment(Qt.AlignCenter)
        cplx_layout.addWidget(self.hilo_complexity_label)
        outer.addWidget(cplx_group)

        form = QFormLayout()

        self.hilo_max_leafs = QSpinBox()
        self.hilo_max_leafs.setRange(1, 100)
        self.hilo_max_leafs.setValue(8)

        self.hilo_min_samples = QSpinBox()
        self.hilo_min_samples.setRange(1, 50)
        self.hilo_min_samples.setValue(3)

        self.hilo_smoothness = QDoubleSpinBox()
        self.hilo_smoothness.setRange(0.05, 2.0)
        self.hilo_smoothness.setSingleStep(0.05)
        self.hilo_smoothness.setValue(0.9)

        self.hilo_membership = QDoubleSpinBox()
        self.hilo_membership.setRange(0.1, 1.0)
        self.hilo_membership.setSingleStep(0.05)
        self.hilo_membership.setValue(0.4)

        self.hilo_oblique = QCheckBox("Use oblique splits")
        self.hilo_oblique.setChecked(True)

        form.addRow("Max Leaves:", self.hilo_max_leafs)
        form.addRow("Min Samples per Leaf:", self.hilo_min_samples)
        form.addRow("Smoothness:", self.hilo_smoothness)
        form.addRow("Membership Value:", self.hilo_membership)
        form.addRow("", self.hilo_oblique)
        outer.addLayout(form)
        outer.addStretch()

        self.hilo_complexity_slider.valueChanged.connect(self._on_hilo_complexity_changed)
        return tab

    def _on_hilo_complexity_changed(self, value):
        lvl = self._HILO_COMPLEXITY[value - 1]
        self.hilo_max_leafs.setValue(lvl[0])
        self.hilo_min_samples.setValue(lvl[1])
        self.hilo_smoothness.setValue(lvl[2])
        self.hilo_membership.setValue(lvl[3])
        self.hilo_complexity_label.setText(f"Level {value} → Max Leaves: {lvl[0]}")

    # LOLIMOT complexity levels: max_leaves, min_samples, smoothness, membership
    _LOLO_COMPLEXITY = [
        (2,  5, 1.2, 0.3),
        (3,  5, 1.1, 0.35),
        (5,  4, 1.0, 0.35),
        (8,  3, 0.9, 0.4),
        (12, 3, 0.85, 0.4),
        (18, 3, 0.8, 0.4),
        (25, 3, 0.75, 0.4),
        (35, 2, 0.7,  0.45),
        (50, 2, 0.65, 0.45),
        (75, 1, 0.6,  0.5),
    ]

    def create_tab_lolimot(self):
        tab = QWidget()
        outer = QVBoxLayout(tab)

        cplx_group = QGroupBox("Model Complexity")
        cplx_layout = QVBoxLayout(cplx_group)
        row = QHBoxLayout()
        row.addWidget(QLabel("Simple"))
        self.lolo_complexity_slider = QSlider(Qt.Horizontal)
        self.lolo_complexity_slider.setRange(1, 10)
        self.lolo_complexity_slider.setValue(4)
        self.lolo_complexity_slider.setTickPosition(QSlider.TicksBelow)
        self.lolo_complexity_slider.setTickInterval(1)
        row.addWidget(self.lolo_complexity_slider)
        row.addWidget(QLabel("Complex"))
        cplx_layout.addLayout(row)
        self.lolo_complexity_label = QLabel("Level 4 → Max Leaves: 8")
        self.lolo_complexity_label.setAlignment(Qt.AlignCenter)
        cplx_layout.addWidget(self.lolo_complexity_label)
        outer.addWidget(cplx_group)

        form = QFormLayout()

        self.lolo_max_leafs = QSpinBox()
        self.lolo_max_leafs.setRange(1, 100)
        self.lolo_max_leafs.setValue(8)

        self.lolo_min_samples = QSpinBox()
        self.lolo_min_samples.setRange(1, 50)
        self.lolo_min_samples.setValue(3)

        self.lolo_smoothness = QDoubleSpinBox()
        self.lolo_smoothness.setRange(0.05, 2.0)
        self.lolo_smoothness.setSingleStep(0.05)
        self.lolo_smoothness.setValue(0.9)

        self.lolo_membership = QDoubleSpinBox()
        self.lolo_membership.setRange(0.1, 1.0)
        self.lolo_membership.setSingleStep(0.05)
        self.lolo_membership.setValue(0.4)

        info = QLabel("LOLIMOT uses axis-aligned splits (oblique disabled).")
        info.setWordWrap(True)

        form.addRow("Max Leaves:", self.lolo_max_leafs)
        form.addRow("Min Samples per Leaf:", self.lolo_min_samples)
        form.addRow("Smoothness:", self.lolo_smoothness)
        form.addRow("Membership Value:", self.lolo_membership)
        form.addRow("", info)
        outer.addLayout(form)
        outer.addStretch()

        self.lolo_complexity_slider.valueChanged.connect(self._on_lolo_complexity_changed)
        return tab

    def _on_lolo_complexity_changed(self, value):
        lvl = self._LOLO_COMPLEXITY[value - 1]
        self.lolo_max_leafs.setValue(lvl[0])
        self.lolo_min_samples.setValue(lvl[1])
        self.lolo_smoothness.setValue(lvl[2])
        self.lolo_membership.setValue(lvl[3])
        self.lolo_complexity_label.setText(f"Level {value} → Max Leaves: {lvl[0]}")

    # MLP complexity levels: (hidden_layers_str, alpha, lr_init, max_iter)
    _MLP_COMPLEXITY = [
        ("32",              1e-4,  1e-3,  2000),
        ("64",              1e-4,  8e-4,  3000),
        ("64,32",           5e-5,  6e-4,  4000),
        ("128,64",          1e-5,  5e-4,  4000),
        ("128,64,32",       1e-5,  5e-4,  5000),
        ("256,128",         1e-5,  4e-4,  5000),
        ("256,128,64",      1e-5,  3e-4,  6000),
        ("256,128,64,32",   1e-5,  2e-4,  7000),
        ("512,256,128",     1e-6,  1e-4,  8000),
        ("512,256,128,64",  1e-6,  5e-5, 10000),
    ]

    def create_tab_mlp(self):
        tab = QWidget()
        outer = QVBoxLayout(tab)

        cplx_group = QGroupBox("Model Complexity")
        cplx_layout = QVBoxLayout(cplx_group)
        row = QHBoxLayout()
        row.addWidget(QLabel("Simple"))
        self.mlp_complexity_slider = QSlider(Qt.Horizontal)
        self.mlp_complexity_slider.setRange(1, 10)
        self.mlp_complexity_slider.setValue(7)
        self.mlp_complexity_slider.setTickPosition(QSlider.TicksBelow)
        self.mlp_complexity_slider.setTickInterval(1)
        row.addWidget(self.mlp_complexity_slider)
        row.addWidget(QLabel("Complex"))
        cplx_layout.addLayout(row)
        self.mlp_complexity_label = QLabel("Level 7 → Layers: 256,128,64")
        self.mlp_complexity_label.setAlignment(Qt.AlignCenter)
        cplx_layout.addWidget(self.mlp_complexity_label)
        outer.addWidget(cplx_group)

        form = QFormLayout()

        self.mlp_layers = QLineEdit("256,128,64")

        self.mlp_alpha = QDoubleSpinBox()
        self.mlp_alpha.setDecimals(7)
        self.mlp_alpha.setRange(1e-7, 1.0)
        self.mlp_alpha.setSingleStep(1e-5)
        self.mlp_alpha.setValue(1e-5)

        self.mlp_lr = QDoubleSpinBox()
        self.mlp_lr.setDecimals(6)
        self.mlp_lr.setRange(1e-5, 1e-1)
        self.mlp_lr.setSingleStep(1e-4)
        self.mlp_lr.setValue(3e-4)

        self.mlp_max_iter = QSpinBox()
        self.mlp_max_iter.setRange(100, 20000)
        self.mlp_max_iter.setValue(6000)

        form.addRow("Hidden layers:", self.mlp_layers)
        form.addRow("Alpha:", self.mlp_alpha)
        form.addRow("Learning rate:", self.mlp_lr)
        form.addRow("Max iterations:", self.mlp_max_iter)
        outer.addLayout(form)
        outer.addStretch()

        self.mlp_complexity_slider.valueChanged.connect(self._on_mlp_complexity_changed)
        return tab

    def _on_mlp_complexity_changed(self, value):
        lvl = self._MLP_COMPLEXITY[value - 1]
        self.mlp_layers.setText(lvl[0])
        self.mlp_alpha.setValue(lvl[1])
        self.mlp_lr.setValue(lvl[2])
        self.mlp_max_iter.setValue(lvl[3])
        self.mlp_complexity_label.setText(f"Level {value} → Layers: {lvl[0]}")

    # SVR complexity levels: (C, epsilon)
    _SVR_COMPLEXITY = [
        (0.1,   0.5),
        (0.5,   0.2),
        (1.0,   0.1),
        (5.0,   0.05),
        (10.0,  0.01),
        (50.0,  0.005),
        (100.0, 0.001),
        (500.0, 0.0005),
        (1000.0,0.0001),
        (5000.0,0.00001),
    ]

    def create_tab_svr(self):
        tab = QWidget()
        outer = QVBoxLayout(tab)

        cplx_group = QGroupBox("Model Complexity")
        cplx_layout = QVBoxLayout(cplx_group)
        row = QHBoxLayout()
        row.addWidget(QLabel("Simple"))
        self.svr_complexity_slider = QSlider(Qt.Horizontal)
        self.svr_complexity_slider.setRange(1, 10)
        self.svr_complexity_slider.setValue(7)
        self.svr_complexity_slider.setTickPosition(QSlider.TicksBelow)
        self.svr_complexity_slider.setTickInterval(1)
        row.addWidget(self.svr_complexity_slider)
        row.addWidget(QLabel("Complex"))
        cplx_layout.addLayout(row)
        self.svr_complexity_label = QLabel("Level 7 → C: 100.0")
        self.svr_complexity_label.setAlignment(Qt.AlignCenter)
        cplx_layout.addWidget(self.svr_complexity_label)
        outer.addWidget(cplx_group)

        form = QFormLayout()

        self.svr_c = QDoubleSpinBox()
        self.svr_c.setRange(0.01, 10000.0)
        self.svr_c.setValue(100.0)

        self.svr_epsilon = QDoubleSpinBox()
        self.svr_epsilon.setDecimals(6)
        self.svr_epsilon.setRange(1e-6, 5.0)
        self.svr_epsilon.setValue(0.001)

        self.svr_gamma = QComboBox()
        self.svr_gamma.addItems(["scale", "auto"])
        self.svr_gamma.setCurrentText("scale")

        form.addRow("C:", self.svr_c)
        form.addRow("Epsilon:", self.svr_epsilon)
        form.addRow("Gamma:", self.svr_gamma)
        outer.addLayout(form)
        outer.addStretch()

        self.svr_complexity_slider.valueChanged.connect(self._on_svr_complexity_changed)
        return tab

    def _on_svr_complexity_changed(self, value):
        lvl = self._SVR_COMPLEXITY[value - 1]
        self.svr_c.setValue(lvl[0])
        self.svr_epsilon.setValue(lvl[1])
        self.svr_complexity_label.setText(f"Level {value} → C: {lvl[0]}")


    def _get_current_decision_weights(self):
        if not hasattr(self, "decision_weight_sliders"):
            return dict(DEFAULT_DECISION_WEIGHTS)

        raw = {key: float(slider.value()) for key, slider in self.decision_weight_sliders.items()}
        total = sum(raw.values())
        if total <= 0.0:
            return dict(DEFAULT_DECISION_WEIGHTS)
        return {key: value / total for key, value in raw.items()}

    def _reset_decision_weights(self):
        if not hasattr(self, "decision_weight_sliders"):
            return
        for key, value in DEFAULT_DECISION_WEIGHTS.items():
            self.decision_weight_sliders[key].setValue(int(round(value * 100)))

    def _rank_methods_with_weights(self, methods, weights):
        mse_norm = self._normalize_metric_dict({m["method"]: m["mse"] for m in methods})
        mae_norm = self._normalize_metric_dict({m["method"]: m["mae"] for m in methods})
        corr_norm = self._normalize_metric_dict({m["method"]: m["correlation"] for m in methods}, reverse=True)
        linearity_norm = self._normalize_metric_dict({m["method"]: m["extrapolation_linearity_r2"] for m in methods}, reverse=True)
        ops_norm = self._normalize_metric_dict({m["method"]: (m.get("prediction_ops") or 0) for m in methods})
        interpret_norm = self._normalize_metric_dict({m["method"]: m.get("interpretability_score", 0.5) for m in methods}, reverse=True)

        combined_scores = {}
        for method in methods:
            name = method["method"]
            accuracy_comp = (mse_norm.get(name, 0.0) + mae_norm.get(name, 0.0) + corr_norm.get(name, 0.0)) / 3.0
            combined_scores[name] = (
                weights.get("accuracy", 0.0) * accuracy_comp
                + weights.get("linearity", 0.0) * linearity_norm.get(name, 0.0)
                + weights.get("efficiency", 0.0) * ops_norm.get(name, 0.0)
                + weights.get("interpretability", 0.0) * interpret_norm.get(name, 0.0)
            )

        ranked_overall = sorted(methods, key=lambda item: combined_scores[item["method"]])
        return ranked_overall, combined_scores

    def _on_decision_weights_changed(self):
        weights = self._get_current_decision_weights()
        if hasattr(self, "decision_weight_value_labels"):
            for key, label in self.decision_weight_value_labels.items():
                label.setText(f"{weights.get(key, 0.0) * 100:.1f}%")
        self._update_decision_recommendation()

    def _update_decision_recommendation(self):
        if not hasattr(self, "decision_recommendation_text"):
            return

        if not self.results:
            self.decision_recommendation_text.setPlainText("No trained models yet. Train one or more methods to get a weighted recommendation.")
            return

        report = self._build_comparison_report()
        methods = report.get("methods", [])
        if not methods:
            self.decision_recommendation_text.setPlainText("No report methods available yet.")
            return

        weights = self._get_current_decision_weights()
        ranked_overall, combined_scores = self._rank_methods_with_weights(methods, weights)
        best = ranked_overall[0]
        second = ranked_overall[1] if len(ranked_overall) > 1 else None

        lines = []
        lines.append("Weighted recommendation")
        lines.append(f"Best model: {best['method']} (score={combined_scores[best['method']]:.4f}, lower is better)")
        if second is not None:
            lines.append(f"Second-best: {second['method']} (score={combined_scores[second['method']]:.4f})")
            lines.append(f"Gap: {combined_scores[second['method']] - combined_scores[best['method']]:.4f}")
        lines.append("")
        lines.append("Active normalized weights")
        lines.append(f"Accuracy: {weights['accuracy'] * 100:.1f}%")
        lines.append(f"Linearity: {weights['linearity'] * 100:.1f}%")
        lines.append(f"Numerical efficiency: {weights['efficiency'] * 100:.1f}%")
        lines.append(f"Interpretability: {weights['interpretability'] * 100:.1f}%")

        self.decision_recommendation_text.setPlainText("\n".join(lines))
    # GPR complexity levels: (length_scale, noise_level, restarts)
    _GPR_COMPLEXITY = [
        (5.0,  1.0,   0),
        (3.0,  0.5,   1),
        (2.0,  0.1,   1),
        (1.5,  0.05,  2),
        (1.0,  0.01,  2),
        (0.8,  0.005, 3),
        (0.5,  0.001, 3),
        (0.3,  0.001, 4),
        (0.2,  0.0001,5),
        (0.1,  0.0001,5),
    ]

    def create_tab_gpr(self):
        tab = QWidget()
        outer = QVBoxLayout(tab)

        cplx_group = QGroupBox("Model Complexity")
        cplx_layout = QVBoxLayout(cplx_group)
        row = QHBoxLayout()
        row.addWidget(QLabel("Simple"))
        self.gpr_complexity_slider = QSlider(Qt.Horizontal)
        self.gpr_complexity_slider.setRange(1, 10)
        self.gpr_complexity_slider.setValue(5)
        self.gpr_complexity_slider.setTickPosition(QSlider.TicksBelow)
        self.gpr_complexity_slider.setTickInterval(1)
        row.addWidget(self.gpr_complexity_slider)
        row.addWidget(QLabel("Complex"))
        cplx_layout.addLayout(row)
        self.gpr_complexity_label = QLabel("Level 5 → Length scale: 1.0")
        self.gpr_complexity_label.setAlignment(Qt.AlignCenter)
        cplx_layout.addWidget(self.gpr_complexity_label)
        outer.addWidget(cplx_group)

        form = QFormLayout()

        self.gpr_length_scale = QDoubleSpinBox()
        self.gpr_length_scale.setRange(0.01, 100.0)
        self.gpr_length_scale.setValue(1.0)

        self.gpr_noise = QDoubleSpinBox()
        self.gpr_noise.setDecimals(6)
        self.gpr_noise.setRange(1e-6, 10.0)
        self.gpr_noise.setValue(0.01)

        self.gpr_restarts = QSpinBox()
        self.gpr_restarts.setRange(0, 10)
        self.gpr_restarts.setValue(2)

        self.gpr_max_samples = QSpinBox()
        self.gpr_max_samples.setRange(100, 20000)
        self.gpr_max_samples.setValue(800)

        form.addRow("Length scale:", self.gpr_length_scale)
        form.addRow("Noise level:", self.gpr_noise)
        form.addRow("Optimizer restarts:", self.gpr_restarts)
        form.addRow("Max fit samples:", self.gpr_max_samples)
        outer.addLayout(form)
        outer.addStretch()

        self.gpr_complexity_slider.valueChanged.connect(self._on_gpr_complexity_changed)
        return tab

    def create_tab_decision_weights(self):
        tab = QWidget()
        outer = QVBoxLayout(tab)

        info = QLabel(
            "Adjust the weighting criteria for best-model recommendation. "
            "The recommendation updates immediately based on current trained methods."
        )
        info.setWordWrap(True)
        outer.addWidget(info)

        self.decision_weight_sliders = {}
        self.decision_weight_value_labels = {}

        slider_specs = [
            ("accuracy", "Accuracy (MSE/MAE/Corr)"),
            ("linearity", "Extrapolation linearity"),
            ("efficiency", "Numerical efficiency"),
            ("interpretability", "Interpretability"),
        ]

        for key, title in slider_specs:
            row = QHBoxLayout()
            row.addWidget(QLabel(title))

            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 100)
            slider.setTickPosition(QSlider.TicksBelow)
            slider.setTickInterval(10)
            slider.setValue(int(round(DEFAULT_DECISION_WEIGHTS[key] * 100)))
            slider.valueChanged.connect(self._on_decision_weights_changed)
            row.addWidget(slider, 1)

            value_label = QLabel("0.0%")
            value_label.setFixedWidth(55)
            row.addWidget(value_label)

            self.decision_weight_sliders[key] = slider
            self.decision_weight_value_labels[key] = value_label
            outer.addLayout(row)

        self.reset_decision_weights_btn = QPushButton("Reset to Equal Weights (25% each)")
        self.reset_decision_weights_btn.clicked.connect(self._reset_decision_weights)
        outer.addWidget(self.reset_decision_weights_btn)

        self.decision_recommendation_text = QTextEdit()
        self.decision_recommendation_text.setReadOnly(True)
        self.decision_recommendation_text.setMinimumHeight(150)
        outer.addWidget(self.decision_recommendation_text)

        self._on_decision_weights_changed()
        outer.addStretch()
        return tab

    def _on_gpr_complexity_changed(self, value):
        lvl = self._GPR_COMPLEXITY[value - 1]
        self.gpr_length_scale.setValue(lvl[0])
        self.gpr_noise.setValue(lvl[1])
        self.gpr_restarts.setValue(lvl[2])
        self.gpr_complexity_label.setText(f"Level {value} → Length scale: {lvl[0]}")

    def sync_method_combo_with_tab(self):
        active = self.tabs.tabText(self.tabs.currentIndex())
        idx = self.method_combo.findText(active)
        if idx >= 0:
            self.method_combo.setCurrentIndex(idx)

    def _update_cuts_visibility(self, plot_type):
        visible = plot_type == "Target Variable Cuts"
        self.cuts_label.setVisible(visible)
        self.cuts_spin.setVisible(visible)
        self.cut_variant_label.setVisible(visible)
        self.cut_variant_combo.setVisible(visible)

    def load_csv(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select CSV File",
            "",
            "CSV Files (*.csv);;All Files (*)",
        )
        if not file_path:
            return

        try:
            df = self._read_csv_3cols(file_path)
            df.columns = self.column_names
            self.raw_data = df.astype(float)
            self.current_file = file_path

            self._populate_model_formulation_controls()
            self._set_default_model_formulation()
            self._apply_model_formulation(show_message=False)

            self.file_label.setText(os.path.basename(file_path))

            self.train_selected_btn.setEnabled(True)
            self.train_all_btn.setEnabled(True)
            self.train_selected_action.setEnabled(True)
            self.train_all_action.setEnabled(True)
            self.export_report_all_action.setEnabled(False)
            self.export_report_latex_action.setEnabled(False)
            self.export_report_pdf_action.setEnabled(False)
            self.export_report_dual_action.setEnabled(False)
            self.export_report_json_action.setEnabled(False)
            self.export_report_csv_action.setEnabled(False)
            self.export_report_txt_action.setEnabled(False)
            self.export_hilomot_params_csv_action.setEnabled(False)
            self.export_surface_grid_action.setEnabled(False)

            self.status_label.setText("Status: data loaded")

            # Automatically display 3D data points after loading
            try:
                self.plot_training_data_3d()
                self.plot_combo.setCurrentText("Training Data 3D")
            except Exception:
                pass

            QMessageBox.information(self, "Success", "CSV loaded successfully.")

        except Exception as exc:
            QMessageBox.critical(self, "CSV Error", f"Failed to load CSV:\n{exc}")

    def _populate_model_formulation_controls(self):
        options = [
            ("Tilt angle = f(Shear force, Normal force)", "tilt_from_shear_normal"),
            ("Normal force = f(Shear force, Tilt angle)", "normal_from_shear_tilt"),
            ("Shear force = f(Normal force, Tilt angle)", "shear_from_normal_tilt"),
        ]
        self.model_formulation_combo.blockSignals(True)
        self.model_formulation_combo.clear()
        for text, key in options:
            self.model_formulation_combo.addItem(text, key)
        self.model_formulation_combo.setEnabled(True)
        self.model_formulation_combo.blockSignals(False)

    def _set_default_model_formulation(self):
        self.model_formulation_combo.blockSignals(True)
        idx = self.model_formulation_combo.findData("normal_from_shear_tilt")
        self.model_formulation_combo.setCurrentIndex(max(idx, 0))
        self.model_formulation_combo.blockSignals(False)

    def _on_model_formulation_changed(self):
        if self.raw_data is None:
            return
        try:
            self._apply_model_formulation(show_message=False)
            self._refresh_plot_after_formulation_change()
        except Exception as exc:
            QMessageBox.warning(self, "Model Formulation", f"Failed to apply formulation:\n{exc}")

    def _refresh_plot_after_formulation_change(self):
        if self.data is None:
            return
        if self.plot_combo.currentText() == "Training Data 3D":
            self.plot_training_data_3d()
            return
        # Other plot types depend on trained models that are invalidated by formulation changes.
        self.plot_combo.setCurrentText("Training Data 3D")
        self.plot_training_data_3d()

    def _formulation_definition(self, formulation_key):
        formulations = {
            "tilt_from_shear_normal": {
                "x1_col": "col2",
                "x2_col": "col3",
                "y_col": "col1",
                "x1_label": "Shear force",
                "x2_label": "Normal force",
                "y_label": "Tilt angle",
            },
            "normal_from_shear_tilt": {
                "x1_col": "col2",
                "x2_col": "col1",
                "y_col": "col3",
                "x1_label": "Shear force",
                "x2_label": "Tilt angle",
                "y_label": "Normal force",
            },
            "shear_from_normal_tilt": {
                "x1_col": "col3",
                "x2_col": "col1",
                "y_col": "col2",
                "x1_label": "Normal force",
                "x2_label": "Tilt angle",
                "y_label": "Shear force",
            },
        }
        if formulation_key not in formulations:
            raise ValueError("Unknown model formulation selected.")
        return formulations[formulation_key]

    def _all_formulation_keys(self):
        return [
            "tilt_from_shear_normal",
            "normal_from_shear_tilt",
            "shear_from_normal_tilt",
        ]

    def _xy_for_formulation(self, formulation_key):
        mapping = self._formulation_definition(formulation_key)
        X = np.column_stack(
            [
                self.raw_data[mapping["x1_col"]].values,
                self.raw_data[mapping["x2_col"]].values,
            ]
        )
        y = self.raw_data[mapping["y_col"]].values
        return X, y, mapping

    def _apply_model_formulation(self, show_message=False):
        formulation_key = self.model_formulation_combo.currentData()
        mapping = self._formulation_definition(formulation_key)

        df = pd.DataFrame(
            {
                "x1": self.raw_data[mapping["x1_col"]].values,
                "x2": self.raw_data[mapping["x2_col"]].values,
                "y": self.raw_data[mapping["y_col"]].values,
            }
        )
        self.data = df
        self.current_model_formulation = formulation_key
        self.axis_source_columns = {
            "x1": mapping["x1_col"],
            "x2": mapping["x2_col"],
            "y": mapping["y_col"],
        }
        self.axis_labels = {
            "x1": mapping["x1_label"],
            "x2": mapping["x2_label"],
            "y": mapping["y_label"],
        }
        self.results.clear()

        formula_text = self.model_formulation_combo.currentText()

        self.data_info.setText(
            f"Loaded {len(df)} samples\n"
            f"CSV schema: col1=Tilt angle, col2=Shear force, col3=Normal force\n"
            f"Model: {formula_text}\n"
            f"Y ({self.axis_labels['y']}) range: {df['y'].min():.4f} - {df['y'].max():.4f} [{mapping['y_col']}]\n"
            f"X1 ({self.axis_labels['x1']}) range: {df['x1'].min():.4f} - {df['x1'].max():.4f} [{mapping['x1_col']}]\n"
            f"X2 ({self.axis_labels['x2']}) range: {df['x2'].min():.4f} - {df['x2'].max():.4f} [{mapping['x2_col']}]"
        )

        self.export_report_all_action.setEnabled(False)
        self.export_report_latex_action.setEnabled(False)
        self.export_report_pdf_action.setEnabled(False)
        self.export_report_dual_action.setEnabled(False)
        self.export_report_json_action.setEnabled(False)
        self.export_report_csv_action.setEnabled(False)
        self.export_report_txt_action.setEnabled(False)
        self.export_hilomot_params_csv_action.setEnabled(False)
        self.export_surface_grid_action.setEnabled(False)
        self.status_label.setText("Status: formulation updated")

        if show_message:
            QMessageBox.information(self, "Success", "Model formulation applied.")

    def _x1_label(self):
        return self.axis_labels["x1"]

    def _x2_label(self):
        return self.axis_labels["x2"]

    def _y_label(self):
        return self.axis_labels["y"]

    def _read_csv_3cols(self, file_path):
        for delimiter in [";", ",", "\t"]:
            try:
                df = pd.read_csv(file_path, sep=delimiter, header=None, engine="python")
                if df.shape[1] == 3:
                    return df
            except Exception:
                pass

        df = pd.read_csv(file_path, header=None, engine="python")
        if df.shape[1] == 1:
            split_df = df[0].astype(str).str.split(r"[;,]", expand=True)
            if split_df.shape[1] == 3:
                return split_df

        raise ValueError("CSV must contain exactly 3 columns: col1=tilt angle, col2=shear force, col3=normal force.")

    def get_X_y(self):
        if self.data is None:
            raise ValueError("No data loaded")
        X = self.data[["x1", "x2"]].values
        y = self.data["y"].values
        return X, y

    def calculate_metrics(self, y_true, y_pred):
        mse = float(np.mean((y_true - y_pred) ** 2))
        mae = float(np.mean(np.abs(y_true - y_pred)))

        if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
            corr = 0.0
        else:
            corr = float(np.corrcoef(y_true, y_pred)[0, 1])

        denom = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = 0.0 if denom < 1e-12 else float(1 - np.sum((y_true - y_pred) ** 2) / denom)

        return {"mse": mse, "mae": mae, "correlation": corr, "r_squared": r2}

    def _run_cross_validation_sklearn(self, estimator, X, y):
        """Run k-fold CV for any sklearn-compatible estimator and return cv metrics dict."""
        from sklearn.model_selection import KFold
        from sklearn.base import clone
        n_folds = self.cv_folds_spin.value()
        n_folds = min(n_folds, len(X))
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

        mse_scores, mae_scores, r2_scores = [], [], []
        for train_idx, val_idx in kf.split(X):
            est = clone(estimator)
            est.fit(X[train_idx], y[train_idx])
            y_val_pred = est.predict(X[val_idx])
            fold_metrics = self.calculate_metrics(y[val_idx], y_val_pred)
            mse_scores.append(fold_metrics["mse"])
            mae_scores.append(fold_metrics["mae"])
            r2_scores.append(fold_metrics["r_squared"])

        return {
            "cv_mse_mean": float(np.mean(mse_scores)),
            "cv_mse_std": float(np.std(mse_scores)),
            "cv_mae_mean": float(np.mean(mae_scores)),
            "cv_mae_std": float(np.std(mae_scores)),
            "cv_r2_mean": float(np.mean(r2_scores)),
            "cv_r2_std": float(np.std(r2_scores)),
            "cv_folds": n_folds,
        }

    def _run_cross_validation_manual(self, method_factory, X, y):
        """Run k-fold CV for HILOMOT/LOLIMOT via a factory function that builds and fits the model."""
        from sklearn.model_selection import KFold
        n_folds = self.cv_folds_spin.value()
        n_folds = min(n_folds, len(X))
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

        mse_scores, mae_scores, r2_scores = [], [], []
        for train_idx, val_idx in kf.split(X):
            fold_model = method_factory()
            fold_model.fit(X[train_idx], y[train_idx])
            y_val_pred = fold_model.predict(X[val_idx])
            fold_metrics = self.calculate_metrics(y[val_idx], y_val_pred)
            mse_scores.append(fold_metrics["mse"])
            mae_scores.append(fold_metrics["mae"])
            r2_scores.append(fold_metrics["r_squared"])

        return {
            "cv_mse_mean": float(np.mean(mse_scores)),
            "cv_mse_std": float(np.std(mse_scores)),
            "cv_mae_mean": float(np.mean(mae_scores)),
            "cv_mae_std": float(np.std(mae_scores)),
            "cv_r2_mean": float(np.mean(r2_scores)),
            "cv_r2_std": float(np.std(r2_scores)),
            "cv_folds": n_folds,
        }

    def _safe_int(self, value, default=None):
        try:
            if value is None:
                return default
            return int(value)
        except (TypeError, ValueError):
            return default

    def _safe_float(self, value, default=0.0):
        try:
            if value is None:
                return default
            return float(value)
        except (TypeError, ValueError):
            return default

    def _compute_extrapolation_metrics(self, model):
        X, y = self.get_X_y()

        x1_min, x1_max = X[:, 0].min(), X[:, 0].max()
        x2_min, x2_max = X[:, 1].min(), X[:, 1].max()
        x1_span = max(x1_max - x1_min, 1e-6)
        x2_span = max(x2_max - x2_min, 1e-6)

        # Evaluate predictions on an expanded domain to assess extrapolation stability.
        x1_eval = np.linspace(x1_min - 0.25 * x1_span, x1_max + 0.25 * x1_span, 56)
        x2_eval = np.linspace(x2_min - 0.25 * x2_span, x2_max + 0.25 * x2_span, 56)
        x1g, x2g = np.meshgrid(x1_eval, x2_eval)
        Xg = np.column_stack([x1g.ravel(), x2g.ravel()])
        yg = np.asarray(model.predict(Xg), dtype=float)

        inside_mask = (
            (Xg[:, 0] >= x1_min)
            & (Xg[:, 0] <= x1_max)
            & (Xg[:, 1] >= x2_min)
            & (Xg[:, 1] <= x2_max)
        )
        outside_pred = yg[~inside_mask]

        y_min = float(np.min(y))
        y_max = float(np.max(y))
        y_range = max(y_max - y_min, float(np.std(y)), 1.0)
        allowed_margin = 0.15 * y_range
        lower_bound = y_min - allowed_margin
        upper_bound = y_max + allowed_margin

        if outside_pred.size == 0:
            return {
                "extrapolation_max_violation": 0.0,
                "extrapolation_mean_violation": 0.0,
                "extrapolation_span_ratio": 0.0,
                "extrapolation_score": 0.0,
                "extrapolation_linearity_r2": 1.0,
            }

        X_outside = Xg[~inside_mask]
        violation = np.maximum(lower_bound - outside_pred, 0.0) + np.maximum(outside_pred - upper_bound, 0.0)
        span_ratio = float((np.max(outside_pred) - np.min(outside_pred)) / y_range)
        max_violation = float(np.max(violation))
        mean_violation = float(np.mean(violation))
        score = float((0.7 * max_violation + 0.3 * mean_violation) / y_range + 0.15 * span_ratio)

        # Linearity check: fit a linear plane (intercept + x1 + x2) to the
        # extrapolation predictions. High R² means the model extrapolates linearly
        # (physically sensible). Low R² indicates erratic/nonlinear behaviour.
        if X_outside.shape[0] > 3:
            A_lin = np.column_stack([np.ones(len(X_outside)), X_outside])
            coeffs, _, _, _ = np.linalg.lstsq(A_lin, outside_pred, rcond=None)
            y_lin_fit = A_lin @ coeffs
            ss_tot = float(np.sum((outside_pred - np.mean(outside_pred)) ** 2))
            ss_res = float(np.sum((outside_pred - y_lin_fit) ** 2))
            linearity_r2 = float(max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 1.0)
        else:
            linearity_r2 = 1.0

        return {
            "extrapolation_max_violation": max_violation,
            "extrapolation_mean_violation": mean_violation,
            "extrapolation_span_ratio": span_ratio,
            "extrapolation_score": score,
            "extrapolation_linearity_r2": linearity_r2,
        }

    def _estimate_prediction_ops(self, method, model, metrics, X):
        """Estimate the number of floating-point operations (FLOPs) for a single prediction.

        This gives a relative measure of numerical / computational efficiency.
        Counts multiplications + additions + transcendental functions (exp counts as ~20 ops).

        HILOMOT / LOLIMOT
        -----------------
        For each leaf:
          - Gaussian membership / validity:
              per input dim: 1 subtract, 1 multiply (scale), 1 square  →  3 * n_in
              sum of squares + multiply by -0.5:                        →  n_in + 1
              exp (≈ 20 ops):                                           →  20
          - Linear local model  (intercept + n_in weights):             →  2 * n_in + 1
        Normalisation (weighted sum):                                   →  2 * n_leaves
        Total per leaf ≈ 5*n_in + 22, plus 2 per leaf for normalisation.

        MLP  (with StandardScaler prefix)
        ----------------------------------
        StandardScaler:  2 * n_in
        Per hidden/output layer with n_in_l → n_out_l neurons:
          MACs: n_in_l * n_out_l,  bias adds: n_out_l,  ReLU: n_out_l  →  3 * n_out_l + n_in_l * n_out_l

        SVR  (RBF kernel, with StandardScaler)
        ----------------------------------------
        StandardScaler:  2 * n_in
        Per support vector:
          diff + square per dim: 2 * n_in
          sum + gamma scale + exp (≈ 20):  n_in + 21
          alpha multiply:  1
        Final bias add + sum: n_sv

        GPR  (TensorFlow exact GP with RBF kernel and normalized inputs)
        -----------------------------------------------
        Same as SVR but over n_fit_samples training points; alpha dot product.
        """
        n_in = X.shape[1] if X.ndim == 2 else 1
        EXP_COST = 20  # transcendental function approximation cost in FLOPs

        try:
            if method in ("HILOMOT", "LOLIMOT"):
                n_leaves = metrics.get("n_leaves", 1)
                ops_validity_per_leaf = 3 * n_in + n_in + 1 + EXP_COST
                ops_linear_per_leaf   = 2 * n_in + 1
                ops_normalise         = 2 * n_leaves
                ops = n_leaves * (ops_validity_per_leaf + ops_linear_per_leaf) + ops_normalise

            elif method == "MLP":
                mlp = model[-1]  # MLPRegressor inside pipeline
                layer_sizes = (n_in,) + tuple(mlp.hidden_layer_sizes) + (1,)
                ops = 2 * n_in  # StandardScaler
                for i in range(len(layer_sizes) - 1):
                    n_in_l, n_out_l = layer_sizes[i], layer_sizes[i + 1]
                    ops += n_in_l * n_out_l + 2 * n_out_l  # MACs + bias + activation

            elif method == "SVR":
                svr = model[-1]
                n_sv = svr.support_vectors_.shape[0]
                ops_per_sv = 2 * n_in + n_in + 1 + EXP_COST + 1
                ops = 2 * n_in + n_sv * ops_per_sv + n_sv

            elif method == "GPR":
                n_fit = metrics.get("fit_samples") or len(X)
                ops_per_pt = 2 * n_in + n_in + 1 + EXP_COST + 1
                ops = 2 * n_in + n_fit * ops_per_pt + n_fit

            else:
                ops = 0

        except Exception:
            ops = 0

        return int(ops)

    def _estimate_interpretability_score(self, method, model, metrics, params, X):
        """Estimate interpretability on a 0..1 scale (higher is better)."""
        n_samples = max(int(len(X)), 1)

        try:
            if method == "LOLIMOT":
                n_leaves = max(int(metrics.get("n_leaves") or 1), 1)
                score = 0.95 / (1.0 + 0.04 * max(n_leaves - 1, 0))
            elif method == "HILOMOT":
                n_leaves = max(int(metrics.get("n_leaves") or 1), 1)
                oblique = bool(params.get("oblique", True))
                base = 0.82 if oblique else 0.90
                score = base / (1.0 + 0.045 * max(n_leaves - 1, 0))
            elif method == "SVR":
                n_sv = int(model[-1].support_vectors_.shape[0])
                ratio = n_sv / float(n_samples)
                score = 0.80 * (1.0 - min(max(ratio, 0.0), 1.0)) + 0.12
            elif method == "GPR":
                n_fit = int(metrics.get("fit_samples") or n_samples)
                ratio = n_fit / float(n_samples)
                score = 0.75 * (1.0 - min(max(ratio, 0.0), 1.0)) + 0.18
            elif method == "MLP":
                n_in = X.shape[1] if X.ndim == 2 else 1
                mlp = model[-1]
                layers = (n_in,) + tuple(mlp.hidden_layer_sizes) + (1,)
                param_count = 0
                for i in range(len(layers) - 1):
                    param_count += (layers[i] + 1) * layers[i + 1]
                score = 1.0 / (1.0 + 0.30 * np.log10(max(param_count, 10)))
            else:
                score = 0.5
        except Exception:
            score = 0.5

        return float(np.clip(score, 0.05, 1.0))

    def _normalize_metric_dict(self, values_by_method, reverse=False):
        values = list(values_by_method.values())
        if not values:
            return {}
        v_min = min(values)
        v_max = max(values)
        if abs(v_max - v_min) < 1e-12:
            return {key: 0.0 for key in values_by_method}

        normalized = {}
        for key, value in values_by_method.items():
            score = (value - v_min) / (v_max - v_min)
            normalized[key] = 1.0 - score if reverse else score
        return normalized

    def _format_params_summary(self, params):
        if not params:
            return "-"
        return ", ".join(f"{key}={value}" for key, value in params.items())

    def _count_leaves(self, node):
        if node.is_leaf:
            return 1
        return self._count_leaves(node.left) + self._count_leaves(node.right)

    def _parse_mlp_layers(self):
        raw = self.mlp_layers.text().strip()
        if not raw:
            return (256, 128, 64)
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        layers = tuple(int(p) for p in parts)
        if not layers:
            raise ValueError("MLP layers must not be empty.")
        return layers

    def train_active_method(self):
        if self.data is None:
            QMessageBox.warning(self, "Warning", "Please load CSV first.")
            return
        method = self.tabs.tabText(self.tabs.currentIndex())
        if method not in METHODS:
            method = self.method_combo.currentText()
        if method not in METHODS:
            QMessageBox.warning(self, "Warning", "Please select a method tab (HILOMOT/LOLIMOT/MLP/SVR/GPR).")
            return
        self.train_method(method)

    def train_all_methods(self):
        if self.data is None:
            QMessageBox.warning(self, "Warning", "Please load CSV first.")
            return

        if self.compare_formulations_check.isChecked():
            self._train_all_formulations_compare()
            return

        from PyQt5.QtWidgets import QProgressDialog

        progress = QProgressDialog("Training methods...", "Cancel", 0, len(METHODS), self)
        progress.setWindowTitle("Training")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)

        failed = []
        self._set_training_ui_enabled(False)
        try:
            for i, method in enumerate(METHODS):
                if progress.wasCanceled():
                    break
                progress.setLabelText(f"Training {method}...")
                progress.setValue(i)
                QApplication.processEvents()
                try:
                    self._train_method_impl(method, show_message=False)
                except Exception as exc:
                    failed.append((method, str(exc)))
            progress.setValue(len(METHODS))
        finally:
            self._set_training_ui_enabled(True)

        self.update_metrics_display()

        trained_methods = [m for m in METHODS if m in self.results]
        if trained_methods:
            self.plot_evaluation_bars(trained_methods, normalized=True)

        if failed:
            details = "\n".join([f"- {m}: {msg}" for m, msg in failed])
            QMessageBox.warning(self, "Partial Success", f"Some methods failed:\n{details}")
        elif not progress.wasCanceled():
            QMessageBox.information(self, "Success", "All methods trained successfully.")

    def _train_all_formulations_compare(self):
        """Train all methods for every model formulation and suggest the best one by mean R².

        R² is scale-independent and thus valid for comparing formulations whose y-variables
        have different units and value ranges (MSE would always favour the formula with the
        smallest y values).
        """
        if self.raw_data is None:
            QMessageBox.warning(self, "Warning", "Please load CSV first.")
            return

        formulation_keys = self._all_formulation_keys()
        # Remember original formulation to restore if user declines switching
        original_key = self.current_model_formulation

        results_by_formulation = {}  # key -> {"mse_values": [...], "failed": [...]}

        for fkey in formulation_keys:
            fdef = self._formulation_definition(fkey)
            label = f"{fdef['y_label']} = f({fdef['x1_label']}, {fdef['x2_label']})"
            self.status_label.setText(f"Status: Formel '{label}' – Daten vorbereiten …")
            QApplication.processEvents()

            # Switch formulation silently
            idx = self.model_formulation_combo.findData(fkey)
            self.model_formulation_combo.blockSignals(True)
            self.model_formulation_combo.setCurrentIndex(max(idx, 0))
            self.model_formulation_combo.blockSignals(False)
            self._apply_model_formulation(show_message=False)

            r2_values = []
            failed = []
            for method in METHODS:
                self.status_label.setText(f"Status: Formel '{label}' – trainiere {method} …")
                QApplication.processEvents()
                try:
                    self.train_method(method, show_message=False)
                    r2_values.append(self.results[method]["metrics"]["r_squared"])
                except Exception as exc:
                    failed.append((method, str(exc)))

            results_by_formulation[fkey] = {
                "label": label,
                "r2_values": r2_values,
                "mean_r2": float(np.mean(r2_values)) if r2_values else float("-inf"),
                "failed": failed,
            }

        # Determine best formulation by highest mean R² (scale-independent)
        best_key = max(results_by_formulation, key=lambda k: results_by_formulation[k]["mean_r2"])
        best_info = results_by_formulation[best_key]

        # Build result summary
        lines = ["Ergebnisse der Formelvergleich-Analyse (Kriterium: R²):\n"]
        for fkey in formulation_keys:
            info = results_by_formulation[fkey]
            marker = " ◀ BESTE" if fkey == best_key else ""
            lines.append(f"  {info['label']}{marker}")
            lines.append(f"    Mittleres R²: {info['mean_r2']:.6f}")
            for m, r2 in zip(METHODS, info["r2_values"]):
                lines.append(f"    {m}: R² = {r2:.6f}")
            if info["failed"]:
                lines.append(f"    Fehlgeschlagen: {', '.join(m for m, _ in info['failed'])}")
            lines.append("")

        lines.append(f"Empfehlung: '{best_info['label']}' (mittleres R² = {best_info['mean_r2']:.6f})")

        summary_text = "\n".join(lines)

        # Ask user whether to apply the best formulation
        msg = QMessageBox(self)
        msg.setWindowTitle("Formelvergleich abgeschlossen")
        msg.setText(f"Beste Formel: <b>{best_info['label']}</b><br>"
                    f"Mittleres R²: {best_info['mean_r2']:.6f}<br><br>"
                    "Soll auf diese Formel umgeschaltet und neu trainiert werden?")
        msg.setDetailedText(summary_text)
        msg.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        msg.setDefaultButton(QMessageBox.Yes)
        reply = msg.exec_()

        if reply == QMessageBox.Yes:
            # Switch to best and train once more so GUI state is consistent
            idx = self.model_formulation_combo.findData(best_key)
            self.model_formulation_combo.blockSignals(True)
            self.model_formulation_combo.setCurrentIndex(max(idx, 0))
            self.model_formulation_combo.blockSignals(False)
            self._apply_model_formulation(show_message=False)
            failed = []
            for method in METHODS:
                self.status_label.setText(f"Status: Beste Formel – trainiere {method} …")
                QApplication.processEvents()
                try:
                    self.train_method(method, show_message=False)
                except Exception as exc:
                    failed.append((method, str(exc)))
            self.update_metrics_display()
            trained_methods = [m for m in METHODS if m in self.results]
            if trained_methods:
                self.plot_evaluation_bars(trained_methods, normalized=True)
            self.status_label.setText(f"Status: Beste Formel '{best_info['label']}' (R²={best_info['mean_r2']:.4f}) aktiv.")
            if failed:
                details = "\n".join([f"- {m}: {msg_}" for m, msg_ in failed])
                QMessageBox.warning(self, "Teilerfolg", f"Einige Methoden fehlgeschlagen:\n{details}")
        else:
            # Restore original formulation
            idx = self.model_formulation_combo.findData(original_key)
            self.model_formulation_combo.blockSignals(True)
            self.model_formulation_combo.setCurrentIndex(max(idx, 0))
            self.model_formulation_combo.blockSignals(False)
            self._apply_model_formulation(show_message=False)
            # Retrain with original formulation to restore self.results
            for method in METHODS:
                try:
                    self.train_method(method, show_message=False)
                except Exception:
                    pass
            self.update_metrics_display()
            self.status_label.setText(f"Status: Originalformel '{original_key}' wiederhergestellt.")

    def _set_training_ui_enabled(self, enabled: bool):
        """Enable or disable all training-related buttons and actions."""
        self.train_selected_btn.setEnabled(enabled)
        self.train_all_btn.setEnabled(enabled)
        self.train_selected_action.setEnabled(enabled)
        self.train_all_action.setEnabled(enabled)

    def train_method(self, method, show_message=True):
        if self.data is None:
            QMessageBox.warning(self, "Warning", "Please load CSV first.")
            return

        self._set_training_ui_enabled(False)
        QApplication.processEvents()
        try:
            self._train_method_impl(method, show_message=show_message)
        finally:
            self._set_training_ui_enabled(True)

    def _train_method_impl(self, method, show_message=True):
        X, y = self.get_X_y()
        self.status_label.setText(f"Status: training {method}...")
        QApplication.processEvents()

        if method == "HILOMOT":
            def _hilo_factory():
                return Hilomot(
                    max_leafs=self.hilo_max_leafs.value(),
                    min_samples_per_leaf=self.hilo_min_samples.value(),
                    smoothness=self.hilo_smoothness.value(),
                    demanded_membership_value=self.hilo_membership.value(),
                    oblique=self.hilo_oblique.isChecked(),
                )
            model = _hilo_factory()
            model.fit(X, y)
            y_pred = model.predict(X)
            metrics = self.calculate_metrics(y, y_pred)
            metrics["n_leaves"] = self._count_leaves(model.root)
            self.status_label.setText("Status: HILOMOT cross-validation...")
            QApplication.processEvents()
            cv = self._run_cross_validation_manual(_hilo_factory, X, y)
            metrics.update(cv)
            partition = True

        elif method == "LOLIMOT":
            def _lolo_factory():
                return Lolimot(
                    max_leafs=self.lolo_max_leafs.value(),
                    min_samples_per_leaf=self.lolo_min_samples.value(),
                    smoothness=self.lolo_smoothness.value(),
                    demanded_membership_value=self.lolo_membership.value(),
                    oblique=False,
                )
            model = _lolo_factory()
            model.fit(X, y)
            y_pred = model.predict(X)
            metrics = self.calculate_metrics(y, y_pred)
            metrics["n_leaves"] = self._count_leaves(model.root)
            self.status_label.setText("Status: LOLIMOT cross-validation...")
            QApplication.processEvents()
            cv = self._run_cross_validation_manual(_lolo_factory, X, y)
            metrics.update(cv)
            partition = True

        elif method == "MLP":
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.neural_network import MLPRegressor
            model = make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=self._parse_mlp_layers(),
                    activation="relu",
                    solver="adam",
                    alpha=self.mlp_alpha.value(),
                    learning_rate_init=self.mlp_lr.value(),
                    max_iter=self.mlp_max_iter.value(),
                    random_state=42,
                    early_stopping=False,
                    tol=1e-6,
                ),
            )
            model.fit(X, y)
            y_pred = model.predict(X)
            metrics = self.calculate_metrics(y, y_pred)
            self.status_label.setText("Status: MLP cross-validation...")
            QApplication.processEvents()
            cv = self._run_cross_validation_sklearn(model, X, y)
            metrics.update(cv)
            partition = False

        elif method == "SVR":
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.svm import SVR
            model = make_pipeline(
                StandardScaler(),
                SVR(
                    kernel="rbf",
                    C=self.svr_c.value(),
                    gamma=self.svr_gamma.currentText(),
                    epsilon=self.svr_epsilon.value(),
                ),
            )
            model.fit(X, y)
            y_pred = model.predict(X)
            metrics = self.calculate_metrics(y, y_pred)
            self.status_label.setText("Status: SVR cross-validation...")
            QApplication.processEvents()
            cv = self._run_cross_validation_sklearn(model, X, y)
            metrics.update(cv)
            partition = False

        elif method == "GPR":
            n_max = self.gpr_max_samples.value()
            if len(X) > n_max:
                rng = np.random.default_rng(42)
                idx = rng.choice(len(X), size=n_max, replace=False)
                X_fit = X[idx]
                y_fit = y[idx]
            else:
                X_fit = X
                y_fit = y

            def _gpr_factory():
                return TensorFlowGaussianProcessRegressor(
                    length_scale=self.gpr_length_scale.value(),
                    noise_level=self.gpr_noise.value(),
                    n_restarts_optimizer=self.gpr_restarts.value(),
                    normalize_y=True,
                    random_state=42,
                )

            model = _gpr_factory()
            try:
                model.fit(X_fit, y_fit)
            except ImportError as exc:
                self.status_label.setText("Status: GPR unavailable (TensorFlow missing).")
                QMessageBox.critical(self, "TensorFlow Required", str(exc))
                return
            y_pred = model.predict(X)
            metrics = self.calculate_metrics(y, y_pred)
            metrics["fit_samples"] = int(len(X_fit))
            metrics["backend"] = "tensorflow"
            self.status_label.setText("Status: GPR cross-validation...")
            QApplication.processEvents()
            cv = self._run_cross_validation_manual(_gpr_factory, X_fit, y_fit)
            metrics.update(cv)
            partition = False

        else:
            raise ValueError(f"Unknown method: {method}")

        method_params = self._collect_method_params(method)
        metrics["method"] = method
        metrics["prediction_ops"] = self._estimate_prediction_ops(method, model, metrics, X)
        metrics["interpretability_score"] = self._estimate_interpretability_score(method, model, metrics, method_params, X)
        self.results[method] = {
            "model": model,
            "y_pred": y_pred,
            "metrics": metrics,
            "params": method_params,
            "partition": partition,
        }

        self.export_report_all_action.setEnabled(True)
        self.export_report_latex_action.setEnabled(True)
        self.export_report_pdf_action.setEnabled(True)
        self.export_report_dual_action.setEnabled(True)
        self.export_report_json_action.setEnabled(True)
        self.export_report_csv_action.setEnabled(True)
        self.export_report_txt_action.setEnabled(True)
        self.export_hilomot_params_csv_action.setEnabled("HILOMOT" in self.results)
        self.export_surface_grid_action.setEnabled(True)

        self.status_label.setText(f"Status: {method} training complete")
        self.update_metrics_display()

        if show_message:
            QMessageBox.information(self, "Training Complete", f"{method} trained successfully.")

    def update_metrics_display(self):
        if not self.results:
            self.metrics_text.setPlainText("No trained models yet.")
            return

        lines = ["Model Performance:"]
        for method in METHODS:
            if method not in self.results:
                continue
            m = self.results[method]["metrics"]
            lines.append(
                f"\n[{method}] MSE={m['mse']:.6f}, MAE={m['mae']:.6f}, Corr={m['correlation']:.6f}, R²={m['r_squared']:.6f}"
            )
            if m.get("n_leaves") is not None:
                lines.append(f"  Local models (leaves): {m['n_leaves']}")
            if m.get("fit_samples") is not None:
                lines.append(f"  GPR fit samples: {m['fit_samples']}")
            if m.get("cv_mse_mean") is not None:
                folds = m.get("cv_folds", "?")
                lines.append(
                    f"  CV ({folds}-fold): MSE={m['cv_mse_mean']:.6f}\u00b1{m['cv_mse_std']:.6f}, "
                    f"R\u00b2={m['cv_r2_mean']:.6f}\u00b1{m['cv_r2_std']:.6f}"
                )
            if m.get("extrapolation_linearity_r2") is not None:
                lines.append(f"  Extrap. linearity R\u00b2={m['extrapolation_linearity_r2']:.4f}")
            if m.get("prediction_ops") is not None:
                lines.append(f"  Pred. ops (FLOPs est.): {m['prediction_ops']:,}")
            if m.get("interpretability_score") is not None:
                lines.append(f"  Interpretability score={m['interpretability_score']:.3f} (higher is better)")

        self.metrics_text.setPlainText("\n".join(lines))
        self._update_decision_recommendation()

    def _collect_method_params(self, method):
        if method == "HILOMOT":
            return {
                "max_leafs": self.hilo_max_leafs.value(),
                "min_samples_per_leaf": self.hilo_min_samples.value(),
                "smoothness": self.hilo_smoothness.value(),
                "demanded_membership_value": self.hilo_membership.value(),
                "oblique": self.hilo_oblique.isChecked(),
            }

        if method == "LOLIMOT":
            return {
                "max_leafs": self.lolo_max_leafs.value(),
                "min_samples_per_leaf": self.lolo_min_samples.value(),
                "smoothness": self.lolo_smoothness.value(),
                "demanded_membership_value": self.lolo_membership.value(),
                "oblique": False,
            }

        if method == "MLP":
            return {
                "hidden_layer_sizes": self.mlp_layers.text().strip(),
                "alpha": self.mlp_alpha.value(),
                "learning_rate_init": self.mlp_lr.value(),
                "max_iter": self.mlp_max_iter.value(),
            }

        if method == "SVR":
            return {
                "kernel": "rbf",
                "C": self.svr_c.value(),
                "gamma": self.svr_gamma.currentText(),
                "epsilon": self.svr_epsilon.value(),
            }

        if method == "GPR":
            return {
                "backend": "tensorflow",
                "length_scale": self.gpr_length_scale.value(),
                "noise_level": self.gpr_noise.value(),
                "n_restarts_optimizer": self.gpr_restarts.value(),
                "max_fit_samples": self.gpr_max_samples.value(),
            }

        return {}

    def _build_comparison_report(self):
        if self.data is None:
            raise ValueError("No data loaded.")
        if not self.results:
            raise ValueError("No trained methods available.")

        report_methods = []
        for method in METHODS:
            if method not in self.results:
                continue
            entry = self.results[method]
            metrics = entry.get("metrics", {})
            extrapolation = self._compute_extrapolation_metrics(entry["model"])
            report_methods.append(
                {
                    "method": method,
                    "mse": self._safe_float(metrics.get("mse", 0.0), default=0.0),
                    "mae": self._safe_float(metrics.get("mae", 0.0), default=0.0),
                    "correlation": self._safe_float(metrics.get("correlation", 0.0), default=0.0),
                    "r_squared": self._safe_float(metrics.get("r_squared", 0.0), default=0.0),
                    "n_leaves": self._safe_int(metrics.get("n_leaves"), default=None),
                    "fit_samples": self._safe_int(metrics.get("fit_samples"), default=None),
                    "cv_mse_mean": self._safe_float(metrics.get("cv_mse_mean"), default=None),
                    "cv_mse_std": self._safe_float(metrics.get("cv_mse_std"), default=None),
                    "cv_r2_mean": self._safe_float(metrics.get("cv_r2_mean"), default=None),
                    "cv_r2_std": self._safe_float(metrics.get("cv_r2_std"), default=None),
                    "cv_folds": self._safe_int(metrics.get("cv_folds"), default=None),
                    "extrapolation_max_violation": self._safe_float(extrapolation.get("extrapolation_max_violation", 0.0), default=0.0),
                    "extrapolation_mean_violation": self._safe_float(extrapolation.get("extrapolation_mean_violation", 0.0), default=0.0),
                    "extrapolation_span_ratio": self._safe_float(extrapolation.get("extrapolation_span_ratio", 0.0), default=0.0),
                    "extrapolation_score": self._safe_float(extrapolation.get("extrapolation_score", 0.0), default=0.0),
                    "extrapolation_linearity_r2": self._safe_float(extrapolation.get("extrapolation_linearity_r2", 1.0), default=1.0),
                    "prediction_ops": self._safe_int(metrics.get("prediction_ops"), default=None),
                    "interpretability_score": self._safe_float(metrics.get("interpretability_score"), default=0.5),
                    "params": entry.get("params", {}),
                }
            )

        ranking_mse = [m["method"] for m in sorted(report_methods, key=lambda x: x["mse"])]
        ranking_r2 = [m["method"] for m in sorted(report_methods, key=lambda x: x["r_squared"], reverse=True)]
        ranking_extrapolation = [m["method"] for m in sorted(report_methods, key=lambda x: x["extrapolation_score"])]
        ranking_linearity = [m["method"] for m in sorted(report_methods, key=lambda x: x["extrapolation_linearity_r2"], reverse=True)]
        ranking_ops = [m["method"] for m in sorted(report_methods, key=lambda x: (x["prediction_ops"] or 0))]
        ranking_interpretability = [m["method"] for m in sorted(report_methods, key=lambda x: x["interpretability_score"], reverse=True)]

        mse_norm = self._normalize_metric_dict({m["method"]: m["mse"] for m in report_methods})
        mae_norm = self._normalize_metric_dict({m["method"]: m["mae"] for m in report_methods})
        corr_norm = self._normalize_metric_dict({m["method"]: m["correlation"] for m in report_methods}, reverse=True)
        accuracy_score = {}
        for m in report_methods:
            name = m["method"]
            accuracy_score[name] = (mse_norm.get(name, 0.0) + mae_norm.get(name, 0.0) + corr_norm.get(name, 0.0)) / 3.0
        ranking_accuracy = [k for k, _ in sorted(accuracy_score.items(), key=lambda kv: kv[1])]

        report = {
            "metadata": {
                "report_type": "LMNTool Method Comparison",
                "created_at": datetime.now().isoformat(),
                "data_file": self.current_file,
                "n_samples": int(len(self.data)),
                "columns": ["y", "x1", "x2"],
                "axis_labels": {
                    "y": self._y_label(),
                    "x1": self._x1_label(),
                    "x2": self._x2_label(),
                },
                "axis_source_columns": {
                    "y": self.axis_source_columns.get("y"),
                    "x1": self.axis_source_columns.get("x1"),
                    "x2": self.axis_source_columns.get("x2"),
                },
                "fixed_csv_schema": {
                    "col1": "Tilt angle",
                    "col2": "Shear force",
                    "col3": "Normal force",
                },
                "model_formulation": self.model_formulation_combo.currentText() if hasattr(self, "model_formulation_combo") else None,
            },
            "summary": {
                "trained_methods": [m["method"] for m in report_methods],
                "best_by_mse": ranking_mse[0] if ranking_mse else None,
                "best_by_r_squared": ranking_r2[0] if ranking_r2 else None,
                "best_by_extrapolation": ranking_extrapolation[0] if ranking_extrapolation else None,
                "best_by_linearity": ranking_linearity[0] if ranking_linearity else None,
                "best_by_ops": ranking_ops[0] if ranking_ops else None,
                "best_by_interpretability": ranking_interpretability[0] if ranking_interpretability else None,
                "best_by_accuracy": ranking_accuracy[0] if ranking_accuracy else None,
                "ranking_by_mse": ranking_mse,
                "ranking_by_r_squared": ranking_r2,
                "ranking_by_extrapolation": ranking_extrapolation,
                "ranking_by_linearity": ranking_linearity,
                "ranking_by_ops": ranking_ops,
                "ranking_by_interpretability": ranking_interpretability,
                "ranking_by_accuracy": ranking_accuracy,
            },
            "methods": report_methods,
        }
        return report

    def _report_rows_for_csv(self, report):
        rows = []
        for method in report["methods"]:
            row = {
                "method": method["method"],
                "mse": method["mse"],
                "mae": method["mae"],
                "correlation": method["correlation"],
                "r_squared": method["r_squared"],
                "n_leaves": method["n_leaves"],
                "fit_samples": method["fit_samples"],
                "extrapolation_score": method["extrapolation_score"],
                "extrapolation_max_violation": method["extrapolation_max_violation"],
                "interpretability_score": method.get("interpretability_score"),
                "params": json.dumps(method.get("params", {}), ensure_ascii=False),
            }
            rows.append(row)
        return rows

    def _escape_latex(self, value):
        s = str(value)
        replacements = {
            "\\": r"\textbackslash{}",
            "&": r"\&",
            "%": r"\%",
            "$": r"\$",
            "#": r"\#",
            "_": r"\_",
            "{": r"\{",
            "}": r"\}",
            "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}",
        }
        for old, new in replacements.items():
            s = s.replace(old, new)
        return s

    def _generate_best_model_assessment(self, report, weights=None):
        """Generate a detailed assessment of the best model with reasoning.
        
        If weights are not provided, uses current decision weights or defaults.
        """
        if not report["methods"]:
            return "No models trained for assessment."

        methods = report["methods"]
        summary = report["summary"]
        assessment_lines = []

        if weights is None:
            weights = self._get_current_decision_weights()
        ranked_overall, combined_scores = self._rank_methods_with_weights(methods, weights)
        best_overall_data = ranked_overall[0]
        best_overall = best_overall_data["method"]
        best_acc_method = summary.get("best_by_accuracy")
        best_extrap_method = summary.get("best_by_extrapolation")
        best_linearity_method = summary.get("best_by_linearity")
        best_ops_method = summary.get("best_by_ops")
        best_interpret_method = summary.get("best_by_interpretability")

        # Build weight description
        weight_desc = ", ".join([
            f"accuracy {weights['accuracy']*100:.0f}%",
            f"linearity {weights['linearity']*100:.0f}%",
            f"efficiency {weights['efficiency']*100:.0f}%",
            f"interpretability {weights['interpretability']*100:.0f}%",
        ])

        reason = (
            f"${best_overall}$ offers the best weighted compromise (weights: {weight_desc}): "
            f"MSE = {best_overall_data['mse']:.6f}, MAE = {best_overall_data['mae']:.6f}, "
            f"Corr = {best_overall_data['correlation']:.6f}, "
            f"extrapolation linearity $R^2$ = {best_overall_data['extrapolation_linearity_r2']:.4f}, "
            f"prediction ops $\\approx$ {best_overall_data.get('prediction_ops', 0):,}, "
            f"interpretability = {best_overall_data.get('interpretability_score', 0.5):.3f}."
        )

        if best_overall != best_acc_method:
            assessment_lines.append(
                f"\\item \\textbf{{Trade-off between criteria}}: "
                f"Best by accuracy (MSE+MAE+Corr): ${best_acc_method}$, "
                f"best by extrapolation linearity: ${best_linearity_method}$, "
                f"most efficient (ops): ${best_ops_method}$, "
                f"most interpretable: ${best_interpret_method}$."
            )

        assessment_lines.append(f"\\item \\textbf{{Best Model}}: ${best_overall}$")
        assessment_lines.append(f"\\item \\textbf{{Reasoning}}: {reason}")
        assessment_lines.append(
            f"\\item \\textbf{{Extrapolation behaviour}}: "
            f"Maximum violation = {best_overall_data['extrapolation_max_violation']:.6f}, "
            f"mean violation = {best_overall_data['extrapolation_mean_violation']:.6f}, "
            f"span ratio = {best_overall_data['extrapolation_span_ratio']:.6f}."
        )
        assessment_lines.append(
            f"\\item \\textbf{{Extrapolation linearity ($R^2$ of linear plane fit)}}: "
            f"{best_overall_data['extrapolation_linearity_r2']:.4f} "
            + ("(good -- predictions follow a near-linear trend outside training domain)." if best_overall_data['extrapolation_linearity_r2'] >= 0.90
               else "(moderate -- some nonlinear drift outside training domain)." if best_overall_data['extrapolation_linearity_r2'] >= 0.70
               else "(poor -- highly nonlinear behaviour outside training domain, use with caution).")
        )
        ops = best_overall_data.get("prediction_ops")
        ops_best = best_ops_method or best_overall
        assessment_lines.append(
            f"\\item \\textbf{{Numerical efficiency (FLOPs per prediction)}}: "
            + (f"$\\approx${ops:,} ops for ${best_overall}$. " if ops else "")
            + f"Most efficient method: ${ops_best}$."
        )
        assessment_lines.append(
            f"\\item \\textbf{{Interpretability}}: "
            f"Score = {best_overall_data.get('interpretability_score', 0.5):.3f} for ${best_overall}$; "
            f"most interpretable method: ${best_interpret_method}$."
        )

        if len(ranked_overall) > 1:
            second_best_data = ranked_overall[1]
            second_best = second_best_data["method"]
            if second_best_data and best_overall_data["mse"] != 0:
                mse_improvement = (
                    (second_best_data["mse"] - best_overall_data["mse"]) / second_best_data["mse"] * 100
                    if second_best_data["mse"] != 0
                    else 0
                )
                assessment_lines.append(
                    f"\\item \\textbf{{Improvement over second-best}}: "
                    f"MSE improvement of {mse_improvement:.2f}\\% compared to ${second_best}$"
                )

        if best_overall_data.get("n_leaves"):
            assessment_lines.append(
                f"\\item \\textbf{{Model complexity}}: "
                f"{best_overall_data['n_leaves']} local models"
            )
        else:
            assessment_lines.append(
                f"\\item \\textbf{{Model type}}: "
                f"Non-partitioning method (global model approach)"
            )

        assessment_lines.append(
            f"\\item \\textbf{{Recommendation}}: "
            f"${best_overall}$ is suitable for deployment. "
            f"Models with strong out-of-range excursions should be avoided even if training fit is slightly better."
        )

        return "\n".join(assessment_lines)

    def _plot_single_3d_surface(self, method):
        """Render a full-canvas 3D surface for a single method and return ax."""
        self.canvas.fig.clear()
        ax = self.canvas.fig.add_subplot(111, projection="3d")
        X, y = self.get_X_y()
        x1_vals = np.linspace(X[:, 0].min(), X[:, 0].max(), 60)
        x2_vals = np.linspace(X[:, 1].min(), X[:, 1].max(), 60)
        x1g, x2g = np.meshgrid(x1_vals, x2_vals)
        Xg = np.column_stack([x1g.ravel(), x2g.ravel()])
        cmaps = {"HILOMOT": "viridis", "LOLIMOT": "cividis", "MLP": "plasma", "SVR": "cool", "GPR": "autumn"}
        model = self.results[method]["model"]
        yg = self._grid_prediction(model, Xg).reshape(x1g.shape)
        ax.plot_surface(x1g, x2g, yg, cmap=cmaps.get(method, "viridis"), alpha=0.82, edgecolor="none")
        ax.scatter(X[:, 0], X[:, 1], y, c="red", alpha=0.5, s=15, label="Data")
        ax.set_xlabel(self._x1_label())
        ax.set_ylabel(self._x2_label())
        ax.set_zlabel(self._y_label())
        ax.set_title(f"{method} – 3D Surface")
        ax.view_init(elev=45, azim=45)
        ax.legend(loc="upper right")
        self.canvas.fig.tight_layout()
        self.canvas.draw()

    def _export_report_figures(self, base_stem):
        methods = [m for m in METHODS if m in self.results]
        if not methods:
            return []

        figures_dir = base_stem + "_figures"
        os.makedirs(figures_dir, exist_ok=True)

        figure_entries = []

        def save_current_figure(filename, caption):
            out_path = os.path.join(figures_dir, filename)
            self.canvas.fig.savefig(out_path, dpi=150, bbox_inches="tight")
            rel_path = os.path.join(os.path.basename(figures_dir), filename).replace("\\", "/")
            figure_entries.append({"path": rel_path, "caption": caption, "is_3d": False})

        def save_current_figure_3d(filename, caption):
            out_path = os.path.join(figures_dir, filename)
            self.canvas.fig.savefig(out_path, dpi=150, bbox_inches="tight")
            rel_path = os.path.join(os.path.basename(figures_dir), filename).replace("\\", "/")
            figure_entries.append({"path": rel_path, "caption": caption, "is_3d": True})

        # Training data 3D (full width)
        self.plot_training_data_3d()
        save_current_figure_3d("training_data_3d.png", "Training data – 3D overview")

        # Individual 3D surface per model (each full width)
        for method in methods:
            self._plot_single_3d_surface(method)
            save_current_figure_3d(f"surface_{method.lower()}.png", f"{method} – 3D surface prediction")

        # Partition maps (non-3D)
        partition_methods = [m for m in methods if self.results[m]["partition"]]
        if partition_methods:
            self.plot_partition_map(partition_methods)
            save_current_figure("partition_map.png", "Partition map for local-model methods")

            self.plot_tree_structure(partition_methods)
            save_current_figure("tree_structure.png", "Tree structure of the local-model methods")

        # Correlation (non-3D)
        self.plot_correlation(methods)
        save_current_figure("correlation_plot.png", "Predicted vs. actual values")

        # Evaluation criteria bar plots (non-3D)
        self.plot_evaluation_bars(methods)
        save_current_figure(
            "evaluation_bars.png",
            "Method comparison: error, correlation, extrapolation behavior, and numerical efficiency",
        )
        self.plot_evaluation_bars(methods, normalized=True)
        save_current_figure(
            "evaluation_bars_normalized.png",
            "Normalized method comparison (0..1, 1 = better): error/correlation, extrapolation, and efficiency",
        )

        # Fixed target-level cuts in input space for all formulation variants
        n_cuts = self.cuts_spin.value()
        colors = {"HILOMOT": "blue", "LOLIMOT": "teal", "MLP": "green", "SVR": "purple", "GPR": "darkorange"}
        linestyles = {"HILOMOT": "-", "LOLIMOT": "--", "MLP": "-.", "SVR": ":", "GPR": (0, (3, 1, 1, 1))}

        model_def = self._formulation_definition(self.current_model_formulation)
        m_x1_col = model_def["x1_col"]
        m_x2_col = model_def["x2_col"]
        m_y_col = model_def["y_col"]

        for formulation_key in self._all_formulation_keys():
            X, y, mapping = self._xy_for_formulation(formulation_key)
            cv_x1_col = mapping["x1_col"]
            cv_x2_col = mapping["x2_col"]
            cv_y_col = mapping["y_col"]

            y_min, y_max = float(np.min(y)), float(np.max(y))
            cut_vals = np.linspace(y_min, y_max, n_cuts)
            tolerance = max(1e-12, 0.05 * (y_max - y_min))
            x1_axis = np.linspace(X[:, 0].min(), X[:, 0].max(), 180)
            x2_axis = np.linspace(X[:, 1].min(), X[:, 1].max(), 180)
            x1_grid, x2_grid = np.meshgrid(x1_axis, x2_axis)
            X_grid = np.column_stack([x1_grid.ravel(), x2_grid.ravel()])

            # Determine prediction overlay mode (mirrors plot_tilt_cuts logic)
            pred_mode = None
            if cv_y_col == m_y_col:
                pred_mode = "contour" if cv_x1_col == m_x1_col else "contour_swapped"
            elif cv_y_col == m_x2_col:
                pred_mode = "line_x1_to_y" if cv_x1_col == m_x1_col else "line_y_to_x2"
            elif cv_y_col == m_x1_col:
                pred_mode = "line_x1_to_y2" if cv_x1_col == m_x2_col else "line_y_to_x1"

            cut_paths = []
            cut_captions = []
            for ci, cut_val in enumerate(cut_vals):
                fig_cut = plt.figure(figsize=(5, 4))
                ax_cut = fig_cut.add_subplot(111)
                mask = np.abs(y - cut_val) < tolerance
                if np.any(mask):
                    ax_cut.scatter(X[mask, 0], X[mask, 1], c="red", alpha=0.55, s=20, label="Actual (near level)")
                else:
                    ax_cut.text(0.5, 0.5, "No data points", ha="center", va="center", transform=ax_cut.transAxes)

                if pred_mode is not None:
                    for method in methods:
                        mdl = self.results[method]["model"]
                        col = colors.get(method, "black")
                        ls = linestyles.get(method, "-")
                        if pred_mode == "contour":
                            z_pred = mdl.predict(X_grid).reshape(x1_grid.shape)
                            if float(np.nanmin(z_pred)) <= cut_val <= float(np.nanmax(z_pred)):
                                ax_cut.contour(x1_grid, x2_grid, z_pred, levels=[cut_val],
                                               colors=[col], linestyles=[ls], linewidths=1.8)
                        elif pred_mode == "contour_swapped":
                            z_pred = mdl.predict(X_grid[:, [1, 0]]).reshape(x1_grid.shape)
                            if float(np.nanmin(z_pred)) <= cut_val <= float(np.nanmax(z_pred)):
                                ax_cut.contour(x1_grid, x2_grid, z_pred, levels=[cut_val],
                                               colors=[col], linestyles=[ls], linewidths=1.8)
                        elif pred_mode == "line_x1_to_y":
                            X_1d = np.column_stack([x1_axis, np.full_like(x1_axis, cut_val)])
                            ax_cut.plot(x1_axis, mdl.predict(X_1d), color=col, linestyle=ls, linewidth=1.8, label=method)
                        elif pred_mode == "line_y_to_x2":
                            X_1d = np.column_stack([x2_axis, np.full_like(x2_axis, cut_val)])
                            ax_cut.plot(mdl.predict(X_1d), x2_axis, color=col, linestyle=ls, linewidth=1.8, label=method)
                        elif pred_mode == "line_x1_to_y2":
                            X_1d = np.column_stack([np.full_like(x1_axis, cut_val), x1_axis])
                            ax_cut.plot(x1_axis, mdl.predict(X_1d), color=col, linestyle=ls, linewidth=1.8, label=method)
                        elif pred_mode == "line_y_to_x1":
                            X_1d = np.column_stack([np.full_like(x2_axis, cut_val), x2_axis])
                            ax_cut.plot(mdl.predict(X_1d), x2_axis, color=col, linestyle=ls, linewidth=1.8, label=method)

                ax_cut.set_xlabel(mapping["x1_label"])
                ax_cut.set_ylabel(mapping["x2_label"])
                ax_cut.set_title(f"{mapping['y_label']} = {cut_val:.2f}")
                ax_cut.grid(True, alpha=0.3)
                legend_handles = []
                if np.any(mask):
                    legend_handles.append(ax_cut.scatter([], [], c="red", alpha=0.55, s=20, label="Actual (near level)"))
                if pred_mode is not None:
                    for method in methods:
                        handle, = ax_cut.plot([], [], color=colors.get(method, "black"),
                                              linestyle=linestyles.get(method, "-"), linewidth=1.8, label=method)
                        legend_handles.append(handle)
                if legend_handles:
                    ax_cut.legend(handles=legend_handles, fontsize=8)
                fig_cut.tight_layout()
                cut_filename = f"cuts_{formulation_key}_{ci+1:02d}.png"
                cut_path = os.path.join(figures_dir, cut_filename)
                fig_cut.savefig(cut_path, dpi=150, bbox_inches="tight")
                plt.close(fig_cut)
                rel_path = os.path.join(os.path.basename(figures_dir), cut_filename).replace("\\", "/")
                cut_paths.append(rel_path)
                cut_captions.append(f"{mapping['y_label']} = {cut_val:.2f}")

            if cut_paths:
                figure_entries.append({
                    "is_cuts": True,
                    "paths": cut_paths,
                    "captions": cut_captions,
                    "section_caption": f"Cuts at fixed {mapping['y_label'].lower()} levels (x: {mapping['x1_label'].lower()}, y: {mapping['x2_label'].lower()})",
                })

        return figure_entries

    def _render_latex_report(self, report, figure_entries=None):
        meta = report["metadata"]
        summary = report["summary"]
        figure_entries = figure_entries or []

        method_rows = []
        for item in report["methods"]:
            n_leaves = "-" if item.get("n_leaves") is None else str(item.get("n_leaves"))
            fit_samples = "-" if item.get("fit_samples") is None else str(item.get("fit_samples"))
            cv_mse = "-" if item.get("cv_mse_mean") is None else "\\shortstack{{{:.6f}\\\\$\\pm${:.6f}}}".format(item["cv_mse_mean"], item["cv_mse_std"])
            cv_r2  = "-" if item.get("cv_r2_mean")  is None else "\\shortstack{{{:.4f}\\\\$\\pm${:.4f}}}".format(item["cv_r2_mean"],  item["cv_r2_std"])
            cv_folds = "-" if item.get("cv_folds") is None else str(item["cv_folds"])
            method_rows.append(
                "{} & {:.6f} & {:.6f} & {:.6f} & {:.6f} & {} & {} & {} & {} & {} \\\\".format(
                    self._escape_latex(item["method"]),
                    item["mse"],
                    item["mae"],
                    item["correlation"],
                    item["r_squared"],
                    self._escape_latex(n_leaves),
                    self._escape_latex(fit_samples),
                    self._escape_latex(cv_folds),
                    cv_mse,
                    cv_r2,
                )
            )

        extrapolation_rows = []
        for item in report["methods"]:
            lin_r2 = item.get("extrapolation_linearity_r2")
            lin_r2_str = "-" if lin_r2 is None else "{:.4f}".format(lin_r2)
            extrapolation_rows.append(
                "{} & {:.6f} & {:.6f} & {:.6f} & {} & {} \\\\".format(
                    self._escape_latex(item["method"]),
                    item["extrapolation_score"],
                    item["extrapolation_max_violation"],
                    item["extrapolation_span_ratio"],
                    lin_r2_str,
                    "-" if item.get("prediction_ops") is None else "{:,}".format(item["prediction_ops"]),
                )
            )

        parameter_rows = []
        for item in report["methods"]:
            parameter_rows.append(
                "{} & {} \\\\\n            \\hline".format(
                    self._escape_latex(item["method"]),
                    self._escape_latex(self._format_params_summary(item.get("params", {}))),
                )
            )

        figure_blocks = []

        three_d_entries = [f for f in figure_entries if f.get("is_3d") and not f.get("is_cuts")]
        regular_entries = [f for f in figure_entries if not f.get("is_3d") and not f.get("is_cuts")]
        cuts_entries = [f for f in figure_entries if f.get("is_cuts")]

        if three_d_entries:
            minipage_pairs = []
            for row_start in range(0, len(three_d_entries), 2):
                fig_left = three_d_entries[row_start]
                left_block = (
                    "\\begin{minipage}[t]{0.48\\linewidth}\n"
                    "\\centering\n"
                    "\\includegraphics[width=0.97\\linewidth]{\\detokenize{%s}}\\\\[2pt]\n"
                    "\\footnotesize %s\n"
                    "\\end{minipage}"
                ) % (fig_left["path"], self._escape_latex(fig_left["caption"]))

                if row_start + 1 < len(three_d_entries):
                    fig_right = three_d_entries[row_start + 1]
                    right_block = (
                        "\\begin{minipage}[t]{0.48\\linewidth}\n"
                        "\\centering\n"
                        "\\includegraphics[width=0.97\\linewidth]{\\detokenize{%s}}\\\\[2pt]\n"
                        "\\footnotesize %s\n"
                        "\\end{minipage}"
                    ) % (fig_right["path"], self._escape_latex(fig_right["caption"]))
                    minipage_pairs.append(left_block + "\\hfill\n" + right_block)
                else:
                    minipage_pairs.append(left_block)

            figure_blocks.append(
                "\\section*{3D Plots}\n"
                "\\begin{figure}[htbp]\n"
                "\\centering\n"
                + "\n\\\\[8pt]\n".join(minipage_pairs)
                + "\n\\end{figure}"
            )

        for fig in regular_entries:
            figure_blocks.append(
                textwrap.dedent(
                    r"""
                    \begin{figure}[htbp]
                    \centering
                    \includegraphics[width=0.95\linewidth]{\detokenize{%s}}
                    \caption{%s}
                    \end{figure}
                    """
                ).strip()
                % (fig["path"], self._escape_latex(fig["caption"]))
            )

        for fig in cuts_entries:
            # Render all cuts as one grouped figure so they stay together.
            cut_rows = []
            paths = fig["paths"]
            captions = fig["captions"]
            for row_start in range(0, len(paths), 2):
                row_items = []
                for pi in range(row_start, min(row_start + 2, len(paths))):
                    row_items.append(
                        "\\begin{minipage}[t]{0.48\\linewidth}\n"
                        "\\centering\n"
                        "\\includegraphics[width=\\linewidth]{\\detokenize{%s}}\\\\[2pt]\n"
                        "\\footnotesize %s\n"
                        "\\end{minipage}"
                        % (paths[pi], self._escape_latex(captions[pi]))
                    )
                cut_rows.append(" \\hfill\n".join(row_items))
            figure_blocks.append(
                "\\begin{figure}[p]\n"
                "\\centering\n"
                + "\n\n\\medskip\n".join(cut_rows)
                + "\n\\caption{" + self._escape_latex(fig["section_caption"]) + "}\n"
                "\\end{figure}"
            )

        figures_section = ""
        if figure_blocks:
            figures_section = "\\section*{Figures}\n" + "\n\n".join(figure_blocks)

        latex = textwrap.dedent(
            r"""
            \documentclass[11pt,a4paper]{{article}}
            \usepackage[T1]{{fontenc}}
            \usepackage[utf8]{{inputenc}}
            \usepackage{{lmodern}}
            \usepackage{{geometry}}
            \usepackage{{longtable}}
            \usepackage{{array}}
            \usepackage{{graphicx}}
            \usepackage{{float}}
            \usepackage{{caption}}
            \geometry{{margin=2.2cm}}

            \title{{LMNTool Comparison Report}}
            \date{{{created_at}}}

            \begin{{document}}
            \maketitle

            \section*{{Metadata}}
            \begin{{itemize}}
            \item \textbf{{Data file}}: {data_file}
            \item \textbf{{Samples}}: {n_samples}
            \item \textbf{{Columns}}: {columns}
            \end{{itemize}}

            \section*{{Summary}}
            \begin{{itemize}}
            \item \textbf{{Trained methods}}: {trained_methods}
            \item \textbf{{Best by accuracy (MSE+MAE+Corr)}}: {best_accuracy}
            \item \textbf{{Best by extrapolation stability}}: {best_extrapolation}
            \item \textbf{{Best by extrapolation linearity}}: {best_linearity}
            \item \textbf{{Most efficient (FLOPs)}}: {best_ops}
            \item \textbf{{Most interpretable}}: {best_interpretability}
            \item \textbf{{Ranking by accuracy}}: {ranking_accuracy}
            \item \textbf{{Ranking by extrapolation stability}}: {ranking_extrapolation}
            \item \textbf{{Ranking by extrapolation linearity}}: {ranking_linearity}
            \item \textbf{{Ranking by efficiency (FLOPs)}}: {ranking_ops}
            \item \textbf{{Ranking by interpretability}}: {ranking_interpretability}
            \end{{itemize}}

            \section*{{Method Comparison Table}}
            {{\small
            \setlength{{\tabcolsep}}{{3pt}}
            \renewcommand{{\arraystretch}}{{1.1}}
            \begin{{longtable}}{{|p{{2.0cm}}|r|r|r|r|c|c|c|p{{2.0cm}}|p{{1.8cm}}|}}
            \hline
            	extbf{{Method}} & \textbf{{MSE}} & \textbf{{MAE}} & \textbf{{Corr.}} & \textbf{{$R^2$}} & \textbf{{Leaves}} & \textbf{{\shortstack{{Fit\\Samp.}}}} & \textbf{{\shortstack{{CV\\Folds}}}} & \textbf{{\shortstack{{CV MSE\\mean$\pm$std}}}} & \textbf{{\shortstack{{CV $R^2$\\mean$\pm$std}}}} \\
            \hline
            \endhead
            {method_table_rows}
            \hline
            \end{{longtable}}
            }}

            \section*{{Extrapolation Stability}}
            \begin{{longtable}}{{|l|r|r|r|r|r|}}
            \hline
            	extbf{{Method}} & \textbf{{Ext. Score}} & \textbf{{Max Violation}} & \textbf{{Span Ratio}} & \textbf{{Linearity $R^2$}} & \textbf{{Pred. Ops}} \\
            \hline
            \endhead
            {extrapolation_rows}
            \hline
            \end{{longtable}}

            \section*{{Parameter Overview}}
            \small
            \begin{{longtable}}{{|l|p{{0.76\textwidth}}|}}
            \hline
            	extbf{{Method}} & \textbf{{Parameters}} \\
            \hline
            \endhead
            {parameter_rows}
            \hline
            \end{{longtable}}
            \normalsize

            {figures_section}

            \section*{{Best Model Assessment}}
            \begin{{itemize}}
            {best_model_assessment}
            \end{{itemize}}

            \end{{document}}
            """
        ).strip().format(
            created_at=self._escape_latex(meta.get("created_at", "")),
            data_file=self._escape_latex(meta.get("data_file", "")),
            n_samples=self._escape_latex(meta.get("n_samples", "")),
            columns=self._escape_latex(", ".join(meta.get("columns", []))),
            trained_methods=self._escape_latex(", ".join(summary.get("trained_methods", []))),
            best_accuracy=self._escape_latex(summary.get("best_by_accuracy", "")),
            best_extrapolation=self._escape_latex(summary.get("best_by_extrapolation", "")),
            best_linearity=self._escape_latex(summary.get("best_by_linearity", "")),
            best_interpretability=self._escape_latex(summary.get("best_by_interpretability", "")),
            ranking_accuracy=self._escape_latex(", ".join(summary.get("ranking_by_accuracy", []))),
            ranking_extrapolation=self._escape_latex(", ".join(summary.get("ranking_by_extrapolation", []))),
            ranking_linearity=self._escape_latex(", ".join(summary.get("ranking_by_linearity", []))),
            best_ops=self._escape_latex(summary.get("best_by_ops", "")),
            ranking_ops=self._escape_latex(", ".join(summary.get("ranking_by_ops", []))),
            ranking_interpretability=self._escape_latex(", ".join(summary.get("ranking_by_interpretability", []))),
            method_table_rows="\n".join(method_rows),
            extrapolation_rows="\n".join(extrapolation_rows),
            parameter_rows="\n".join(parameter_rows),
            figures_section=figures_section,
            best_model_assessment=self._generate_best_model_assessment(report),
        )

        return latex

    def _cleanup_latex_aux_files(self, tex_path):
        base = os.path.splitext(tex_path)[0]
        extensions = [".aux", ".log", ".out", ".toc", ".lof", ".lot", ".fls", ".fdb_latexmk", ".synctex.gz"]
        for ext in extensions:
            path = base + ext
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass

    def _compile_latex_to_pdf(self, tex_path, cleanup_aux=False):
        pdflatex_exe = shutil.which("pdflatex")
        if pdflatex_exe is None:
            raise RuntimeError("pdflatex not found in PATH. Install a TeX distribution (e.g., MiKTeX or TeX Live).")

        work_dir = os.path.dirname(tex_path) or "."
        tex_name = os.path.basename(tex_path)

        for _ in range(2):
            completed = subprocess.run(
                [pdflatex_exe, "-interaction=nonstopmode", "-halt-on-error", tex_name],
                cwd=work_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode != 0:
                stderr_tail = (completed.stderr or "").strip()
                stdout_tail = (completed.stdout or "").strip().splitlines()
                short_log = "\n".join(stdout_tail[-20:])
                raise RuntimeError(
                    "pdflatex failed.\n"
                    + (stderr_tail if stderr_tail else short_log)
                )

        pdf_path = os.path.splitext(tex_path)[0] + ".pdf"
        if not os.path.exists(pdf_path):
            raise RuntimeError("PDF was not generated although pdflatex returned success.")

        if cleanup_aux:
            self._cleanup_latex_aux_files(tex_path)

        return pdf_path

    def export_comparison_report_json_csv(self):
        try:
            report = self._build_comparison_report()
            default_base = f"comparison_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

            json_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Comparison Report (JSON + CSV) - Choose JSON filename",
                f"{default_base}.json",
                "JSON Files (*.json);;All Files (*)",
            )
            if not json_path:
                return
            if not json_path.lower().endswith(".json"):
                json_path += ".json"

            csv_path = os.path.splitext(json_path)[0] + ".csv"

            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)

            rows = self._report_rows_for_csv(report)
            pd.DataFrame(rows).to_csv(csv_path, index=False)

            QMessageBox.information(
                self,
                "Export Successful",
                f"Comparison reports saved to:\n{json_path}\n{csv_path}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to export JSON+CSV report:\n{exc}")

    def _render_text_report_lines(self, report):
        lines = []
        lines.append("=" * 72)
        lines.append("LMNTOOL COMPARISON REPORT")
        lines.append("=" * 72)
        lines.append("")
        lines.append(f"Created: {report['metadata']['created_at']}")
        lines.append(f"Data file: {report['metadata']['data_file']}")
        lines.append(f"Samples: {report['metadata']['n_samples']}")
        lines.append("")
        lines.append("Summary")
        lines.append("-" * 72)
        lines.append(f"Trained methods: {', '.join(report['summary']['trained_methods'])}")
        lines.append(f"Best by accuracy (MSE+MAE+Corr): {report['summary'].get('best_by_accuracy')}")
        lines.append(f"Best by extrapolation stability: {report['summary'].get('best_by_extrapolation')}")
        lines.append(f"Best by extrapolation linearity: {report['summary'].get('best_by_linearity')}")
        lines.append(f"Most efficient (FLOPs): {report['summary'].get('best_by_ops')}")
        lines.append(f"Most interpretable: {report['summary'].get('best_by_interpretability')}")
        lines.append(f"Ranking by accuracy: {', '.join(report['summary'].get('ranking_by_accuracy', []))}")
        lines.append(f"Ranking by extrapolation stability: {', '.join(report['summary'].get('ranking_by_extrapolation', []))}")
        lines.append(f"Ranking by extrapolation linearity: {', '.join(report['summary'].get('ranking_by_linearity', []))}")
        lines.append(f"Ranking by efficiency (FLOPs): {', '.join(report['summary'].get('ranking_by_ops', []))}")
        lines.append(f"Ranking by interpretability: {', '.join(report['summary'].get('ranking_by_interpretability', []))}")
        lines.append("")

        for method in report["methods"]:
            lines.append(f"[{method['method']}]")
            lines.append(f"  MSE: {method['mse']:.6f}")
            lines.append(f"  MAE: {method['mae']:.6f}")
            lines.append(f"  Correlation: {method['correlation']:.6f}")
            lines.append(f"  R²: {method['r_squared']:.6f}")
            if method.get("n_leaves") is not None:
                lines.append(f"  Local models (leaves): {method['n_leaves']}")
            if method.get("fit_samples") is not None:
                lines.append(f"  Fit samples: {method['fit_samples']}")
            if method.get("cv_mse_mean") is not None:
                lines.append(
                    f"  CV ({method['cv_folds']}-fold): MSE={method['cv_mse_mean']:.6f}±{method['cv_mse_std']:.6f}, "
                    f"R²={method['cv_r2_mean']:.6f}±{method['cv_r2_std']:.6f}"
                )
            if method.get("extrapolation_linearity_r2") is not None:
                lines.append(f"  Extrap. linearity R²={method['extrapolation_linearity_r2']:.4f}")
            if method.get("prediction_ops") is not None:
                lines.append(f"  Pred. ops (FLOPs est.): {method['prediction_ops']:,}")
            if method.get("interpretability_score") is not None:
                lines.append(f"  Interpretability score: {method['interpretability_score']:.3f}")
            lines.append(f"  Parameters: {json.dumps(method.get('params', {}), ensure_ascii=False)}")
            lines.append("")

        return lines

    def export_comparison_report_all(self):
        try:
            report = self._build_comparison_report()
            default_base = f"comparison_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

            json_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Comparison Report (JSON + CSV + TXT) - Choose JSON filename",
                f"{default_base}.json",
                "JSON Files (*.json);;All Files (*)",
            )
            if not json_path:
                return
            if not json_path.lower().endswith(".json"):
                json_path += ".json"

            base = os.path.splitext(json_path)[0]
            csv_path = base + ".csv"
            txt_path = base + ".txt"
            tex_path = base + ".tex"

            figure_entries = self._export_report_figures(base)

            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)

            rows = self._report_rows_for_csv(report)
            pd.DataFrame(rows).to_csv(csv_path, index=False)

            lines = self._render_text_report_lines(report)
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))

            latex = self._render_latex_report(report, figure_entries=figure_entries)
            with open(tex_path, "w", encoding="utf-8") as f:
                f.write(latex)

            pdf_message = ""
            try:
                pdf_path = self._compile_latex_to_pdf(
                    tex_path,
                    cleanup_aux=self.cleanup_latex_aux_check.isChecked(),
                )
                pdf_message = f"\n{pdf_path}"
            except Exception:
                # Keep all other exports successful even if PDF compilation is unavailable.
                pdf_message = "\n(PDF not generated: pdflatex missing or LaTeX compile error)"

            QMessageBox.information(
                self,
                "Export Successful",
                f"Comparison reports saved to:\n{json_path}\n{csv_path}\n{txt_path}\n{tex_path}{pdf_message}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to export JSON+CSV+TXT+LaTeX report:\n{exc}")

    def export_comparison_report_latex(self):
        try:
            report = self._build_comparison_report()
            default_name = f"comparison_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.tex"
            filepath, _ = QFileDialog.getSaveFileName(
                self,
                "Save Comparison Report (LaTeX)",
                default_name,
                "TeX Files (*.tex);;All Files (*)",
            )
            if not filepath:
                return
            if not filepath.lower().endswith(".tex"):
                filepath += ".tex"

            base = os.path.splitext(filepath)[0]
            figure_entries = self._export_report_figures(base)
            latex = self._render_latex_report(report, figure_entries=figure_entries)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(latex)

            QMessageBox.information(self, "Export Successful", f"Comparison report saved to:\n{filepath}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to export LaTeX report:\n{exc}")

    def export_comparison_report_pdf(self):
        try:
            report = self._build_comparison_report()
            default_name = f"comparison_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            pdf_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Comparison Report (PDF via LaTeX)",
                default_name,
                "PDF Files (*.pdf);;All Files (*)",
            )
            if not pdf_path:
                return
            if not pdf_path.lower().endswith(".pdf"):
                pdf_path += ".pdf"

            base = os.path.splitext(pdf_path)[0]
            tex_path = base + ".tex"
            figure_entries = self._export_report_figures(base)
            latex = self._render_latex_report(report, figure_entries=figure_entries)

            with open(tex_path, "w", encoding="utf-8") as f:
                f.write(latex)

            built_pdf_path = self._compile_latex_to_pdf(
                tex_path,
                cleanup_aux=self.cleanup_latex_aux_check.isChecked(),
            )

            if os.path.abspath(built_pdf_path) != os.path.abspath(pdf_path):
                shutil.copyfile(built_pdf_path, pdf_path)

            QMessageBox.information(
                self,
                "Export Successful",
                f"Comparison report saved to:\n{pdf_path}\n(LaTeX source: {tex_path})",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to export PDF report:\n{exc}")

    def export_comparison_report_json(self):
        try:
            report = self._build_comparison_report()
            default_name = f"comparison_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            filepath, _ = QFileDialog.getSaveFileName(
                self,
                "Save Comparison Report (JSON)",
                default_name,
                "JSON Files (*.json);;All Files (*)",
            )
            if not filepath:
                return
            if not filepath.lower().endswith(".json"):
                filepath += ".json"

            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)

            QMessageBox.information(self, "Export Successful", f"Comparison report saved to:\n{filepath}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to export JSON report:\n{exc}")

    def export_comparison_report_csv(self):
        try:
            report = self._build_comparison_report()
            default_name = f"comparison_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            filepath, _ = QFileDialog.getSaveFileName(
                self,
                "Save Comparison Report (CSV)",
                default_name,
                "CSV Files (*.csv);;All Files (*)",
            )
            if not filepath:
                return
            if not filepath.lower().endswith(".csv"):
                filepath += ".csv"

            rows = self._report_rows_for_csv(report)

            pd.DataFrame(rows).to_csv(filepath, index=False)
            QMessageBox.information(self, "Export Successful", f"Comparison report saved to:\n{filepath}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to export CSV report:\n{exc}")

    def export_comparison_report_text(self):
        try:
            report = self._build_comparison_report()
            default_name = f"comparison_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            filepath, _ = QFileDialog.getSaveFileName(
                self,
                "Save Comparison Report (Text)",
                default_name,
                "Text Files (*.txt);;All Files (*)",
            )
            if not filepath:
                return
            if not filepath.lower().endswith(".txt"):
                filepath += ".txt"

            lines = self._render_text_report_lines(report)

            with open(filepath, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))

            QMessageBox.information(self, "Export Successful", f"Comparison report saved to:\n{filepath}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to export text report:\n{exc}")

    def export_hilomot_parameters_csv(self):
        try:
            if "HILOMOT" not in self.results:
                QMessageBox.warning(self, "Export Warning", "HILOMOT has not been trained yet.")
                return

            params = self.results["HILOMOT"].get("params", {})
            metrics = self.results["HILOMOT"].get("metrics", {})

            default_name = f"hilomot_parameters_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            filepath, _ = QFileDialog.getSaveFileName(
                self,
                "Save HILOMOT Parameters (CSV)",
                default_name,
                "CSV Files (*.csv);;All Files (*)",
            )
            if not filepath:
                return
            if not filepath.lower().endswith(".csv"):
                filepath += ".csv"

            row = {
                "method": "HILOMOT",
                "max_leafs": params.get("max_leafs"),
                "min_samples_per_leaf": params.get("min_samples_per_leaf"),
                "smoothness": params.get("smoothness"),
                "demanded_membership_value": params.get("demanded_membership_value"),
                "oblique": params.get("oblique"),
                "trained_leaves": metrics.get("n_leaves"),
                "prediction_ops": metrics.get("prediction_ops"),
                "interpretability_score": metrics.get("interpretability_score"),
            }

            pd.DataFrame([row]).to_csv(filepath, index=False)
            QMessageBox.information(self, "Export Successful", f"HILOMOT parameter table saved to:\n{filepath}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to export HILOMOT parameter CSV:\n{exc}")

    def export_surface_grid(self):
        """Open the grid-export dialog and write the failure-surface grid file.

        Grid file layout (comma-separated):
            Row 1  : 0,1,2,...,nx+1
            Row 2  : 1,0,x1_1,x1_2,...
            Rows 3+: i,x2_i,z_i1,z_i2,...
        """
        if not self.results:
            QMessageBox.warning(self, "Kein Modell", "Bitte zuerst ein Modell trainieren.")
            return

        X, _ = self.get_X_y()
        x1_min, x1_max = float(X[:, 0].min()), float(X[:, 0].max())
        x2_min, x2_max = float(X[:, 1].min()), float(X[:, 1].max())

        trained = [m for m in METHODS if m in self.results]

        dlg = SurfaceGridExportDialog(
            x1_label=self._x1_label(),
            x2_label=self._x2_label(),
            y_label=self._y_label(),
            x1_min=x1_min,
            x1_max=x1_max,
            x2_min=x2_min,
            x2_max=x2_max,
            trained_methods=trained,
            source_file=self.current_file,
            parent=self,
        )

        if dlg.exec_() != QDialog.Accepted:
            return

        file_path = dlg.file_path
        method = dlg.method
        x1_vals = dlg.x1_values
        x2_vals = dlg.x2_values

        if not file_path:
            return

        try:
            model = self.results[method]["model"]

            # Build the grid of predictions
            x1g, x2g = np.meshgrid(x1_vals, x2_vals)
            Xg = np.column_stack([x1g.ravel(), x2g.ravel()])
            z_flat = self._grid_prediction(model, Xg)
            z_grid = z_flat.reshape(x2g.shape)  # shape: (n_x2, n_x1)

            nx = len(x1_vals)
            ny = len(x2_vals)

            # Ensure file extension
            if not (file_path.lower().endswith(".csv") or file_path.lower().endswith(".txt")):
                file_path += ".txt"

            with open(file_path, "w", encoding="utf-8", newline="") as fh:
                sep = ","

                def row_str(cells):
                    return sep.join("" if c is None else str(c) for c in cells) + "\n"

                # Row 1: numeric column indices only (0..nx+1)
                header_row = [str(j) for j in range(nx + 2)]
                fh.write(row_str(header_row))

                # Row 2: row index=1, second column=0, then x1-coordinates
                x1_row = ["1", "0"] + [f"{v:.6g}" for v in x1_vals]
                fh.write(row_str(x1_row))

                # Rows 3+: row index (starting at 2), x2-value, then z-values
                for i in range(ny):
                    z_cells = [f"{v:.6g}" if not np.isnan(v) else "" for v in z_grid[i, :]]
                    data_row = [str(i + 2), f"{x2_vals[i]:.6g}"] + z_cells
                    fh.write(row_str(data_row))

            # Write accompanying readme file
            base, _ext = os.path.splitext(file_path)
            readme_path = base + "_readme.txt"
            with open(readme_path, "w", encoding="utf-8") as rf:
                rf.write(f"Modell: {method}\n")
                rf.write(f"x-Achse: {self._x1_label()}\n")
                rf.write(f"y-Achse: {self._x2_label()}\n")
                rf.write(f"z-Achse: {self._y_label()}\n")

            QMessageBox.information(
                self,
                "Export erfolgreich",
                f"Versagensfläche ({method}, {nx}×{ny} Punkte) gespeichert:\n{file_path}\n\nReadme gespeichert:\n{readme_path}",
            )

        except Exception as exc:
            QMessageBox.critical(self, "Export-Fehler", f"Fehler beim Exportieren der Grid-Datei:\n{exc}")

    def _selected_methods_for_plot(self):
        selected = self.method_combo.currentText()
        if selected == "Compare Methods":
            return [m for m in METHODS if m in self.results]
        return [selected] if selected in self.results else []

    def generate_plot(self):
        if self.data is None:
            QMessageBox.warning(self, "Warning", "Please load CSV first.")
            return

        plot_type = self.plot_combo.currentText()
        if plot_type == "Training Data 3D":
            self.plot_training_data_3d()
            return

        if plot_type == "Target Variable Cuts":
            methods = self._selected_methods_for_plot()
            self.plot_tilt_cuts(methods)
            return

        methods = self._selected_methods_for_plot()
        if not methods:
            QMessageBox.warning(self, "Warning", "No trained model available for selected view.")
            return

        if plot_type == "3D Surface":
            self.plot_3d_surface(methods)
        elif plot_type == "Partition Map":
            self.plot_partition_map(methods)
        elif plot_type == "Tree Structure":
            self.plot_tree_structure(methods)
        elif plot_type == "Correlation Plot":
            self.plot_correlation(methods)
        elif plot_type == "Evaluation Bars":
            self.plot_evaluation_bars(methods)
        elif plot_type == "Evaluation Bars (Normalized)":
            self.plot_evaluation_bars(methods, normalized=True)

    def _grid_prediction(self, model, X):
        y = model.predict(X)
        return np.maximum(y, 0.0)

    def plot_3d_surface(self, methods):
        self.canvas.fig.clear()
        X, y = self.get_X_y()

        x1g, x2g = np.meshgrid(
            np.linspace(X[:, 0].min(), X[:, 0].max(), 60),
            np.linspace(X[:, 1].min(), X[:, 1].max(), 60),
        )
        Xg = np.column_stack([x1g.ravel(), x2g.ravel()])

        n = len(methods)
        n_cols = 2 if n > 1 else 1
        n_rows = int(np.ceil(n / n_cols))

        cmaps = {
            "HILOMOT": "viridis",
            "LOLIMOT": "cividis",
            "MLP": "plasma",
            "SVR": "cool",
            "GPR": "autumn",
        }

        for i, method in enumerate(methods, start=1):
            ax = self.canvas.fig.add_subplot(n_rows, n_cols, i, projection="3d")
            model = self.results[method]["model"]
            yg = self._grid_prediction(model, Xg).reshape(x1g.shape)

            ax.plot_surface(x1g, x2g, yg, cmap=cmaps.get(method, "viridis"), alpha=0.82, edgecolor="none")
            ax.scatter(X[:, 0], X[:, 1], y, c="red", alpha=0.5, s=15, label="Data")
            ax.set_xlabel(self._x1_label())
            ax.set_ylabel(self._x2_label())
            ax.set_zlabel(self._y_label())
            ax.set_title(f"{method} Predictions")
            ax.view_init(elev=45, azim=45)
            ax.legend(loc="upper right")

        self.canvas.fig.tight_layout()
        self.canvas.draw()

    def plot_training_data_3d(self):
        self.canvas.fig.clear()
        ax = self.canvas.fig.add_subplot(111, projection="3d")
        X, y = self.get_X_y()

        scatter = ax.scatter(X[:, 0], X[:, 1], y, c=y, cmap="viridis", s=35, edgecolor="k")
        cbar = self.canvas.fig.colorbar(scatter, ax=ax, shrink=0.7, aspect=10)
        cbar.set_label(f"Target value ({self._y_label()})")

        ax.set_xlabel(self._x1_label())
        ax.set_ylabel(self._x2_label())
        ax.set_zlabel(self._y_label())
        ax.set_title("Training Data (3D)")
        ax.view_init(elev=45, azim=45)
        ax.grid(True, alpha=0.3)

        self.canvas.draw()

    def plot_partition_map(self, methods):
        self.canvas.fig.clear()
        X, _ = self.get_X_y()

        partition_methods = [m for m in methods if self.results[m]["partition"]]
        if not partition_methods:
            ax = self.canvas.fig.add_subplot(111)
            ax.text(0.5, 0.5, "Partition map available only for HILOMOT/LOLIMOT.",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            self.canvas.draw()
            return

        n = len(partition_methods)
        n_cols = 2 if n > 1 else 1
        n_rows = int(np.ceil(n / n_cols))

        x1g, x2g = np.meshgrid(
            np.linspace(X[:, 0].min(), X[:, 0].max(), 120),
            np.linspace(X[:, 1].min(), X[:, 1].max(), 120),
        )
        grid = np.column_stack([x1g.ravel(), x2g.ravel()])

        for i, method in enumerate(partition_methods, start=1):
            ax = self.canvas.fig.add_subplot(n_rows, n_cols, i)
            model = self.results[method]["model"]

            _, phi_grid = model._compute_leaf_validities(model._scale_input(grid))
            part_idx = np.argmax(phi_grid, axis=1).reshape(x1g.shape)

            cmap = plt.get_cmap("tab10", np.max(part_idx) + 1)
            mesh = ax.pcolormesh(x1g, x2g, part_idx, cmap=cmap, shading="auto", alpha=0.45)
            ax.contour(x1g, x2g, part_idx, levels=np.unique(part_idx), colors="k", linewidths=0.5, alpha=0.6)

            _, phi_samples = model._compute_leaf_validities(model._scale_input(X))
            sample_idx = np.argmax(phi_samples, axis=1)
            ax.scatter(X[:, 0], X[:, 1], c=sample_idx, cmap=cmap, edgecolor="k", s=30)

            ax.set_xlabel(self._x1_label())
            ax.set_ylabel(self._x2_label())
            ax.set_title(f"{method} Partitioning")
            self.canvas.fig.colorbar(mesh, ax=ax, shrink=0.75)

        self.canvas.fig.tight_layout()
        self.canvas.draw()

    def _format_tree_node_label(self, node_data):
        if node_data["is_leaf"]:
            return f"{node_data['name']}\nBlatt"

        weights = node_data.get("w")
        if weights is None or len(weights) < 3:
            return f"{node_data['name']}\nSplit"

        x1 = self._x1_label()
        x2 = self._x2_label()
        return (
            f"{node_data['name']}\n"
            f"{weights[0]:+.2f}·{x1}\n"
            f"{weights[1]:+.2f}·{x2}\n"
            f"{weights[2]:+.2f} = 0"
        )

    def _draw_tree_structure(self, ax, model, title):
        tree_data = model.tree_plot_data()
        if not tree_data["nodes"]:
            ax.text(0.5, 0.5, "No tree structure available.", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            return

        n_leaves = max(1, tree_data["leaf_count"])
        max_depth = max(1, tree_data["depth"])

        # Use raw leaf-cursor integer as x, negative depth as y.
        # Uniform spacing of 1 data unit between adjacent leaves — no normalization.
        positions = {}
        for node_data in tree_data["nodes"]:
            x_pos = node_data["x"] if n_leaves > 1 else 0.0
            y_pos = -float(node_data["depth"])
            positions[node_data["name"]] = (x_pos, y_pos, node_data)

        # Scale fontsize down for wide trees so boxes don't overflow their lane
        fontsize = max(5, 9 - max(0, n_leaves - 4) // 3)

        # Draw edges behind boxes
        for parent_name, child_name, branch_label in tree_data["edges"]:
            x0, y0, _ = positions[parent_name]
            x1, y1, _ = positions[child_name]
            ax.plot([x0, x1], [y0, y1], color="#5b6770", linewidth=1.2, zorder=1)
            # Branch label at 30 % from the parent to stay clear of the child box
            lx = x0 * 0.7 + x1 * 0.3
            ly = y0 * 0.7 + y1 * 0.3
            ax.text(lx, ly, branch_label,
                    fontsize=max(5, fontsize - 1), ha="center", va="center",
                    color="#37474f",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1),
                    zorder=3)

        # Draw node boxes on top of edges
        for _, (x_pos, y_pos, node_data) in positions.items():
            ax.text(
                x_pos,
                y_pos,
                self._format_tree_node_label(node_data),
                ha="center",
                va="center",
                fontsize=fontsize,
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    facecolor="#e8f5e9" if node_data["is_leaf"] else "#e3f2fd",
                    edgecolor="#455a64",
                    linewidth=1.0,
                ),
                zorder=2,
            )

        ax.set_title(
            f"{title}\nTiefe: {tree_data['depth']} | Blätter: {tree_data['leaf_count']}",
            fontsize=9,
        )
        ax.set_xlim(-0.6, (n_leaves - 1) + 0.6)
        ax.set_ylim(-max_depth - 0.7, 0.7)
        ax.set_axis_off()

    def plot_tree_structure(self, methods):
        self.canvas.fig.clear()

        partition_methods = [m for m in methods if self.results[m]["partition"]]
        if not partition_methods:
            ax = self.canvas.fig.add_subplot(111)
            ax.text(0.5, 0.5, "Tree structure available only for HILOMOT/LOLIMOT.",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            self.canvas.draw()
            return

        n = len(partition_methods)
        n_cols = 2 if n > 1 else 1
        n_rows = int(np.ceil(n / n_cols))

        for i, method in enumerate(partition_methods, start=1):
            ax = self.canvas.fig.add_subplot(n_rows, n_cols, i)
            self._draw_tree_structure(ax, self.results[method]["model"], f"{method} Tree Structure")

        self.canvas.fig.tight_layout()
        self.canvas.draw()

    def plot_correlation(self, methods):
        self.canvas.fig.clear()
        ax = self.canvas.fig.add_subplot(111)
        _, y = self.get_X_y()

        styles = {
            "HILOMOT": dict(c="blue", marker="o"),
            "LOLIMOT": dict(c="teal", marker="s"),
            "MLP": dict(c="green", marker="x"),
            "SVR": dict(c="purple", marker="^"),
            "GPR": dict(c="darkorange", marker="D"),
        }

        min_v = float(np.min(y))
        max_v = float(np.max(y))

        for method in methods:
            y_pred = self.results[method]["y_pred"]
            style = styles.get(method, dict(c="black", marker="o"))
            ax.scatter(y, y_pred, alpha=0.55, s=30, label=method, **style)
            min_v = min(min_v, float(np.min(y_pred)))
            max_v = max(max_v, float(np.max(y_pred)))

        ax.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=2, label="Perfect correlation")

        stats = []
        for method in methods:
            m = self.results[method]["metrics"]
            stats.append(f"{method}: R²={m['r_squared']:.4f}, Corr={m['correlation']:.4f}")

        ax.text(
            0.02,
            0.98,
            "\n".join(stats),
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        )

        ax.set_xlabel("Actual Values")
        ax.set_ylabel("Predicted Values")
        ax.set_title("Correlation Plot")
        ax.grid(True, alpha=0.3)
        ax.legend()

        self.canvas.draw()

    def plot_tilt_cuts(self, methods):
        self.canvas.fig.clear()
        methods = methods or []
        n_cuts = self.cuts_spin.value()
        n_cols = min(n_cuts, 4)
        n_rows = int(np.ceil(n_cuts / n_cols))
        formulation_key = self.cut_variant_combo.currentData() or self.current_model_formulation

        colors = {
            "HILOMOT": "blue",
            "LOLIMOT": "teal",
            "MLP": "green",
            "SVR": "purple",
            "GPR": "darkorange",
        }
        linestyles = {
            "HILOMOT": "-",
            "LOLIMOT": "--",
            "MLP": "-.",
            "SVR": ":",
            "GPR": (0, (3, 1, 1, 1)),
        }

        X, y, mapping = self._xy_for_formulation(formulation_key)
        cv_x1_col = mapping["x1_col"]
        cv_x2_col = mapping["x2_col"]
        cv_y_col = mapping["y_col"]

        y_min, y_max = float(np.min(y)), float(np.max(y))
        cut_values = np.linspace(y_min, y_max, n_cuts)
        tolerance = max(1e-12, 0.05 * (y_max - y_min))
        x1_axis = np.linspace(X[:, 0].min(), X[:, 0].max(), 180)
        x2_axis = np.linspace(X[:, 1].min(), X[:, 1].max(), 180)
        x1_grid, x2_grid = np.meshgrid(x1_axis, x2_axis)
        X_grid = np.column_stack([x1_grid.ravel(), x2_grid.ravel()])

        # Determine how to overlay model predictions for any cut-variant/model-formulation combination.
        # Three cases depending on which role the cut-level variable plays in the trained model.
        has_models = bool(methods and any(m in self.results for m in methods))
        pred_mode = None  # "contour" | "line_x1_to_y" | "line_y_to_x2" | "line_x2_to_y" | "line_y_to_x1"
        if has_models:
            model_def = self._formulation_definition(self.current_model_formulation)
            m_x1_col = model_def["x1_col"]
            m_x2_col = model_def["x2_col"]
            m_y_col = model_def["y_col"]

            if cv_y_col == m_y_col:
                # Cut level variable is the model output → standard iso-contour.
                # Columns may be swapped relative to the model's training order.
                pred_mode = "contour" if cv_x1_col == m_x1_col else "contour_swapped"
            elif cv_y_col == m_x2_col:
                # Cut level variable is the model's second input (m_x2).
                # Vary m_x1 across its range; model output (m_y) becomes the other plot axis.
                if cv_x1_col == m_x1_col:
                    # axes: (m_x1, m_y) → predict y_pred = model(x1_axis, cut_val)
                    pred_mode = "line_x1_to_y"
                else:
                    # axes: (m_y, m_x1) → predict y_pred = model(x2_axis, cut_val)
                    pred_mode = "line_y_to_x2"
            elif cv_y_col == m_x1_col:
                # Cut level variable is the model's first input (m_x1).
                # Vary m_x2 across its range; model output (m_y) becomes the other plot axis.
                if cv_x1_col == m_x2_col:
                    # axes: (m_x2, m_y) → predict y_pred = model(cut_val, x1_axis)
                    pred_mode = "line_x1_to_y2"
                else:
                    # axes: (m_y, m_x2) → predict y_pred = model(cut_val, x2_axis)
                    pred_mode = "line_y_to_x1"

        for cut_idx, cut_value in enumerate(cut_values, start=1):
            ax = self.canvas.fig.add_subplot(n_rows, n_cols, cut_idx)

            mask = np.abs(y - cut_value) < tolerance
            if np.any(mask):
                x1_data = X[mask, 0]
                x2_data = X[mask, 1]
                ax.scatter(x1_data, x2_data, c="red", alpha=0.55, s=20, label="Actual (near level)")
            else:
                ax.text(0.5, 0.5, "No data points", ha="center", va="center", transform=ax.transAxes)

            if pred_mode is not None:
                for method in [m for m in methods if m in self.results]:
                    model = self.results[method]["model"]
                    col = colors.get(method, "black")
                    ls = linestyles.get(method, "-")

                    if pred_mode == "contour":
                        z_pred = model.predict(X_grid).reshape(x1_grid.shape)
                        ax.contour(x1_grid, x2_grid, z_pred, levels=[cut_value],
                                   colors=[col], linestyles=[ls], linewidths=1.8)

                    elif pred_mode == "contour_swapped":
                        X_grid_sw = X_grid[:, [1, 0]]
                        z_pred = model.predict(X_grid_sw).reshape(x1_grid.shape)
                        ax.contour(x1_grid, x2_grid, z_pred, levels=[cut_value],
                                   colors=[col], linestyles=[ls], linewidths=1.8)

                    elif pred_mode == "line_x1_to_y":
                        # axes: (m_x1=cv_x1, m_y=cv_x2); cut fixes m_x2
                        X_1d = np.column_stack([x1_axis, np.full_like(x1_axis, cut_value)])
                        y_pred = model.predict(X_1d)
                        ax.plot(x1_axis, y_pred, color=col, linestyle=ls, linewidth=1.8, label=method)

                    elif pred_mode == "line_y_to_x2":
                        # axes: (m_y=cv_x1, m_x1=cv_x2); cut fixes m_x2
                        X_1d = np.column_stack([x2_axis, np.full_like(x2_axis, cut_value)])
                        y_pred = model.predict(X_1d)
                        ax.plot(y_pred, x2_axis, color=col, linestyle=ls, linewidth=1.8, label=method)

                    elif pred_mode == "line_x1_to_y2":
                        # axes: (m_x2=cv_x1, m_y=cv_x2); cut fixes m_x1
                        X_1d = np.column_stack([np.full_like(x1_axis, cut_value), x1_axis])
                        y_pred = model.predict(X_1d)
                        ax.plot(x1_axis, y_pred, color=col, linestyle=ls, linewidth=1.8, label=method)

                    elif pred_mode == "line_y_to_x1":
                        # axes: (m_y=cv_x1, m_x2=cv_x2); cut fixes m_x1
                        X_1d = np.column_stack([np.full_like(x2_axis, cut_value), x2_axis])
                        y_pred = model.predict(X_1d)
                        ax.plot(y_pred, x2_axis, color=col, linestyle=ls, linewidth=1.8, label=method)

            ax.set_xlabel(mapping["x1_label"])
            ax.set_ylabel(mapping["x2_label"])
            ax.set_title(f"{mapping['y_label']} = {cut_value:.2f}")
            ax.grid(True, alpha=0.3)

            legend_handles = []
            if np.any(mask):
                legend_handles.append(ax.scatter([], [], c="red", alpha=0.55, s=20, label="Actual (near level)"))
            if pred_mode is not None:
                for method in [m for m in methods if m in self.results]:
                    handle, = ax.plot([], [], color=colors.get(method, "black"),
                                      linestyle=linestyles.get(method, "-"), linewidth=1.8, label=method)
                    legend_handles.append(handle)
            if legend_handles and cut_idx == 1:
                ax.legend(handles=legend_handles, fontsize=7)

        self.canvas.fig.suptitle(f"Fixed {mapping['y_label']} cuts in input space")
        self.canvas.fig.tight_layout(rect=[0, 0, 1, 0.97])
        self.canvas.draw()

    def plot_shear_cuts(self, methods):
        # Backward-compatible alias; use tilt-angle cuts for all new plots.
        self.plot_tilt_cuts(methods)

    def _normalize_scores(self, values, higher_is_better):
        arr = np.asarray(values, dtype=float)
        if arr.size == 0:
            return arr
        v_min = float(np.min(arr))
        v_max = float(np.max(arr))
        if abs(v_max - v_min) < 1e-12:
            return np.ones_like(arr)
        if higher_is_better:
            return (arr - v_min) / (v_max - v_min)
        return (v_max - arr) / (v_max - v_min)

    def plot_evaluation_bars(self, methods, normalized=False):
        """Bar-based comparison of all evaluation criteria across methods."""
        self.canvas.fig.clear()
        X, _ = self.get_X_y()

        method_names = list(methods)
        if not method_names:
            ax = self.canvas.fig.add_subplot(111)
            ax.text(0.5, 0.5, "No trained methods available.", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            self.canvas.draw()
            return

        mse_vals, mae_vals = [], []
        corr_vals, r2_vals = [], []
        ext_score_vals, ext_lin_vals = [], []
        ops_vals = []
        interpret_vals = []

        for method in method_names:
            metrics = self.results[method]["metrics"]
            model = self.results[method]["model"]

            mse_vals.append(float(metrics.get("mse", 0.0)))
            mae_vals.append(float(metrics.get("mae", 0.0)))
            corr_vals.append(float(metrics.get("correlation", 0.0)))
            r2_vals.append(float(metrics.get("r_squared", 0.0)))

            extrap = self._compute_extrapolation_metrics(model)
            ext_score_vals.append(float(extrap.get("extrapolation_score", 0.0)))
            ext_lin_vals.append(float(extrap.get("extrapolation_linearity_r2", 0.0)))

            ops = metrics.get("prediction_ops")
            if ops is None:
                ops = self._estimate_prediction_ops(method, model, metrics, X)
            ops_vals.append(float(ops))

            interp = metrics.get("interpretability_score")
            if interp is None:
                interp = self._estimate_interpretability_score(method, model, metrics, self.results[method].get("params", {}), X)
            interpret_vals.append(float(interp))

        idx = np.arange(len(method_names))
        width = 0.36

        mse_norm = self._normalize_scores(mse_vals, higher_is_better=False)
        mae_norm = self._normalize_scores(mae_vals, higher_is_better=False)
        corr_norm = self._normalize_scores(corr_vals, higher_is_better=True)
        accuracy_comp = (mse_norm + mae_norm + corr_norm) / 3.0

        if normalized:
            ax = self.canvas.fig.add_subplot(111)
            criteria = [
                ("Accuracy", accuracy_comp, True, "#0a9396"),
                ("Ext.Lin R²", ext_lin_vals, True, "#bb3e03"),
                ("Efficiency↓", ops_vals, False, "#6c757d"),
                ("Interpret.", interpret_vals, True, "#4c956c"),
            ]

            n_crit = len(criteria)
            bar_w = min(0.8 / max(n_crit, 1), 0.14)
            for ci, (label, values, higher_is_better, color) in enumerate(criteria):
                vals_norm = self._normalize_scores(values, higher_is_better=higher_is_better)
                offset = (ci - (n_crit - 1) / 2.0) * bar_w
                ax.bar(idx + offset, vals_norm, width=bar_w, label=label, color=color, alpha=0.9)

            ax.set_ylim(0.0, 1.05)
            ax.set_ylabel("Normalized score (1 = best)")
            ax.set_title("Normalized Evaluation Comparison")
            ax.set_xticks(idx)
            ax.set_xticklabels(method_names, rotation=20)
            ax.grid(axis="y", alpha=0.3)
            ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.14))
            self.canvas.fig.tight_layout()
            self.canvas.draw()
            return

        ax1 = self.canvas.fig.add_subplot(3, 2, 1)
        ax1.bar(idx, accuracy_comp, width=0.55, label="Accuracy composite", color="#0a9396")
        ax1.set_title("Accuracy Criterion (MSE+MAE+Corr, normalized)")
        ax1.set_xticks(idx)
        ax1.set_xticklabels(method_names, rotation=20)
        ax1.grid(axis="y", alpha=0.3)
        ax1.legend(fontsize=8)

        ax2 = self.canvas.fig.add_subplot(3, 2, 2)
        ax2.bar(idx - width / 2, corr_vals, width=width, label="Correlation", color="#005f73")
        ax2.bar(idx + width / 2, r2_vals, width=width, label="R²", color="#0a9396")
        ax2.set_title("Correlation Quality (higher is better)")
        ax2.set_xticks(idx)
        ax2.set_xticklabels(method_names, rotation=20)
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend(fontsize=8)

        ax3 = self.canvas.fig.add_subplot(3, 2, 3)
        ax3.bar(idx - width / 2, ext_score_vals, width=width, label="Ext. score", color="#9b2226")
        ax3.bar(idx + width / 2, ext_lin_vals, width=width, label="Ext. linearity R²", color="#bb3e03")
        ax3.set_title("Extrapolation Behaviour")
        ax3.set_xticks(idx)
        ax3.set_xticklabels(method_names, rotation=20)
        ax3.grid(axis="y", alpha=0.3)
        ax3.legend(fontsize=8)

        ax4 = self.canvas.fig.add_subplot(3, 2, 4)
        ax4.bar(idx, ops_vals, width=0.55, color="#6c757d")
        ax4.set_title("Numerical Efficiency (lower is better)")
        ax4.set_ylabel("Predicted FLOPs")
        ax4.set_xticks(idx)
        ax4.set_xticklabels(method_names, rotation=20)
        ax4.grid(axis="y", alpha=0.3)

        ax5 = self.canvas.fig.add_subplot(3, 2, 5)
        ax5.bar(idx, interpret_vals, width=0.55, color="#4c956c")
        ax5.set_title("Interpretability (higher is better)")
        ax5.set_ylabel("Interpretability Score")
        ax5.set_xticks(idx)
        ax5.set_xticklabels(method_names, rotation=20)
        ax5.grid(axis="y", alpha=0.3)

        self.canvas.fig.suptitle("Method Evaluation Criteria Comparison", y=0.995)
        self.canvas.fig.tight_layout()
        self.canvas.draw()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(240, 240, 240))
    palette.setColor(QPalette.WindowText, Qt.black)
    palette.setColor(QPalette.Base, QColor(255, 255, 255))
    palette.setColor(QPalette.AlternateBase, QColor(225, 225, 225))
    palette.setColor(QPalette.ToolTipBase, QColor(255, 255, 220))
    palette.setColor(QPalette.ToolTipText, Qt.black)
    palette.setColor(QPalette.Text, Qt.black)
    palette.setColor(QPalette.Button, QColor(225, 225, 225))
    palette.setColor(QPalette.ButtonText, Qt.black)
    palette.setColor(QPalette.BrightText, Qt.red)
    palette.setColor(QPalette.Link, QColor(0, 100, 200))
    palette.setColor(QPalette.Highlight, QColor(0, 120, 215))
    palette.setColor(QPalette.HighlightedText, Qt.white)
    app.setPalette(palette)

    window = LMNToolMultiGUI()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()


