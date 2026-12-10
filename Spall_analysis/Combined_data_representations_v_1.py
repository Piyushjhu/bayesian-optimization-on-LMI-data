# %%
import argparse
from pathlib import Path
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import traceback
from mpl_toolkits.mplot3d import Axes3D
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import cross_val_score, train_test_split, learning_curve, validation_curve
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import LassoCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, Matern, ConstantKernel as C, RationalQuadratic
from sklearn.model_selection import cross_val_score
import os
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import logging
from datetime import datetime
import matplotlib.cm as cm
from scipy import stats
import imageio
from PIL import Image
import io

# Enhanced Bayesian Optimization Implementation
class EnhancedBayesianOptimization:
    """
    Enhanced Bayesian Optimization with all improvements demonstrated in tutorial
    
    Key improvements:
    1. GP Ensemble (3 GPs with different noise levels)
    2. Automatic kernel selection via cross-validation
    3. Ensemble acquisition functions (EI + UCB + PI + Entropy)
    4. Batch experiment suggestions (3-5 experiments at once)
    5. Physics-informed constraints
    6. Adaptive exploration parameters
    7. Enhanced uncertainty quantification
    8. Diversity-based selection
    """
    
    def __init__(self, acquisition_functions=['ei', 'ucb', 'pi'], batch_size=5,
                 constraint_handling=True, physics_informed=True, 
                 adaptive_exploration=True, random_state=42):
        
        self.acquisition_functions = acquisition_functions
        self.batch_size = batch_size
        self.constraint_handling = constraint_handling
        self.physics_informed = physics_informed
        self.adaptive_exploration = adaptive_exploration
        self.random_state = random_state
        
        # GP Ensemble - 3 GPs with different noise levels
        self.gp_ensemble = []
        noise_levels = [1e-6, 1e-4, 1e-2]  # Low, medium, high noise
        
        for noise_level in noise_levels:
            # Working kernel configuration (from successful test)
            kernel = (
                C(1.0, (1e-3, 1e3)) * 
                Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=2.5) + 
                WhiteKernel(noise_level=noise_level, noise_level_bounds=(1e-5, 1e-1))
            )
            
            gp = GaussianProcessRegressor(
                kernel=kernel,
                alpha=noise_level,
                optimizer='fmin_l_bfgs_b',
                n_restarts_optimizer=10,
                normalize_y=True,
                random_state=random_state
            )
            self.gp_ensemble.append(gp)
        
        # Acquisition function weights (adaptive)
        self.acquisition_weights = {'ei': 0.4, 'ucb': 0.3, 'pi': 0.2, 'entropy': 0.1}
        
        # Adaptive exploration parameters
        self.xi = 0.01  # Exploration parameter for EI
        self.kappa = 2.576  # Exploration parameter for UCB
        self.initial_xi = 0.01
        self.initial_kappa = 2.576
        
        # Data storage
        self.X_train = None
        self.y_train = None
        self.feature_names = None
        self.target_name = None
        self.bounds = None
        self.is_fitted = False
        
        # Best values tracking
        self.best_x = None
        self.best_y = None
        
    def automatic_kernel_selection(self, X, y):
        """Select best kernel via cross-validation"""
        kernels = {
            'Matern_3/2': C(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=1.5),
            'Matern_5/2': C(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5),
            'RBF': C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0),
            'RationalQuadratic': C(1.0, (1e-3, 1e3)) * RationalQuadratic(length_scale=1.0, alpha=1.0),
            'Matern_1/2': C(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=0.5)
        }
        
        best_kernel = None
        best_score = -np.inf
        best_kernel_name = None
        
        logging.info("Performing automatic kernel selection...")
        
        for name, base_kernel in kernels.items():
            try:
                # Add white noise to each kernel
                kernel = base_kernel + WhiteKernel(noise_level=1e-6)
                
                gp = GaussianProcessRegressor(
                    kernel=kernel,
                    alpha=1e-6,
                    optimizer='fmin_l_bfgs_b',
                    n_restarts_optimizer=3,
                    normalize_y=True,
                    random_state=self.random_state
                )
                
                # Use cross-validation to score kernel
                scores = cross_val_score(gp, X, y, cv=3, scoring='r2', 
                                       error_score='raise')
                mean_score = np.mean(scores)
                
                logging.info(f"  {name}: R² = {mean_score:.4f} ± {np.std(scores):.4f}")
                
                if mean_score > best_score:
                    best_score = mean_score
                    best_kernel = base_kernel
                    best_kernel_name = name
                    
            except Exception as e:
                logging.warning(f"  {name}: Failed ({str(e)})")
                continue
        
        logging.info(f"Selected kernel: {best_kernel_name} (R² = {best_score:.4f})")
        return best_kernel, best_kernel_name
    
    def fit(self, X, y, feature_names=None, target_name='Target'):
        """Fit the enhanced BO model"""
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        self.feature_names = feature_names or [f'Feature_{i}' for i in range(X.shape[1])]
        self.target_name = target_name
        
        # Track best observed value
        best_idx = np.argmax(self.y_train)
        self.best_x = self.X_train[best_idx]
        self.best_y = self.y_train[best_idx]
        
        # Automatic kernel selection
        best_kernel, kernel_name = self.automatic_kernel_selection(self.X_train, self.y_train)
        
        # Update GP ensemble with selected kernel
        noise_levels = [1e-6, 1e-4, 1e-2]
        self.gp_ensemble = []
        
        for noise_level in noise_levels:
            kernel = best_kernel + WhiteKernel(noise_level=noise_level, 
                                             noise_level_bounds=(1e-5, 1e-1))
            
            gp = GaussianProcessRegressor(
                kernel=kernel,
                alpha=noise_level,
                optimizer='fmin_l_bfgs_b',
                n_restarts_optimizer=10,
                normalize_y=True,
                random_state=self.random_state
            )
            
            # Fit GP
            gp.fit(self.X_train, self.y_train)
            self.gp_ensemble.append(gp)
        
        self.is_fitted = True
        
        # Log model performance
        ensemble_score = self.evaluate_ensemble()
        logging.info(f"Enhanced BO fitted successfully:")
        logging.info(f"  Ensemble R² score: {ensemble_score:.4f}")
        logging.info(f"  Number of GPs: {len(self.gp_ensemble)}")
        logging.info(f"  Training samples: {len(self.y_train)}")
        logging.info(f"  Best observed: {self.best_y:.4f}")
    
    def evaluate_ensemble(self):
        """Evaluate ensemble performance"""
        if not self.is_fitted:
            return 0.0
        
        # Get ensemble predictions
        ensemble_pred = self.predict_ensemble(self.X_train)
        
        # Calculate R² score
        ss_res = np.sum((self.y_train - ensemble_pred) ** 2)
        ss_tot = np.sum((self.y_train - np.mean(self.y_train)) ** 2)
        r2_score = 1 - (ss_res / ss_tot)
        
        return r2_score
    
    def predict_ensemble(self, X):
        """Get ensemble predictions (mean of all GPs)"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        X = np.array(X).reshape(-1, self.X_train.shape[1])
        predictions = []
        
        for gp in self.gp_ensemble:
            pred = gp.predict(X)
            predictions.append(pred)
        
        # Average predictions
        ensemble_pred = np.mean(predictions, axis=0)
        return ensemble_pred
    
    def predict_ensemble_with_uncertainty(self, X):
        """Get ensemble predictions with uncertainty"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        X = np.array(X).reshape(-1, self.X_train.shape[1])
        all_means = []
        all_stds = []
        
        for gp in self.gp_ensemble:
            mean, std = gp.predict(X, return_std=True)
            all_means.append(mean)
            all_stds.append(std)
        
        # Ensemble mean and uncertainty
        ensemble_mean = np.mean(all_means, axis=0)
        
        # Combine uncertainties: epistemic (between GPs) + aleatoric (within GPs)
        epistemic_uncertainty = np.std(all_means, axis=0)  # Variance between GPs
        aleatoric_uncertainty = np.mean(all_stds, axis=0)  # Average GP uncertainty
        
        # Total uncertainty (quadrature sum)
        total_uncertainty = np.sqrt(epistemic_uncertainty**2 + aleatoric_uncertainty**2)
        
        return ensemble_mean, total_uncertainty, epistemic_uncertainty, aleatoric_uncertainty
    
    def ensemble_acquisition(self, X_candidates):
        """Calculate ensemble acquisition function values"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        # Get ensemble predictions
        mean_pred, std_pred, _, _ = self.predict_ensemble_with_uncertainty(X_candidates)
        
        acquisition_values = {}
        
        # Expected Improvement
        if 'ei' in self.acquisition_functions:
            ei_values = self._expected_improvement(mean_pred, std_pred)
            acquisition_values['ei'] = ei_values
        
        # Upper Confidence Bound
        if 'ucb' in self.acquisition_functions:
            ucb_values = self._upper_confidence_bound(mean_pred, std_pred)
            acquisition_values['ucb'] = ucb_values
        
        # Probability of Improvement
        if 'pi' in self.acquisition_functions:
            pi_values = self._probability_of_improvement(mean_pred, std_pred)
            acquisition_values['pi'] = pi_values
        
        # Entropy Search (simplified)
        if 'entropy' in self.acquisition_functions:
            entropy_values = self._entropy_search(mean_pred, std_pred)
            acquisition_values['entropy'] = entropy_values
        
        # Weighted ensemble
        ensemble_acq = np.zeros(len(mean_pred))
        total_weight = 0
        
        for func_name, values in acquisition_values.items():
            weight = self.acquisition_weights.get(func_name, 0)
            ensemble_acq += weight * values
            total_weight += weight
        
        if total_weight > 0:
            ensemble_acq /= total_weight
        
        return ensemble_acq, acquisition_values
    
    def _expected_improvement(self, mean, std):
        """Expected Improvement acquisition function"""
        if std.size == 0 or np.all(std <= 0):
            return np.zeros_like(mean)
        
        improvement = mean - self.best_y - self.xi
        z = improvement / std
        
        from scipy.stats import norm
        ei = improvement * norm.cdf(z) + std * norm.pdf(z)
        ei[std <= 0] = 0.0
        
        return ei
    
    def _upper_confidence_bound(self, mean, std):
        """Upper Confidence Bound acquisition function"""
        return mean + self.kappa * std
    
    def _probability_of_improvement(self, mean, std):
        """Probability of Improvement acquisition function"""
        if std.size == 0 or np.all(std <= 0):
            return np.zeros_like(mean)
        
        improvement = mean - self.best_y - self.xi
        z = improvement / std
        
        from scipy.stats import norm
        pi = norm.cdf(z)
        pi[std <= 0] = 0.0
        
        return pi
    
    def _entropy_search(self, mean, std):
        """Simplified Entropy Search acquisition function"""
        # Simplified version: uncertainty weighted by predicted value
        return std * (1 + np.abs(mean - self.best_y))
    
    def apply_physics_constraints(self, X_candidates):
        """Apply physics-informed constraints"""
        if not self.physics_informed:
            return np.ones(len(X_candidates), dtype=bool)
        
        feasible = np.ones(len(X_candidates), dtype=bool)
        
        # Example constraints for spall strength
        if self.feature_names and len(self.feature_names) >= 2:
            if 'strain' in self.feature_names[0].lower() or 'rate' in self.feature_names[0].lower():
                # Strain rate constraints (log10 scale)
                feasible &= (X_candidates[:, 0] >= 5.5) & (X_candidates[:, 0] <= 6.8)
            
            if 'stress' in self.feature_names[1].lower() or 'shock' in self.feature_names[1].lower():
                # Shock stress constraints
                feasible &= (X_candidates[:, 1] >= 5.0) & (X_candidates[:, 1] <= 60.0)
            
            # Physics correlation constraint: higher stress should allow higher strain rates
            if len(X_candidates[0]) >= 2:
                strain_rate_log = X_candidates[:, 0]
                shock_stress = X_candidates[:, 1]
                
                # Simplified physics: log10(strain_rate) should correlate with shock_stress
                expected_min_strain = 5.5 + 0.02 * (shock_stress - 10.0)
                feasible &= strain_rate_log >= expected_min_strain - 0.3  # Some tolerance
        
        return feasible
    
    def select_diverse_batch(self, X_candidates, acquisition_values, n_suggestions):
        """Select diverse batch of experiments"""
        if len(X_candidates) <= n_suggestions:
            return list(range(len(X_candidates)))
        
        selected_indices = []
        
        # First selection: highest acquisition
        best_idx = np.argmax(acquisition_values)
        selected_indices.append(best_idx)
        selected_points = [X_candidates[best_idx]]
        
        # Subsequent selections: balance acquisition and diversity
        for _ in range(n_suggestions - 1):
            remaining_indices = [i for i in range(len(X_candidates)) 
                               if i not in selected_indices]
            
            if not remaining_indices:
                break
            
            best_score = -np.inf
            best_idx = None
            
            for idx in remaining_indices:
                candidate = X_candidates[idx]
                
                # Acquisition score (70% weight)
                acq_score = acquisition_values[idx]
                
                # Diversity score (30% weight): minimum distance to selected points
                min_distance = np.inf
                for selected_point in selected_points:
                    distance = np.linalg.norm(candidate - selected_point)
                    min_distance = min(min_distance, distance)
                
                # Normalize distance (rough approximation)
                max_distance = np.linalg.norm(self.bounds[:, 1] - self.bounds[:, 0])
                normalized_distance = min_distance / max_distance if max_distance > 0 else 0
                
                # Combined score
                combined_score = (0.7 * acq_score / np.max(acquisition_values) + 
                                0.3 * normalized_distance)
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_idx = idx
            
            if best_idx is not None:
                selected_indices.append(best_idx)
                selected_points.append(X_candidates[best_idx])
        
        return selected_indices
    
    def suggest_batch_experiments(self, bounds, n_suggestions=None):
        """Suggest batch of experiments"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        if n_suggestions is None:
            n_suggestions = self.batch_size
        
        self.bounds = np.array(bounds)
        
        # Update adaptive exploration parameters
        if self.adaptive_exploration:
            n_obs = len(self.y_train)
            progress_factor = min(n_obs / 20.0, 1.0)  # Normalize by expected total experiments
            
            self.xi = self.initial_xi * np.exp(-progress_factor)
            self.kappa = self.initial_kappa * (1 - 0.5 * progress_factor)  # Reduce more gradually
        
        # Generate candidate points
        n_candidates = 2000
        np.random.seed(self.random_state)
        
        X_candidates = np.random.uniform(
            low=self.bounds[:, 0], 
            high=self.bounds[:, 1], 
            size=(n_candidates, len(self.bounds))
        )
        
        # Apply physics constraints
        feasible_mask = self.apply_physics_constraints(X_candidates)
        X_feasible = X_candidates[feasible_mask]
        
        logging.info(f"Generated {len(X_feasible)} feasible candidates from {n_candidates} total")
        
        if len(X_feasible) == 0:
            logging.warning("No feasible candidates found, using unconstrained candidates")
            X_feasible = X_candidates
        
        # Calculate ensemble acquisition values
        ensemble_acq, individual_acq = self.ensemble_acquisition(X_feasible)
        
        # Select diverse batch
        selected_indices = self.select_diverse_batch(X_feasible, ensemble_acq, n_suggestions)
        
        # Get selected experiments
        suggested_experiments = X_feasible[selected_indices]
        suggested_acquisition_values = ensemble_acq[selected_indices]
        
        logging.info(f"Enhanced BO suggested {len(suggested_experiments)} experiments")
        logging.info(f"Acquisition values: {suggested_acquisition_values}")
        logging.info(f"Adaptive parameters: xi={self.xi:.4f}, kappa={self.kappa:.4f}")
        
        return suggested_experiments, suggested_acquisition_values

# Bayesian Optimization import (optional, will handle import errors gracefully)
try:
    from bayesian_optimization_spall import BayesianOptimizationSpall, load_spall_data
    BO_AVAILABLE = True
except ImportError:
    BO_AVAILABLE = False
    logging.warning("Bayesian Optimization module not available. Option 8 will be disabled.")

# Enhanced BO is always available (integrated directly)
ENHANCED_BO_AVAILABLE = True

# --- Configuration and Setup ---
def setup_logging(log_dir):
    """Set up logging configuration"""
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'analysis_log_{timestamp}.txt')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return log_file

def setup_plots_directory(plots_dir):
    """Create and return plots directory path"""
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)
    return plots_dir

# --- Data Loading and Preprocessing ---
def load_data(file_path):
    """Load and preprocess the dataset"""
    try:
        df = pd.read_csv(file_path)
        logging.info("Successfully loaded data file")
        logging.info(f"Columns in the dataset: {df.columns.tolist()}")
        logging.info(f"Unique materials in the dataset: {df['Material'].unique()}")
        
        # The August 2025 input stored the plotted stress under the older name.
        if 'shock stress (GPa)' not in df.columns and 'Hugoniot Stress (GPa)' in df.columns:
            df['shock stress (GPa)'] = df['Hugoniot Stress (GPa)']

        # Basic preprocessing
        df = df.dropna(subset=['Spall Strength (GPa)'])
        df = df[df['Spall Strength (GPa)'] >= 2.0]
        df = df.rename(columns={
            'Energy': 'Laser Energy',
            'Base Pressure': 'Vacuum Pressure'  # Rename Base Pressure to Vacuum Pressure
        })
        
        return df
    except Exception as e:
        logging.error(f"Error loading data: {str(e)}")
        raise

def remove_outliers_regression_confidence(df, feature_cols, target_col):
    """Remove data points beyond 95% confidence margin of regression trend line at each shock stress value"""
    df_clean = df.copy()
    
    # Group by material
    materials = df_clean['Material'].unique()
    
    for material in materials:
        material_data = df_clean[df_clean['Material'] == material].copy()
        logging.info(f"\nProcessing {material} material for regression-based outlier removal...")
        
        if len(material_data) < 10:
            logging.warning(f"Insufficient data for {material}: {len(material_data)} samples")
            continue
        
        # Prepare data for regression (log10 strain rate vs spall strength)
        # Remove any rows with invalid strain rate or spall strength values
        valid_mask = (material_data['Strain Rate (s^-1)'] > 0) & (material_data['Spall Strength (GPa)'] > 0)
        material_data_valid = material_data[valid_mask].copy()
        
        if len(material_data_valid) < 10:
            logging.warning(f"Insufficient valid data for {material}: {len(material_data_valid)} samples")
            continue
        
        # Calculate log10 strain rate and check for any remaining NaN values
        log_strain_rate = np.log10(material_data_valid['Strain Rate (s^-1)'].values)
        spall_strength = material_data_valid['Spall Strength (GPa)'].values
        
        # Remove any rows with NaN values
        valid_indices = ~(np.isnan(log_strain_rate) | np.isnan(spall_strength))
        log_strain_rate = log_strain_rate[valid_indices]
        spall_strength = spall_strength[valid_indices]
        material_data_valid = material_data_valid[valid_indices]
        
        if len(material_data_valid) < 10:
            logging.warning(f"Insufficient data after NaN removal for {material}: {len(material_data_valid)} samples")
            continue
        
        # Reshape for regression
        X_reg = log_strain_rate.reshape(-1, 1)
        y_reg = spall_strength
        
        # Fit linear regression
        from sklearn.linear_model import LinearRegression
        reg = LinearRegression()
        reg.fit(X_reg, y_reg)
        
        # Calculate predictions and residuals
        y_pred = reg.predict(X_reg)
        residuals = y_reg - y_pred
        
        # Calculate standard error of regression
        n = len(y_reg)
        p = 1  # number of predictors
        mse = np.sum(residuals**2) / (n - p - 1)
        se_regression = np.sqrt(mse)
        
        # Calculate 95% confidence interval (t-distribution)
        t_value = stats.t.ppf(0.975, df=n-p-1)  # 95% confidence level
        
        # Calculate confidence interval width
        ci_width = t_value * se_regression
        
        logging.info(f"  {material} regression: y = {reg.coef_[0]:.3f}*log10(strain_rate) + {reg.intercept_:.3f}")
        logging.info(f"  Standard error: {se_regression:.3f} GPa")
        logging.info(f"  95% CI width: ±{ci_width:.3f} GPa")
        
        # Calculate upper and lower bounds for each prediction
        upper_bound = y_pred + ci_width
        lower_bound = y_pred - ci_width
        
        # Ensure lower bound doesn't go below reasonable spall strength
        min_spall = 1.0  # Minimum reasonable spall strength in GPa
        lower_bound = np.maximum(lower_bound, min_spall)
        
        # Identify outliers beyond 95% confidence margin
        outliers = (y_reg < lower_bound) | (y_reg > upper_bound)
        outlier_count = outliers.sum()
        
        if outlier_count > 0:
            logging.info(f"  Removing {outlier_count} outliers from {material} (beyond 95% CI of regression trend)")
            logging.info(f"  {material} data range after removal: {y_reg[~outliers].min():.2f} to {y_reg[~outliers].max():.2f} GPa")
            
            # Remove outliers from the main dataframe
            outlier_indices = material_data_valid[outliers].index
            df_clean = df_clean.drop(outlier_indices)
        else:
            logging.info(f"  No outliers found for {material}")
    
    logging.info(f"\nFinal dataset after regression-based outlier removal: {len(df_clean)} rows")
    return df_clean

# --- Plotting Functions ---
def plot_combined_spall_effect(df, plots_dir):
    """Generate combined scatter plot of spall strength vs key parameters"""
    params = [
        'Vacuum Pressure',
        'Flyer Column Location',
        'Flyer Row Location',
        'Sample Thickness',
        'Return Signal Strength'
    ]
    
    # Create a mapping for display names with units
    display_names = {
        'Vacuum Pressure': 'Vacuum Pressure (mTorr)',
        'Flyer Column Location': 'Flyer Column Location',
        'Flyer Row Location': 'Flyer Row Location',
        'Sample Thickness': 'Sample Thickness (μm)',
        'Return Signal Strength': 'Return Signal Strength (dB)',
        'Spall Strength (GPa)': 'Spall Strength (GPa)',
        'Laser Energy': 'Laser Energy (mJ)'
    }
    
    color_map = {
        'Poly': '#00ffff',  # Cyan
        'Nano': '#ff0000',  # Red
        'Other': '#808080'  # Gray
    }
    
    try:
        logging.info("\nGenerating combined spall effect plot:")
        logging.info(f"Number of rows in dataframe: {len(df)}")
        logging.info(f"Available materials: {df['Material'].unique()}")
        
        # Verify required columns
        required_cols = ['Vacuum Pressure', 'Laser Energy'] + [col for col in params if col != 'Vacuum Pressure'] + ['Material', 'Spall Strength (GPa)']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Create subplots - 2x3 grid for 5 scatter plots and 1 LASSO plot
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        # Plot scatter plots
        for i, param in enumerate(params):
            ax = axes[i]
            logging.info(f"\nProcessing parameter {param}:")
            
            for mat_type, color in color_map.items():
                if mat_type == 'Other':
                    mask = ~df['Material'].isin(['Poly', 'Nano'])
                else:
                    mask = df['Material'] == mat_type
                
                if mask.any():
                    data_points = df.loc[mask, [param, 'Spall Strength (GPa)']].dropna()
                    if len(data_points) > 0:
                        logging.info(f"  {mat_type}: {len(data_points)} points")
                        ax.scatter(data_points[param], 
                                 data_points['Spall Strength (GPa)'],
                                 color=color,
                                 alpha=0.8,
                                 edgecolors='k',
                                 linewidths=0.5,
                                 label=f'{mat_type} (n={len(data_points)})')
                    else:
                        logging.info(f"  {mat_type}: No valid data points")
            
            ax.set_xlabel(display_names[param])
            ax.set_ylabel('Spall Strength (GPa)')
            ax.set_title(f'Spall Strength vs {display_names[param]}')
            ax.legend()
            ax.grid(False)
            
            # Add subplot label (a, b, c, d, e)
            ax.text(0.02, 0.98, chr(97 + i), transform=ax.transAxes, 
                   fontsize=16, fontweight='bold', va='top')
        
        # Add LASSO plot as the 6th subplot
        ax_lasso = axes[5]
        
        # Prepare data for LASSO
        feature_cols = ['Laser Energy', 'Vacuum Pressure', 
                       'Flyer Column Location', 'Flyer Row Location', 
                       'Sample Thickness', 'Return Signal Strength']
        
        X = df[feature_cols].copy()
        y = df['Spall Strength (GPa)'].copy()
        
        # Log information about missing values
        missing_info = X.isnull().sum()
        logging.info("\nMissing values in features before imputation:")
        for col, count in missing_info.items():
            if count > 0:
                logging.info(f"{col}: {count} missing values")
        
        # Handle missing values
        imputer = SimpleImputer(strategy='mean')
        X_imputed = imputer.fit_transform(X)
        X_imputed = pd.DataFrame(X_imputed, columns=feature_cols)
        
        # Log information about imputed values
        logging.info("\nImputation strategy: mean")
        for col in feature_cols:
            if missing_info[col] > 0:
                logging.info(f"Imputed {missing_info[col]} values in {col} with mean: {X_imputed[col].mean():.2f}")
        
        # Scale the features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_imputed)
        X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)
        
        # Fit LASSO with cross-validation
        lasso = LassoCV(cv=5, random_state=42, max_iter=10000)
        lasso.fit(X_scaled, y)
        
        # Log LASSO results for verification
        logging.info("\nLASSO Results:")
        logging.info(f"Optimal alpha: {lasso.alpha_:.6f}")
        logging.info(f"R² score: {lasso.score(X_scaled, y):.4f}")
        
        # Get coefficients and their standard deviations
        coefficients = pd.DataFrame({
            'Feature': feature_cols,
            'Coefficient': lasso.coef_,
            'Abs_Coefficient': np.abs(lasso.coef_)
        })
        
        # Log coefficient signs for verification
        logging.info("\nLASSO Coefficients (before sorting):")
        for _, row in coefficients.iterrows():
            sign = "positive" if row['Coefficient'] > 0 else "negative"
            logging.info(f"{row['Feature']}: {row['Coefficient']:.4f} ({sign} effect)")
        
        # Check if Laser Energy has positive effect
        laser_energy_coef = coefficients[coefficients['Feature'] == 'Laser Energy']['Coefficient'].iloc[0]
        if laser_energy_coef > 0:
            logging.info(f"✓ Laser Energy has positive effect: {laser_energy_coef:.4f}")
        else:
            logging.warning(f"⚠ Laser Energy has negative effect: {laser_energy_coef:.4f}")
        
        # Diagnostic information for zero coefficients
        logging.info("\nDiagnostic Information:")
        for feature in feature_cols:
            coef = coefficients[coefficients['Feature'] == feature]['Coefficient'].iloc[0]
            if abs(coef) < 1e-10:  # Check if coefficient is effectively zero
                logging.info(f"\n{feature} coefficient is zero. Possible reasons:")
                
                # Check data statistics
                feature_data = X_imputed[feature]
                logging.info(f"  - Data range: {feature_data.min():.3f} to {feature_data.max():.3f}")
                logging.info(f"  - Standard deviation: {feature_data.std():.3f}")
                logging.info(f"  - Correlation with Spall Strength: {feature_data.corr(y):.3f}")
                
                # Check for low variance
                if feature_data.std() < 0.1:
                    logging.info(f"  - Low variance detected (std < 0.1)")
                
                # Check for low correlation
                if abs(feature_data.corr(y)) < 0.1:
                    logging.info(f"  - Low correlation with target (|r| < 0.1)")
                
                # Check for multicollinearity
                correlations = X_imputed.corr()[feature].abs()
                high_corr_features = correlations[correlations > 0.8].index.tolist()
                if len(high_corr_features) > 1:
                    logging.info(f"  - High correlation with other features: {high_corr_features}")
        
        # Log overall model information
        logging.info(f"\nModel Summary:")
        logging.info(f"  - Number of features: {len(feature_cols)}")
        logging.info(f"  - Number of non-zero coefficients: {np.sum(np.abs(lasso.coef_) > 1e-10)}")
        logging.info(f"  - Regularization strength (alpha): {lasso.alpha_:.6f}")
        
        # Save LASSO results to CSV
        lasso_results = coefficients.copy()
        lasso_results['Effect'] = lasso_results['Coefficient'].apply(lambda x: 'Positive' if x > 0 else 'Negative')
        lasso_results['Display_Name'] = lasso_results['Feature'].map(display_names)
        
        # Add model performance metrics
        model_metrics = pd.DataFrame({
            'Metric': ['Optimal_Alpha', 'R2_Score', 'Laser_Energy_Positive'],
            'Value': [lasso.alpha_, lasso.score(X_scaled, y), laser_energy_coef > 0]
        })
        
        # Save to CSV
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        lasso_csv_file = os.path.join(plots_dir, f'LASSO_parameters_{timestamp}.csv')
        lasso_results.to_csv(lasso_csv_file, index=False)
        logging.info(f"Saved LASSO parameters to: {lasso_csv_file}")
        
        # Save model metrics to separate CSV
        metrics_csv_file = os.path.join(plots_dir, f'LASSO_model_metrics_{timestamp}.csv')
        model_metrics.to_csv(metrics_csv_file, index=False)
        logging.info(f"Saved LASSO model metrics to: {metrics_csv_file}")
        
        # Sort by absolute coefficient value
        coefficients = coefficients.sort_values('Abs_Coefficient', ascending=True)
        
        # Create horizontal bar plot
        y_pos = np.arange(len(coefficients))
        
        # Only plot bars for non-zero coefficients
        non_zero_mask = coefficients['Abs_Coefficient'] > 1e-10
        non_zero_pos = y_pos[non_zero_mask]
        non_zero_values = coefficients.loc[non_zero_mask, 'Abs_Coefficient']
        
        bars = ax_lasso.barh(non_zero_pos, non_zero_values)
        
        # Add feature labels with units
        labels = [display_names[col] for col in coefficients['Feature']]
        ax_lasso.set_yticks(y_pos)
        ax_lasso.set_yticklabels(labels)
        
        # Add coefficient values as text (only for non-zero coefficients)
        for i, (abs_coef, bar) in enumerate(zip(non_zero_values, bars)):
            # Calculate text position within the bar
            x_pos = abs_coef * 0.5
            
            # Add text with background for better visibility
            ax_lasso.text(x_pos, non_zero_pos[i], f'{abs_coef:.3f}', 
                         va='center', 
                         ha='center',
                         color='black',
                         fontweight='bold',
                         bbox=dict(facecolor='white', 
                                 edgecolor='none',
                                 alpha=0.8,
                                 pad=1))
        
        # Set x-axis limits to ensure all text is visible
        if len(non_zero_values) > 0:
            ax_lasso.set_xlim(0, max(non_zero_values) * 1.1)
        else:
            ax_lasso.set_xlim(0, 0.1)  # Default range if all coefficients are zero
        
        ax_lasso.set_xlabel('Absolute LASSO Coefficient (Standardized)')
        ax_lasso.set_title('LASSO Coefficient Magnitudes for Spall Strength')
        ax_lasso.grid(False)
        
        # Add subplot label (f)
        ax_lasso.text(0.02, 0.98, 'f', transform=ax_lasso.transAxes, 
                     fontsize=16, fontweight='bold', va='top')
        
        # Adjust layout to prevent label cutoff
        plt.tight_layout()
        output_file = os.path.join(plots_dir, 'combined_spall_strength_effect.png')
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        logging.info(f"Successfully saved combined plot to: {output_file}")
        plt.close()
        
    except Exception as e:
        logging.error(f"Error generating combined plot: {str(e)}")
        import traceback
        logging.error(f"Full error traceback:\n{traceback.format_exc()}")
        plt.close('all')

def filter_2sigma_data(df, feature_cols, target_col):
    """Filter data to keep only points within 2-sigma for each material"""
    df_curated = pd.DataFrame()
    
    for material in df['Material'].unique():
        material_data = df[df['Material'] == material].copy()
        logging.info(f"\nCurating {material} data with 2-sigma filter...")
        logging.info(f"  Original {material} data points: {len(material_data)}")
        
        # Calculate z-scores for each feature and target
        for col in feature_cols + [target_col]:
            if col in material_data.columns:
                mean_val = material_data[col].mean()
                std_val = material_data[col].std()
                z_scores = np.abs((material_data[col] - mean_val) / std_val)
                
                # Keep only points within 2-sigma
                within_2sigma = z_scores <= 2.0
                material_data = material_data[within_2sigma]
                
                logging.info(f"  After {col} 2-sigma filter: {len(material_data)} points")
        
        df_curated = pd.concat([df_curated, material_data], ignore_index=True)
        logging.info(f"  Final {material} curated data points: {len(material_data)}")
    
    logging.info(f"Total curated data points: {len(df_curated)}")
    return df_curated

def plot_svr_interactive_surfaces(df, plots_dir):
    """Generate SVR interactive surface plots for Poly and Nano with curated 2-sigma data"""
    try:
        logging.info("\nGenerating SVR interactive surface plots with curated 2-sigma data...")
        
        # Define features for SVR modeling - using Strain Rate and Shock Stress
        feature_cols = ['Strain Rate (s^-1)', 'shock stress (GPa)']
        target_col = 'Spall Strength (GPa)'
        
        # Filter data to only include Poly and Nano materials
        materials_to_plot = ['Poly', 'Nano']
        df_filtered = df[df['Material'].isin(materials_to_plot)].copy()
        
        logging.info(f"Filtered data for SVR plots: {len(df_filtered)} rows")
        logging.info(f"Materials included: {df_filtered['Material'].unique()}")
        
        # Handle missing values - more thorough cleaning
        df_clean = df_filtered.dropna(subset=feature_cols + [target_col])
        logging.info(f"After removing missing values: {len(df_clean)} rows")
        
        # Apply 2-sigma data curation
        df_clean = filter_2sigma_data(df_clean, feature_cols, target_col)
        
        # Additional data validation
        # Check for negative or zero strain rates (which would cause log10 issues)
        invalid_strain_rate = df_clean['Strain Rate (s^-1)'] <= 0
        if invalid_strain_rate.any():
            logging.warning(f"Found {invalid_strain_rate.sum()} samples with invalid strain rate (≤0), removing them")
            df_clean = df_clean[~invalid_strain_rate]
            logging.info(f"After removing invalid strain rates: {len(df_clean)} rows")
        
        # Check for negative spall strength
        invalid_spall = df_clean['Spall Strength (GPa)'] <= 0
        if invalid_spall.any():
            logging.warning(f"Found {invalid_spall.sum()} samples with invalid spall strength (≤0), removing them")
            df_clean = df_clean[~invalid_spall]
            logging.info(f"After removing invalid spall strength: {len(df_clean)} rows")
        
        # Check for negative shock stress
        invalid_shock = df_clean['shock stress (GPa)'] <= 0
        if invalid_shock.any():
            logging.warning(f"Found {invalid_shock.sum()} samples with invalid shock stress (≤0), removing them")
            df_clean = df_clean[~invalid_shock]
            logging.info(f"After removing invalid shock stress: {len(df_clean)} rows")
        
        if len(df_clean) < 10:
            logging.warning("Insufficient data for SVR modeling after cleaning")
            return
        
        # Log data statistics
        logging.info(f"\nData statistics after cleaning:")
        logging.info(f"Strain Rate range: {df_clean['Strain Rate (s^-1)'].min():.2e} to {df_clean['Strain Rate (s^-1)'].max():.2e}")
        logging.info(f"Shock Stress range: {df_clean['shock stress (GPa)'].min():.2f} to {df_clean['shock stress (GPa)'].max():.2f}")
        logging.info(f"Spall Strength range: {df_clean['Spall Strength (GPa)'].min():.2f} to {df_clean['Spall Strength (GPa)'].max():.2f}")
        
        # Remove data points beyond 95% confidence margin of regression trend
        logging.info("\nRemoving data points beyond 95% confidence margin of regression trend...")
        
        # Remove outliers beyond 95% confidence margin of regression trend
        df_clean = remove_outliers_regression_confidence(df_clean, feature_cols, target_col)
        logging.info(f"After regression-based outlier removal: {len(df_clean)} rows")

        # Drop any rows with NaN or infinite values in features or target
        before_drop = len(df_clean)
        df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
        df_clean = df_clean.dropna(subset=feature_cols + [target_col])
        after_drop = len(df_clean)
        if after_drop < before_drop:
            logging.info(f"Dropped {before_drop - after_drop} rows with NaN or infinite values after outlier removal. Remaining: {after_drop}")
        if len(df_clean) < 10:
            logging.warning("Insufficient data for SVR modeling after cleaning")
            return
        
        # Prepare data
        X = df_clean[feature_cols].copy()
        y = df_clean[target_col].copy()
        
        # Apply log10 transformation to strain rate for modeling
        X['Strain Rate (s^-1)'] = np.log10(X['Strain Rate (s^-1)'])
        
        # Final check for any remaining NaN values
        if X.isnull().any().any() or y.isnull().any():
            logging.error("Still found NaN values after cleaning, removing them")
            valid_mask = ~(X.isnull().any(axis=1) | y.isnull())
            X = X[valid_mask]
            y = y[valid_mask]
            df_clean = df_clean[valid_mask]
            logging.info(f"Final data size after NaN removal: {len(df_clean)} rows")
        
        # Scale features (strain rate is now in log10 scale)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)
        
        # Create combined surface plot for both materials
        logging.info("\nCreating combined surface plot for both materials...")
        
        # Create figure with secondary y-axis
        fig = go.Figure()
        
        # Use Strain Rate vs Shock Stress for combined plot
        feat1, feat2 = 'Strain Rate (s^-1)', 'shock stress (GPa)'
        
        # Color mapping
        color_map = {
            'Poly': '#00ffff',  # Cyan
            'Nano': '#ff0000'   # Red
        }
        
        # Store data for interactive updates
        material_data_dict = {}
        scaler_dict = {}
        
        # Create a single SVR model that can be updated dynamically
        svr_model_poly = None
        svr_model_nano = None
        
        for i, material in enumerate(materials_to_plot):
            material_data = df_clean[df_clean['Material'] == material]
            
            if len(material_data) < 5:
                logging.warning(f"Insufficient data for {material}: {len(material_data)} samples")
                continue
            
            logging.info(f"Processing {material} material: {len(material_data)} samples")
            
            # Store data for interactive updates
            material_data_dict[material] = material_data.copy()
            
            # Prepare material-specific data
            X_mat = material_data[feature_cols].copy()
            y_mat = material_data[target_col].copy()
            
            # Remove any invalid strain rate values before log10 transformation
            valid_mask = X_mat['Strain Rate (s^-1)'] > 0
            X_mat = X_mat[valid_mask]
            y_mat = y_mat[valid_mask]
            
            if len(X_mat) < 5:
                logging.warning(f"Insufficient valid data for {material}: {len(X_mat)} samples")
                continue
            
            X_mat['Strain Rate (s^-1)'] = np.log10(X_mat['Strain Rate (s^-1)'])
            
            # Final check for any remaining NaN values
            if X_mat.isnull().any().any() or y_mat.isnull().any():
                logging.warning(f"Found NaN values in {material} data, skipping")
                continue
            
            # Scale material-specific data
            X_mat_scaled = scaler.transform(X_mat)
            X_mat_scaled = pd.DataFrame(X_mat_scaled, columns=feature_cols)
            
            # Store scaler for this material
            scaler_dict[material] = scaler
            
            # Create initial SVR model with parameters optimized for smoother surfaces (less sensitive to local variations)
            if material == 'Poly':
                svr_model_poly = SVR(
                    kernel='rbf',     # RBF kernel for better fit
                    C=0.8,           # Lower C for more regularization and smoother surface
                    epsilon=0.2,     # Higher epsilon for more tolerance and smoother surface
                    gamma=0.1,       # Lower gamma for broader influence and less local sensitivity
                    max_iter=3000
                )
                svr_model_poly.fit(X_mat_scaled, y_mat)
            else:  # Nano
                svr_model_nano = SVR(
                    kernel='rbf',     # RBF kernel for better fit
                    C=1.0,           # Lower C for more regularization and smoother surface
                    epsilon=0.18,    # Higher epsilon for more tolerance and smoother surface
                    gamma=0.12,      # Lower gamma for broader influence and less local sensitivity
                    max_iter=3000
                )
                svr_model_nano.fit(X_mat_scaled, y_mat)
            
            # Get ranges for the two features
            # For Strain Rate, use log10 scale with fixed range as requested
            strain_rate_min_log = 5.9  # Fixed minimum as requested
            strain_rate_max_log = 6.4  # Fixed maximum as requested
            feat1_range = np.linspace(strain_rate_min_log, strain_rate_max_log, 25)  # Reduced from 30
            feat2_range = np.linspace(X_mat[feat2].min(), X_mat[feat2].max(), 25)  # Reduced from 30
            
            # Create meshgrid
            X1, X2 = np.meshgrid(feat1_range, feat2_range)
            
            # Create prediction grid
            pred_grid = np.zeros((625, len(feature_cols)))  # Reduced from 900 (25x25 instead of 30x30)
            pred_grid[:, feature_cols.index(feat1)] = X1.flatten()
            pred_grid[:, feature_cols.index(feat2)] = X2.flatten()
            
            # Scale the prediction grid
            pred_grid_scaled = scaler.transform(pred_grid)
            
            # Make predictions using the appropriate model
            if material == 'Poly':
                predictions = svr_model_poly.predict(pred_grid_scaled)
            else:
                predictions = svr_model_nano.predict(pred_grid_scaled)
            
            predictions = predictions.reshape(X1.shape)
            
            # X1 is already log10(Strain Rate)
            X1_log10 = X1
            
            # Create surface plot with proper color coding
            # Note: x=log10(strain_rate), y=shock_stress, z=spall_strength
            surface = go.Surface(
                x=X1_log10,  # log10(Strain Rate) - x-axis
                y=X2,  # Shock Stress - y-axis
                z=predictions,  # Spall Strength - z-axis
                colorscale=[[0, color_map[material]], [1, color_map[material]]],
                name=f'This Work ({material}) SVR Surface',
                showscale=False,  # Removed colorbar to save space
                opacity=0.7,
                hoverinfo='x+y+z+name',
                visible=True
            )
            
            fig.add_trace(surface)
            
            # Add scatter points of actual data
            scatter = go.Scatter3d(
                x=np.log10(material_data['Strain Rate (s^-1)']),  # log10(Strain Rate) - x-axis
                y=material_data['shock stress (GPa)'],  # Shock Stress - y-axis
                z=material_data['Spall Strength (GPa)'],  # Spall Strength - z-axis
                mode='markers',
                marker=dict(
                    size=6,  # Doubled from 3 to 6
                    color=color_map[material],
                    opacity=0.8,
                    line=dict(color='black', width=1.0)  # Also increased line width
                ),
                name=f'This Work ({material}) Data Points',
                text=[f'{material}<br>log10(Strain Rate): {np.log10(x):.2f}<br>Shock Stress: {y:.1f} GPa<br>Spall Strength: {z:.2f} GPa' 
                      for x, y, z in zip(material_data['Strain Rate (s^-1)'], 
                                       material_data['shock stress (GPa)'], 
                                       material_data['Spall Strength (GPa)'])],
                hoverinfo='text',
                showlegend=False
            )
            
            fig.add_trace(scatter)
        
        # Update layout with better styling and increased font sizes (50% larger)
        fig.update_layout(
            title=dict(
                text=f'SVR Surface Plots: log₁₀(Strain Rate) vs Shock Stress (Curated 2σ Data)',
                x=0.5,
                font=dict(size=35, color='black')  # Increased by 50% from 23
            ),
            scene=dict(
                xaxis_title='log₁₀(Strain Rate (s⁻¹))',  # x-axis: log10 strain rate
                yaxis_title='Shock Stress (GPa)',  # y-axis: shock stress
                zaxis_title='Spall Strength (GPa)',  # z-axis: spall strength
                xaxis=dict(
                    range=[5.9, 6.4],  # Fixed range as requested
                    title_font=dict(size=26),  # Increased by 50% from 17
                    tickfont=dict(size=21),   # Increased by 50% from 14
                    linewidth=3,              # Thicker axis lines
                    gridwidth=2               # Thicker grid lines
                ),
                yaxis=dict(
                    range=[df_clean['shock stress (GPa)'].min(), 
                           df_clean['shock stress (GPa)'].max()],
                    title_font=dict(size=26),  # Increased by 50% from 17
                    tickfont=dict(size=21),   # Increased by 50% from 14
                    linewidth=3,              # Thicker axis lines
                    gridwidth=2               # Thicker grid lines
                ),
                zaxis=dict(
                    range=[df_clean['Spall Strength (GPa)'].min(), 
                           df_clean['Spall Strength (GPa)'].max()],
                    title_font=dict(size=26),  # Increased by 50% from 17
                    tickfont=dict(size=21),   # Increased by 50% from 14
                    linewidth=3,              # Thicker axis lines
                    gridwidth=2               # Thicker grid lines
                ),
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                ),
                aspectmode='cube',
                aspectratio=dict(x=1, y=1, z=1)
            ),
            width=1200,
            height=800,
            showlegend=True,
            legend=dict(
                x=0.02,
                y=0.98,
                bgcolor='rgba(255,255,255,0.9)',
                bordercolor='black',
                borderwidth=3,                      # Thicker legend border
                font=dict(size=14)                  # Reduced by 25% from 18
            ),
            margin=dict(l=0, r=0, t=80, b=0),       # Increased top margin for larger title
            template='plotly_white',
            # Add thicker plot box border
            plot_bgcolor='rgba(240,240,240,0.3)',   # Light background
            paper_bgcolor='rgba(255,255,255,1)'
        )
        
        # Add view tabs and data/surface options
        fig.update_layout(
            updatemenus=[
                # Camera view controls
                dict(
                    type="buttons",
                    direction="down",
                    pad=dict(r=20, t=20),
                    showactive=True,
                    x=0.98,
                    xanchor="right",
                    y=0.98,
                    yanchor="top",
                    bgcolor="rgba(255,255,255,0.9)",
                    bordercolor="black",
                    borderwidth=3,              # Thicker button border
                    font=dict(size=14),         # Reduced by 25% from 18
                    buttons=list([
                        dict(
                            args=[{"scene.camera": dict(eye=dict(x=1.5, y=1.5, z=1.5))}],
                            label="Default View",
                            method="relayout"
                        ),
                        dict(
                            args=[{"scene.camera": dict(eye=dict(x=2, y=0, z=0))}],
                            label="Strain Rate View",
                            method="relayout"
                        ),
                        dict(
                            args=[{"scene.camera": dict(eye=dict(x=0, y=2, z=0))}],
                            label="Shock Stress View",
                            method="relayout"
                        ),
                        dict(
                            args=[{"scene.camera": dict(eye=dict(x=0, y=0, z=2))}],
                            label="Spall Strength View",
                            method="relayout"
                        )
                    ])
                ),
                # Data/Surface display options
                dict(
                    type="buttons",
                    direction="down",
                    pad=dict(r=20, t=80),
                    showactive=True,
                    x=0.98,
                    xanchor="right",
                    y=0.98,
                    yanchor="top",
                    bgcolor="rgba(255,255,255,0.9)",
                    bordercolor="black",
                    borderwidth=3,              # Thicker button border
                    font=dict(size=14),         # Reduced by 25% from 18
                    buttons=list([
                        dict(
                            args=[{"visible": [False, False, True, True]}],  # Hide surfaces, show data
                            label="Data Only",
                            method="restyle"
                        ),
                        dict(
                            args=[{"visible": [True, True, True, True]}],  # Show both surfaces and data
                            label="Data + Surface",
                            method="restyle"
                        ),
                        dict(
                            args=[{"visible": [True, True, False, False]}],  # Show surfaces only
                            label="Surface Only",
                            method="restyle"
                        )
                    ])
                )
            ]
        )
        
        # Save combined plot as HTML file
        output_file = os.path.join(plots_dir, f'combined_surface_plot_poly_nano_svr_interactive.html')
        
        # Add JavaScript for interactive view controls
        js_code = """
        <script>
        // Add info display
        function showInfo() {
            let infoDiv = document.createElement('div');
            infoDiv.style.cssText = `
                position: fixed;
                bottom: 20px;
                left: 20px;
                background: rgba(0,0,0,0.8);
                color: white;
                padding: 15px;
                border-radius: 5px;
                z-index: 1001;
                font-family: Arial, sans-serif;
                font-size: 14px;  /* Reduced by 25% from 18px */
            `;
            infoDiv.innerHTML = `
                <strong>🎛️ Interactive Controls:</strong><br>
                <strong>Camera Views:</strong><br>
                • Default View<br>
                • Strain Rate View<br>
                • Shock Stress View<br>
                • Spall Strength View<br>
                <strong>Display Options:</strong><br>
                • Data Only<br>
                • Data + Surface<br>
                • Surface Only<br>
                <small>Use the dropdown buttons in the top-right corner</small>
            `;
            document.body.appendChild(infoDiv);
            
            setTimeout(() => {
                if (infoDiv.parentNode) {
                    infoDiv.remove();
                }
            }, 10000);
        }
        
        // Show info on page load
        document.addEventListener('DOMContentLoaded', function() {
            setTimeout(showInfo, 2000);
        });
        </script>
        """
        
        # Write the HTML with JavaScript
        fig.write_html(output_file, include_plotlyjs=True)
        
        # Add the JavaScript to the HTML file
        with open(output_file, 'r') as f:
            html_content = f.read()
        
        # Insert JavaScript before closing body tag
        html_content = html_content.replace('</body>', js_code + '\n</body>')
        
        with open(output_file, 'w') as f:
            f.write(html_content)
        
        logging.info(f"Saved combined SVR surface plot with interactive parameters to: {output_file}")
        logging.info("Note: The plot now includes all 4 SVR models that can be switched using buttons, sliders, or keyboard shortcuts.")
        
    except Exception as e:
        logging.error(f"Error generating SVR interactive surface plots: {str(e)}")
        import traceback
        logging.error(f"Full error traceback:\n{traceback.format_exc()}")

def plot_correlation_heatmap(df, plots_dir):
    """Generate correlation heatmap for key parameters"""
    try:
        logging.info("\nGenerating correlation heatmap...")
        
        # Select numeric columns for correlation
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numeric_cols].corr()
        
        plt.figure(figsize=(20, 16))
        sns.heatmap(corr_matrix, 
                   cmap='coolwarm',
                   center=0,
                   annot=True,
                   fmt='.2f',
                   square=True)
        plt.title('Correlation Heatmap of Numeric Parameters')
        plt.tight_layout()
        
        output_file = os.path.join(plots_dir, 'correlation_heatmap.png')
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        logging.info(f"Successfully saved correlation heatmap to: {output_file}")
        plt.close()
        
    except Exception as e:
        logging.error(f"Error generating correlation heatmap: {str(e)}")
        plt.close('all')

def plot_material_distributions(df, plots_dir):
    """Generate distribution plots for each material type"""
    try:
        logging.info("\nGenerating material distributions...")
        
        for material in df['Material'].unique():
            material_data = df[df['Material'] == material]
            
            plt.figure(figsize=(10, 6))
            sns.histplot(data=material_data, 
                        x='Spall Strength (GPa)',
                        kde=True)
            plt.title(f'Spall Strength Distribution - {material}')
            plt.xlabel('Spall Strength (GPa)')
            plt.ylabel('Count')
            
            output_file = os.path.join(plots_dir, f'distribution_{material}.png')
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            logging.info(f"Saved distribution plot for {material}")
            plt.close()
            
    except Exception as e:
        logging.error(f"Error generating material distributions: {str(e)}")
        plt.close('all')

def plot_gpr_interactive_surfaces(df, plots_dir):
    """Generate GPR interactive surface plots with epistemic uncertainty for Poly and Nano materials"""
    try:
        logging.info("\nGenerating GPR interactive surface plots with epistemic uncertainty...")
        
        # Define features for GPR modeling - using Strain Rate and Shock Stress
        feature_cols = ['Strain Rate (s^-1)', 'shock stress (GPa)']
        target_col = 'Spall Strength (GPa)'
        
        # Filter data to only include Poly and Nano materials
        materials_to_plot = ['Poly', 'Nano']
        df_filtered = df[df['Material'].isin(materials_to_plot)].copy()
        
        logging.info(f"Filtered data for GPR plots: {len(df_filtered)} rows")
        logging.info(f"Materials included: {df_filtered['Material'].unique()}")
        
        # Handle missing values - more thorough cleaning
        df_clean = df_filtered.dropna(subset=feature_cols + [target_col])
        logging.info(f"After removing missing values: {len(df_clean)} rows")
        
        # Apply 2-sigma data curation
        df_clean = filter_2sigma_data(df_clean, feature_cols, target_col)
        
        # Additional data validation
        invalid_strain_rate = df_clean['Strain Rate (s^-1)'] <= 0
        if invalid_strain_rate.any():
            logging.warning(f"Found {invalid_strain_rate.sum()} samples with invalid strain rate (≤0), removing them")
            df_clean = df_clean[~invalid_strain_rate]
            logging.info(f"After removing invalid strain rates: {len(df_clean)} rows")
        
        invalid_spall = df_clean['Spall Strength (GPa)'] <= 0
        if invalid_spall.any():
            logging.warning(f"Found {invalid_spall.sum()} samples with invalid spall strength (≤0), removing them")
            df_clean = df_clean[~invalid_spall]
            logging.info(f"After removing invalid spall strength: {len(df_clean)} rows")
        
        invalid_shock = df_clean['shock stress (GPa)'] <= 0
        if invalid_shock.any():
            logging.warning(f"Found {invalid_shock.sum()} samples with invalid shock stress (≤0), removing them")
            df_clean = df_clean[~invalid_shock]
            logging.info(f"After removing invalid shock stress: {len(df_clean)} rows")
        
        if len(df_clean) < 10:
            logging.warning("Insufficient data for GPR modeling after cleaning")
            return
        
        # Log data statistics
        logging.info(f"\nData statistics after cleaning:")
        logging.info(f"Strain Rate range: {df_clean['Strain Rate (s^-1)'].min():.2e} to {df_clean['Strain Rate (s^-1)'].max():.2e}")
        logging.info(f"Shock Stress range: {df_clean['shock stress (GPa)'].min():.2f} to {df_clean['shock stress (GPa)'].max():.2f}")
        logging.info(f"Spall Strength range: {df_clean['Spall Strength (GPa)'].min():.2f} to {df_clean['Spall Strength (GPa)'].max():.2f}")
        
        # Apply regression-based outlier removal
        df_clean = remove_outliers_regression_confidence(df_clean, feature_cols, target_col)
        logging.info(f"After regression-based outlier removal: {len(df_clean)} rows")
        
        # Create the interactive plot
        fig = go.Figure()
        
        # Color mapping
        color_map = {
            'Poly': '#00ffff',  # Cyan
            'Nano': '#ff0000'   # Red
        }
        
        # Store models and scalers
        gpr_models = {}
        scaler_dict = {}
        
        for i, material in enumerate(materials_to_plot):
            material_data = df_clean[df_clean['Material'] == material]
            
            if len(material_data) < 5:
                logging.warning(f"Insufficient data for {material} material ({len(material_data)} samples)")
                continue
            
            logging.info(f"\nProcessing {material} material: {len(material_data)} samples")
            
            # Prepare data for GPR
            X_mat = material_data[feature_cols].values.copy()
            y_mat = material_data[target_col].values
            
            # Apply log10 transformation to strain rate
            X_mat[:, 0] = np.log10(X_mat[:, 0])
            
            # Scale features
            scaler = StandardScaler()
            X_mat_scaled = scaler.fit_transform(X_mat)
            X_mat_scaled = pd.DataFrame(X_mat_scaled, columns=feature_cols)
            
            # Store scaler for this material
            scaler_dict[material] = scaler
            
            # Create GPR model with RBF kernel
            from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
            
            # Define kernel with appropriate parameters for each material
            if material == 'Poly':
                kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)
            else:  # Nano
                kernel = ConstantKernel(1.0) * RBF(length_scale=0.8) + WhiteKernel(noise_level=0.08)
            
            gpr_model = GaussianProcessRegressor(
                kernel=kernel,
                alpha=1e-6,
                optimizer='fmin_l_bfgs_b',
                n_restarts_optimizer=3,
                random_state=42
            )
            
            gpr_model.fit(X_mat_scaled, y_mat)
            gpr_models[material] = gpr_model
            
            # Get ranges for the two features
            strain_rate_min_log = 5.9  # Fixed minimum
            strain_rate_max_log = 6.4  # Fixed maximum
            
            shock_stress_min = df_clean['shock stress (GPa)'].min()
            shock_stress_max = df_clean['shock stress (GPa)'].max()
            
            # Create prediction grid
            strain_rate_log_range = np.linspace(strain_rate_min_log, strain_rate_max_log, 50)
            shock_stress_range = np.linspace(shock_stress_min, shock_stress_max, 50)
            X1, X2 = np.meshgrid(strain_rate_log_range, shock_stress_range)
            
            # Prepare grid for prediction
            pred_grid = np.column_stack([X1.flatten(), X2.flatten()])
            pred_grid_scaled = scaler.transform(pred_grid)
            
            # Make predictions with uncertainty
            mean_pred, std_pred = gpr_model.predict(pred_grid_scaled, return_std=True)
            mean_pred = mean_pred.reshape(X1.shape)
            std_pred = std_pred.reshape(X1.shape)
            
            # Create mean surface
            mean_surface = go.Surface(
                x=X1,  # log10(Strain Rate) - x-axis
                y=X2,  # Shock Stress - y-axis
                z=mean_pred,  # Mean Spall Strength - z-axis
                colorscale=[[0, color_map[material]], [1, color_map[material]]],
                name=f'This Work ({material}) GPR Mean',
                showscale=False,
                opacity=0.8,
                hoverinfo='x+y+z+name',
                visible=True
            )
            fig.add_trace(mean_surface)
            
            # Create uncertainty visualization using color mapping based on uncertainty magnitude
            # Use uncertainty as the color dimension to show data density
            uncertainty_colorscale = [
                [0, 'rgba(255,255,255,0.1)'],  # Low uncertainty (high data density) - nearly transparent
                [0.5, 'rgba(255,255,0,0.3)'],  # Medium uncertainty - yellow with some transparency
                [1, 'rgba(255,0,0,0.6)']       # High uncertainty (low data density) - red with more opacity
            ]
            
            # Create upper uncertainty surface with color-coded uncertainty
            upper_surface = go.Surface(
                x=X1,
                y=X2,
                z=mean_pred + 2*std_pred,
                surfacecolor=std_pred,  # Use uncertainty as color dimension
                colorscale=uncertainty_colorscale,
                name=f'This Work ({material}) GPR +2σ',
                showscale=False,
                opacity=0.4,  # Fixed opacity for uncertainty surfaces
                hoverinfo='x+y+z+name',
                visible=True
            )
            fig.add_trace(upper_surface)
            
            # Create lower uncertainty surface with color-coded uncertainty
            lower_surface = go.Surface(
                x=X1,
                y=X2,
                z=mean_pred - 2*std_pred,
                surfacecolor=std_pred,  # Use uncertainty as color dimension
                colorscale=uncertainty_colorscale,
                name=f'This Work ({material}) GPR -2σ',
                showscale=False,
                opacity=0.4,  # Fixed opacity for uncertainty surfaces
                hoverinfo='x+y+z+name',
                visible=True
            )
            fig.add_trace(lower_surface)
            
            # Add scatter points of actual data
            scatter = go.Scatter3d(
                x=np.log10(material_data['Strain Rate (s^-1)']),
                y=material_data['shock stress (GPa)'],
                z=material_data['Spall Strength (GPa)'],
                mode='markers',
                marker=dict(
                    size=6,
                    color=color_map[material],
                    opacity=0.8,
                    line=dict(color='black', width=1.0)
                ),
                name=f'This Work ({material}) Data Points',
                text=[f'{material}<br>log10(Strain Rate): {np.log10(x):.2f}<br>Shock Stress: {y:.1f} GPa<br>Spall Strength: {z:.2f} GPa' 
                      for x, y, z in zip(material_data['Strain Rate (s^-1)'], 
                                       material_data['shock stress (GPa)'], 
                                       material_data['Spall Strength (GPa)'])],
                hoverinfo='text',
                showlegend=False
            )
            fig.add_trace(scatter)
        
        # Update layout with better styling and increased font sizes
        fig.update_layout(
            title=dict(
                text=f'GPR Surface Plots with Epistemic Uncertainty: log₁₀(Strain Rate) vs Shock Stress',
                x=0.5,
                font=dict(size=35, color='black')  # Increased by 50% from 23
            ),
            scene=dict(
                xaxis_title='log₁₀(Strain Rate (s⁻¹))',
                yaxis_title='Shock Stress (GPa)',
                zaxis_title='Spall Strength (GPa)',
                xaxis=dict(
                    showgrid=True, 
                    gridcolor='lightgray', 
                    gridwidth=1,
                    titlefont=dict(size=18),  # Increased by 50% from 12
                    tickfont=dict(size=15)     # Increased by 50% from 10
                ),
                yaxis=dict(
                    showgrid=True, 
                    gridcolor='lightgray', 
                    gridwidth=1,
                    titlefont=dict(size=18),  # Increased by 50% from 12
                    tickfont=dict(size=15)     # Increased by 50% from 10
                ),
                zaxis=dict(
                    showgrid=True, 
                    gridcolor='lightgray', 
                    gridwidth=1,
                    titlefont=dict(size=18),  # Increased by 50% from 12
                    tickfont=dict(size=15)     # Increased by 50% from 10
                ),
                bgcolor='white',
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                )
            ),
            width=1200,
            height=800,
            font=dict(size=18),  # Increased by 50% from 12
            showlegend=True,
            legend=dict(
                x=0.02,
                y=0.98,
                bgcolor='rgba(255,255,255,0.8)',
                bordercolor='black',
                borderwidth=1,
                font=dict(size=15)  # Increased by 50% from 10
            )
        )
        
        # Save the plot
        output_file = os.path.join(plots_dir, 'combined_surface_plot_poly_nano_gpr_interactive.html')
        fig.write_html(output_file)
        logging.info(f"Saved combined GPR surface plot with epistemic uncertainty to: {output_file}")
        
    except Exception as e:
        logging.error(f"Error generating GPR interactive surface plots: {str(e)}")
        logging.error(f"Full error traceback:\n{traceback.format_exc()}")

def plot_separate_gpr_surfaces(df, plots_dir):
    """Generate separate GPR surface plots for each material with data points, zero mean, and uncertainty bounds"""
    try:
        logging.info("\nGenerating separate GPR surface plots for each material...")
        
        # Define features for GPR modeling
        feature_cols = ['Strain Rate (s^-1)', 'shock stress (GPa)']
        target_col = 'Spall Strength (GPa)'
        
        # Filter data to only include Poly and Nano materials
        materials_to_plot = ['Poly', 'Nano']
        df_filtered = df[df['Material'].isin(materials_to_plot)].copy()
        
        logging.info(f"Filtered data for separate GPR plots: {len(df_filtered)} rows")
        logging.info(f"Materials included: {df_filtered['Material'].unique()}")
        
        # Handle missing values
        df_clean = df_filtered.dropna(subset=feature_cols + [target_col])
        logging.info(f"After removing missing values: {len(df_clean)} rows")
        
        # Apply 2-sigma data curation
        df_clean = filter_2sigma_data(df_clean, feature_cols, target_col)
        
        # Additional data validation
        invalid_strain_rate = df_clean['Strain Rate (s^-1)'] <= 0
        if invalid_strain_rate.any():
            logging.warning(f"Found {invalid_strain_rate.sum()} samples with invalid strain rate (≤0), removing them")
            df_clean = df_clean[~invalid_strain_rate]
            logging.info(f"After removing invalid strain rates: {len(df_clean)} rows")
        
        invalid_spall = df_clean['Spall Strength (GPa)'] <= 0
        if invalid_spall.any():
            logging.warning(f"Found {invalid_spall.sum()} samples with invalid spall strength (≤0), removing them")
            df_clean = df_clean[~invalid_spall]
            logging.info(f"After removing invalid spall strength: {len(df_clean)} rows")
        
        invalid_shock = df_clean['shock stress (GPa)'] <= 0
        if invalid_shock.any():
            logging.warning(f"Found {invalid_shock.sum()} samples with invalid shock stress (≤0), removing them")
            df_clean = df_clean[~invalid_shock]
            logging.info(f"After removing invalid shock stress: {len(df_clean)} rows")
        
        if len(df_clean) < 10:
            logging.warning("Insufficient data for GPR modeling after cleaning")
            return
        
        # Apply regression-based outlier removal
        df_clean = remove_outliers_regression_confidence(df_clean, feature_cols, target_col)
        logging.info(f"After regression-based outlier removal: {len(df_clean)} rows")
        
        # Color mapping
        color_map = {
            'Poly': '#00ffff',  # Cyan
            'Nano': '#ff0000'   # Red
        }
        
        # Create separate plots for each material
        for material in materials_to_plot:
            material_data = df_clean[df_clean['Material'] == material]
            
            if len(material_data) < 5:
                logging.warning(f"Insufficient data for {material} material ({len(material_data)} samples)")
                continue
            
            logging.info(f"\nProcessing {material} material: {len(material_data)} samples")
            
            # Create separate figure for this material
            fig = go.Figure()
            
            # Prepare data for GPR
            X_mat = material_data[feature_cols].values.copy()
            y_mat = material_data[target_col].values
            
            # Apply log10 transformation to strain rate
            X_mat[:, 0] = np.log10(X_mat[:, 0])
            
            # Scale features
            scaler = StandardScaler()
            X_mat_scaled = scaler.fit_transform(X_mat)
            X_mat_scaled = pd.DataFrame(X_mat_scaled, columns=feature_cols)
            
            # Create GPR model with hybrid kernel for both local and global sensitivity
            from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
            
            # Material-specific 25% more responsive dual RBF kernel for local trends
            if material == 'Poly':
                # Poly material: 25% more responsive dual RBF kernel for local trends
                kernel = C(1.0, (1e-3, 1e3)) * (RBF(length_scale=0.075, length_scale_bounds=(1e-3, 1e1)) + RBF(length_scale=0.8, length_scale_bounds=(1e-3, 1e1))) + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-6, 1e-2))
            else:  # Nano material
                # Nano material: 25% more responsive dual RBF kernel for local trends
                kernel = C(1.0, (1e-3, 1e3)) * (RBF(length_scale=0.1125, length_scale_bounds=(1e-3, 1e1)) + RBF(length_scale=1.0, length_scale_bounds=(1e-3, 1e1))) + WhiteKernel(noise_level=2e-5, noise_level_bounds=(1e-6, 1e-2))
            
            # Material-specific alpha for 25% more responsive local trends
            if material == 'Poly':
                alpha_value = 7.5e-9  # 25% lower alpha for 25% more local responsiveness
            else:
                alpha_value = 7.5e-8  # 25% lower alpha for Nano material for 25% more local responsiveness
            
            gpr_model = GaussianProcessRegressor(
                kernel=kernel,
                alpha=alpha_value,  # Material-specific alpha
                optimizer='fmin_l_bfgs_b',  # L-BFGS-B for bounded optimization
                n_restarts_optimizer=12,  # More restarts for Poly sensitivity
                normalize_y=True,  # Normalize y for better optimization
                random_state=42
            )
            
            gpr_model.fit(X_mat_scaled, y_mat)
            
            # Get ranges for the two features
            if material == 'Poly':
                # Poly material: specific strain rate range from 6.2 to 6.4
                strain_rate_min_log = 6.2
                strain_rate_max_log = 6.4
            else:  # Nano material
                # Nano material: broader range
                strain_rate_min_log = 5.9
                strain_rate_max_log = 6.4
            
            shock_stress_min = df_clean['shock stress (GPa)'].min()
            shock_stress_max = df_clean['shock stress (GPa)'].max()
            
            # Create prediction grid
            strain_rate_log_range = np.linspace(strain_rate_min_log, strain_rate_max_log, 50)
            shock_stress_range = np.linspace(shock_stress_min, shock_stress_max, 50)
            X1, X2 = np.meshgrid(strain_rate_log_range, shock_stress_range)
            
            # Prepare grid for prediction
            pred_grid = np.column_stack([X1.flatten(), X2.flatten()])
            pred_grid_scaled = scaler.transform(pred_grid)
            
            # Make predictions with uncertainty
            mean_pred, std_pred = gpr_model.predict(pred_grid_scaled, return_std=True)
            mean_pred = mean_pred.reshape(X1.shape)
            std_pred = std_pred.reshape(X1.shape)
            
            # 1. Add data points first (so they appear on top)
            scatter = go.Scatter3d(
                x=np.log10(material_data['Strain Rate (s^-1)']),
                y=material_data['shock stress (GPa)'],
                z=material_data['Spall Strength (GPa)'],
                mode='markers',
                marker=dict(
                    size=8,
                    color=color_map[material],
                    opacity=0.9,
                    line=dict(color='black', width=2.0)
                ),
                name=f'This Work ({material}) Data Points',
                text=[f'{material}<br>log10(Strain Rate): {np.log10(x):.2f}<br>Shock Stress: {y:.1f} GPa<br>Spall Strength: {z:.2f} GPa' 
                      for x, y, z in zip(material_data['Strain Rate (s^-1)'], 
                                       material_data['shock stress (GPa)'], 
                                       material_data['Spall Strength (GPa)'])],
                hoverinfo='text',
                showlegend=True
            )
            fig.add_trace(scatter)
            
            # 2. Add zero mean surface (baseline)
            zero_surface = go.Surface(
                x=X1,
                y=X2,
                z=np.zeros_like(X1),  # Zero mean surface
                colorscale=[[0, 'rgba(128,128,128,0.3)'], [1, 'rgba(128,128,128,0.3)']],  # Gray, semi-transparent
                name=f'Zero Mean Baseline',
                showscale=False,
                opacity=0.3,
                hoverinfo='x+y+z+name',
                visible=True
            )
            fig.add_trace(zero_surface)
            
            # 3. Add mean prediction surface colored by uncertainty
            # Create an uncertainty colorscale that clearly shows data-density behavior
            # Very tight bounds near data (green/transparent) → wide bounds in sparse regions (red/opaque)
            uncertainty_colorscale = [
                [0, 'rgba(0,255,0,0.8)'],     # Very low uncertainty (near data) - green, visible
                [0.1, 'rgba(0,255,0,0.9)'],   # Low uncertainty - green, more visible
                [0.2, 'rgba(100,255,100,0.9)'], # Low-medium uncertainty - light green
                [0.3, 'rgba(255,255,0,0.9)'],  # Medium uncertainty - yellow
                [0.4, 'rgba(255,200,0,0.9)'],  # Medium-high uncertainty - orange-yellow
                [0.5, 'rgba(255,150,0,0.9)'],  # High uncertainty - orange
                [0.6, 'rgba(255,100,0,0.9)'],  # High uncertainty - red-orange
                [0.7, 'rgba(255,50,0,0.9)'],   # Very high uncertainty - red-orange
                [0.8, 'rgba(255,0,0,0.9)'],   # Very high uncertainty - red
                [0.9, 'rgba(200,0,0,0.9)'],   # Maximum uncertainty - dark red
                [1, 'rgba(150,0,0,0.9)']      # Maximum uncertainty (far from data) - dark red, most visible
            ]
            
            # Mean surface colored by uncertainty with colorbar
            mean_surface = go.Surface(
                x=X1,
                y=X2,
                z=mean_pred,
                surfacecolor=std_pred,
                colorscale=uncertainty_colorscale,
                name=f'This Work ({material}) GPR Mean (Uncertainty Colored)',
                showscale=True,
                colorbar=dict(
                    title=dict(text="Uncertainty (σ)", side="right", font=dict(size=16)),
                    tickmode="auto",
                    nticks=6,
                    thickness=20,
                    len=0.6,
                    x=1.02,
                    y=0.5,
                    tickfont=dict(size=14),
                    showticklabels=True,
                    tickformat=".3f"
                ),
                opacity=0.8,
                hoverinfo='x+y+z+name',
                visible=True
            )
            fig.add_trace(mean_surface)
            
            # Update layout for this material with increased font sizes
            fig.update_layout(
                title=dict(
                    text=f'GPR Surface Plot with Uncertainty-Colored Mean: {material} Material<br>Data Points, Zero Mean, and Uncertainty-Colored Surface',
                    x=0.5,
                    font=dict(size=30, color='black')  # Increased by 50% from 20
                ),
                scene=dict(
                    xaxis_title='log₁₀(Strain Rate (s⁻¹))',
                    yaxis_title='Shock Stress (GPa)',
                    zaxis_title='Spall Strength (GPa)',
                    xaxis=dict(
                        showgrid=True, 
                        gridcolor='lightgray', 
                        gridwidth=1,
                        title=dict(font=dict(size=18)),  # Increased by 50% from 12
                        tickfont=dict(size=15),    # Increased by 50% from 10
                        range=[strain_rate_min_log, strain_rate_max_log]  # Match plot box to strain rate range
                    ),
                    yaxis=dict(
                        showgrid=True, 
                        gridcolor='lightgray', 
                        gridwidth=1,
                        title=dict(font=dict(size=18)),  # Increased by 50% from 12
                        tickfont=dict(size=15)    # Increased by 50% from 10
                    ),
                    zaxis=dict(
                        showgrid=True, 
                        gridcolor='lightgray', 
                        gridwidth=1,
                        title=dict(font=dict(size=18)),  # Increased by 50% from 12
                        tickfont=dict(size=15)     # Increased by 50% from 10
                    ),
                    bgcolor='white',
                    camera=dict(
                        eye=dict(x=1.5, y=1.5, z=1.5)
                    )
                ),
                width=1000,
                height=800,
                font=dict(size=18),  # Increased by 50% from 12
                showlegend=True,
                legend=dict(
                    x=0.02,
                    y=0.98,
                    bgcolor='rgba(255,255,255,0.8)',
                    bordercolor='black',
                    borderwidth=1,
                    font=dict(size=15)  # Increased by 50% from 10
                )
            )
            
            # Save the plot for this material
            output_file = os.path.join(plots_dir, f'gpr_surface_plot_{material.lower()}_separate.html')
            fig.write_html(output_file)
            logging.info(f"Saved separate GPR surface plot for {material} to: {output_file}")
        
    except Exception as e:
        logging.error(f"Error generating separate GPR surface plots: {str(e)}")
        logging.error(f"Full error traceback:\n{traceback.format_exc()}")

def plot_multiple_ml_models(df, plots_dir):
    """Generate multiple ML model surface plots with train/validation/test evaluation"""
    try:
        logging.info("\nGenerating multiple ML model surface plots with comprehensive evaluation...")
        
        # Define features for modeling
        feature_cols = ['Strain Rate (s^-1)', 'shock stress (GPa)']
        target_col = 'Spall Strength (GPa)'
        
        # Filter data to only include Poly and Nano materials
        materials_to_plot = ['Poly', 'Nano']
        df_filtered = df[df['Material'].isin(materials_to_plot)].copy()
        
        logging.info(f"Filtered data for ML plots: {len(df_filtered)} rows")
        logging.info(f"Materials included: {df_filtered['Material'].unique()}")
        
        # Handle missing values and data cleaning
        df_clean = df_filtered.dropna(subset=feature_cols + [target_col])
        logging.info(f"After removing missing values: {len(df_clean)} rows")
        
        # Remove data points beyond 95% confidence margin of regression trend
        logging.info("\nRemoving data points beyond 95% confidence margin of regression trend...")
        
        # Remove outliers beyond 95% confidence margin of regression trend
        df_clean = remove_outliers_regression_confidence(df_clean, feature_cols, target_col)
        logging.info(f"After regression-based outlier removal: {len(df_clean)} rows")

        # Drop any rows with NaN or infinite values in features or target
        before_drop = len(df_clean)
        df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
        df_clean = df_clean.dropna(subset=feature_cols + [target_col])
        after_drop = len(df_clean)
        if after_drop < before_drop:
            logging.info(f"Dropped {before_drop - after_drop} rows with NaN or infinite values after outlier removal. Remaining: {after_drop}")
        if len(df_clean) < 10:
            logging.warning("Insufficient data for ML modeling after cleaning")
            return
        
        # Prepare data
        X = df_clean[feature_cols].copy()
        y = df_clean[target_col].copy()
        
        # Apply log10 transformation to strain rate for modeling
        X['Strain Rate (s^-1)'] = np.log10(X['Strain Rate (s^-1)'])
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)
        
        # Split data into train/validation/test sets (80/10/10)
        logging.info("\nSplitting data into train/validation/test sets (80/10/10)...")
        
        # First split: 80% train, 20% temp (validation + test)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=None
        )
        
        # Second split: 10% validation, 10% test from the 20% temp
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=None
        )
        
        logging.info(f"Training set: {len(X_train)} samples")
        logging.info(f"Validation set: {len(X_val)} samples") 
        logging.info(f"Test set: {len(X_test)} samples")
        
        # Store original full dataset for surface plotting
        X_scaled_full = X_scaled.copy()
        y_full = y.copy()
        
        # Define ML models
        models = {
            'Random Forest': RandomForestRegressor(
                n_estimators=20,  # Reduced from 30
                max_depth=2,      # Reduced from 3
                min_samples_split=15,  # Increased from 10
                min_samples_leaf=8,    # Increased from 5
                max_features='sqrt',
                random_state=42,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=20,  # Reduced from 30
                max_depth=2,      # Reduced from 3
                learning_rate=0.02,  # Reduced from 0.03
                subsample=0.6,    # Reduced from 0.7
                random_state=42
            ),
            'SVR': SVR(
                kernel='rbf',
                C=1.3,           # Moderate C for balance between flexibility and regularization
                epsilon=0.13,    # Moderate epsilon for reasonable tolerance
                gamma=0.28,      # Reduced gamma to avoid overfitting to local features
                max_iter=3000
            ),
            'LASSO': LassoCV(
                cv=5,
                random_state=42,
                max_iter=10000,
                alphas=np.logspace(-4, 1, 50)
            ),
            'Bayesian GPR': GaussianProcessRegressor(
                kernel=C(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=2.5) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e-1)),
                alpha=1e-6,      # Additional noise parameter
                optimizer='fmin_l_bfgs_b',  # Bayesian optimization
                n_restarts_optimizer=5,     # Multiple random starts for optimization
                normalize_y=True,           # Normalize target values
                copy_X_train=True,
                random_state=42
            )
        }
        
        # Color mapping
        color_map = {
            'Poly': '#00ffff',  # Cyan
            'Nano': '#ff0000'   # Red
        }
        
        # Create subplots - 2x3 layout for 3D surface plots
        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=['Random Forest Surface', 
                          'Gradient Boosting Surface',
                          'SVR Surface',
                          'LASSO Surface',
                          'Bayesian GPR Surface',
                          ''],  # Empty subplot for 6th position
            specs=[[{'type': 'surface'}, {'type': 'surface'}, {'type': 'surface'}],
                   [{'type': 'surface'}, {'type': 'surface'}, None]],  # None for empty subplot
            vertical_spacing=0.1,
            horizontal_spacing=0.08
        )
        
        # Get ranges for plotting - use full data range for both materials
        # Clamp minimum strain rate to a safe positive value
        strain_rate_min = df_clean['Strain Rate (s^-1)'][df_clean['Strain Rate (s^-1)'] > 0].min()
        strain_rate_min = max(strain_rate_min, 1e5)  # Clamp to safe positive value
        strain_rate_max = df_clean['Strain Rate (s^-1)'].max()
        strain_rate_min_log = np.log10(strain_rate_min)
        strain_rate_max_log = np.log10(strain_rate_max)
        
        # Use fixed range for log10 strain rate as requested
        strain_rate_min_log = 5.9  # Fixed minimum as requested
        strain_rate_max_log = 6.4  # Fixed maximum as requested
        
        shock_stress_min = df_clean['shock stress (GPa)'].min()
        shock_stress_max = df_clean['shock stress (GPa)'].max()
        
        logging.info(f"Grid ranges:")
        logging.info(f"  Strain Rate: {strain_rate_min:.2e} to {strain_rate_max:.2e} s⁻¹ (log10: {strain_rate_min_log:.2f} to {strain_rate_max_log:.2f})")
        logging.info(f"  Shock Stress: {shock_stress_min:.2f} to {shock_stress_max:.2f} GPa")
        
        # Initialize performance tracking
        model_performance = {}
        trained_models = {}
        
        # Train models on training data and evaluate performance
        logging.info("\nTraining and evaluating models...")
        
        for model_name, model in models.items():
            logging.info(f"\nTraining {model_name}...")
            
            # Train model on training data
            model.fit(X_train, y_train)
            trained_models[model_name] = model
            
            # Make predictions on all sets
            y_train_pred = model.predict(X_train)
            y_val_pred = model.predict(X_val)
            y_test_pred = model.predict(X_test)
            
            # Calculate metrics for each set
            train_r2 = r2_score(y_train, y_train_pred)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            train_mae = mean_absolute_error(y_train, y_train_pred)
            
            val_r2 = r2_score(y_val, y_val_pred)
            val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
            val_mae = mean_absolute_error(y_val, y_val_pred)
            
            test_r2 = r2_score(y_test, y_test_pred)
            test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            test_mae = mean_absolute_error(y_test, y_test_pred)
            
            # Store performance metrics
            model_performance[model_name] = {
                'train': {'r2': train_r2, 'rmse': train_rmse, 'mae': train_mae},
                'val': {'r2': val_r2, 'rmse': val_rmse, 'mae': val_mae},
                'test': {'r2': test_r2, 'rmse': test_rmse, 'mae': test_mae}
            }
            
            # Log performance
            logging.info(f"  {model_name} Performance:")
            logging.info(f"    Train: R²={train_r2:.3f}, RMSE={train_rmse:.3f}, MAE={train_mae:.3f}")
            logging.info(f"    Val:   R²={val_r2:.3f}, RMSE={val_rmse:.3f}, MAE={val_mae:.3f}")
            logging.info(f"    Test:  R²={test_r2:.3f}, RMSE={test_rmse:.3f}, MAE={test_mae:.3f}")
            
            # Check for overfitting
            if train_r2 - test_r2 > 0.2:
                logging.warning(f"    {model_name} may be overfitting (Train R² - Test R² = {train_r2 - test_r2:.3f})")
        
        # Create and save model comparison table
        logging.info("\nCreating model performance comparison...")
        
        # Convert performance dict to DataFrame
        performance_data = []
        for model_name, metrics in model_performance.items():
            for split, values in metrics.items():
                performance_data.append({
                    'Model': model_name,
                    'Split': split.capitalize(),
                    'R²': values['r2'],
                    'RMSE': values['rmse'],
                    'MAE': values['mae']
                })
        
        performance_df = pd.DataFrame(performance_data)
        
        # Save performance metrics to CSV
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        performance_csv_file = os.path.join(plots_dir, f'model_performance_comparison_{timestamp}.csv')
        performance_df.to_csv(performance_csv_file, index=False)
        logging.info(f"Saved model performance comparison to: {performance_csv_file}")
        
        # Generate learning curves for overfitting detection
        logging.info("\nGenerating learning curves for overfitting detection...")
        
        try:
            fig_learning, axes = plt.subplots(2, 3, figsize=(18, 12))
            axes = axes.flatten()
            
            for i, (model_name, model) in enumerate(models.items()):
                if i >= 5:  # Only plot first 5 models
                    break
                    
                ax = axes[i]
                
                # Generate learning curve
                train_sizes, train_scores, val_scores = learning_curve(
                    model, X_scaled_full, y_full, 
                    cv=5, 
                    train_sizes=np.linspace(0.1, 1.0, 10),
                    scoring='r2',
                    n_jobs=-1,
                    random_state=42
                )
                
                # Calculate means and standard deviations
                train_mean = np.mean(train_scores, axis=1)
                train_std = np.std(train_scores, axis=1)
                val_mean = np.mean(val_scores, axis=1)
                val_std = np.std(val_scores, axis=1)
                
                # Plot learning curves
                ax.plot(train_sizes, train_mean, 'o-', color='blue', label='Training R²')
                ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
                
                ax.plot(train_sizes, val_mean, 'o-', color='red', label='Validation R²')
                ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
                
                ax.set_title(f'{model_name} Learning Curve')
                ax.set_xlabel('Training Set Size')
                ax.set_ylabel('R² Score')
                ax.legend()
                ax.grid(True, alpha=0.3)
                
                # Check for overfitting in learning curve
                final_gap = train_mean[-1] - val_mean[-1]
                if final_gap > 0.15:
                    ax.text(0.05, 0.95, 'Potential Overfitting', 
                           transform=ax.transAxes, 
                           bbox=dict(boxstyle='round', facecolor='orange', alpha=0.7),
                           fontsize=9, verticalalignment='top')
            
            # Remove empty subplot
            if len(models) < 6:
                fig_learning.delaxes(axes[5])
            
            plt.tight_layout()
            learning_curves_file = os.path.join(plots_dir, f'learning_curves_{timestamp}.png')
            plt.savefig(learning_curves_file, dpi=300, bbox_inches='tight')
            plt.close(fig_learning)
            logging.info(f"Saved learning curves to: {learning_curves_file}")
            
        except Exception as e:
            logging.warning(f"Could not generate learning curves: {str(e)}")
        
        # Log best performing models
        test_performance = performance_df[performance_df['Split'] == 'Test']
        best_r2_model = test_performance.loc[test_performance['R²'].idxmax(), 'Model']
        best_rmse_model = test_performance.loc[test_performance['RMSE'].idxmin(), 'Model']
        best_mae_model = test_performance.loc[test_performance['MAE'].idxmin(), 'Model']
        
        logging.info(f"\nBest performing models on test set:")
        logging.info(f"  Highest R²: {best_r2_model} (R² = {test_performance['R²'].max():.3f})")
        logging.info(f"  Lowest RMSE: {best_rmse_model} (RMSE = {test_performance['RMSE'].min():.3f})")
        logging.info(f"  Lowest MAE: {best_mae_model} (MAE = {test_performance['MAE'].min():.3f})")
        
        # Process each material for visualization
        for material in materials_to_plot:
            material_data = df_clean[df_clean['Material'] == material]
            
            if len(material_data) < 5:
                logging.warning(f"Insufficient data for {material}: {len(material_data)} samples")
                continue
            
            logging.info(f"Creating visualizations for {material} material: {len(material_data)} samples")
            
            # Create prediction grid using full data range
            feat1_range = np.linspace(strain_rate_min_log, strain_rate_max_log, 40)  # Increased resolution
            feat2_range = np.linspace(shock_stress_min, shock_stress_max, 40)  # Increased resolution
            
            X1, X2 = np.meshgrid(feat1_range, feat2_range)
            pred_grid = np.zeros((1600, len(feature_cols)))  # 40x40 = 1600 points
            pred_grid[:, feature_cols.index('Strain Rate (s^-1)')] = X1.flatten()
            pred_grid[:, feature_cols.index('shock stress (GPa)')] = X2.flatten()
            pred_grid_scaled = scaler.transform(pred_grid)
            
            # Create surface plots using trained models
            for i, (model_name, model) in enumerate(trained_models.items()):
                row = (i // 3) + 1
                col = (i % 3) + 1
                
                logging.info(f"Creating surface plot for {material} {model_name}...")
                
                # Use trained model (no retraining needed)
                
                # Calculate 90% confidence intervals
                logging.info(f"Calculating 90% confidence intervals for {material} {model_name}...")
                
                if model_name == 'Bayesian GPR':
                    # Use GPR's native uncertainty quantification
                    mean_predictions, std_predictions = model.predict(pred_grid_scaled, return_std=True)
                    
                    # Convert standard deviation to 90% confidence intervals
                    # For 90% CI, use 1.645 * std (z-score for 90% confidence)
                    confidence_multiplier = 1.645
                    lower_ci = mean_predictions - confidence_multiplier * std_predictions
                    upper_ci = mean_predictions + confidence_multiplier * std_predictions
                    
                    logging.info(f"  GPR native uncertainty - Mean std: {np.mean(std_predictions):.3f} GPa")
                    logging.info(f"  GPR prediction range: {mean_predictions.min():.2f} to {mean_predictions.max():.2f} GPa")
                    logging.info(f"  GPR uncertainty range: {std_predictions.min():.3f} to {std_predictions.max():.3f} GPa")
                    
                else:
                    # Use simplified uncertainty for other models
                    mean_predictions = model.predict(pred_grid_scaled)
                    
                    # Simple uncertainty estimate (10% of prediction value)
                    uncertainty = 0.1 * np.abs(mean_predictions)
                    lower_ci = mean_predictions - 1.96 * uncertainty
                    upper_ci = mean_predictions + 1.96 * uncertainty
                
                # Reshape for plotting
                mean_predictions = mean_predictions.reshape(X1.shape)
                lower_ci = lower_ci.reshape(X1.shape)
                upper_ci = upper_ci.reshape(X1.shape)
                
                # Ensure confidence intervals don't go below reasonable spall strength values
                min_spall = 1.0  # Minimum reasonable spall strength in GPa
                lower_ci = np.maximum(lower_ci, min_spall)
                
                logging.info(f"  {material} {model_name} confidence intervals calculated")
                logging.info(f"  Mean prediction range: {mean_predictions.min():.2f} to {mean_predictions.max():.2f} GPa")
                logging.info(f"  90% CI range: {lower_ci.min():.2f} to {upper_ci.max():.2f} GPa")
                
                # Create 3D surface plot for mean predictions
                surface = go.Surface(
                    x=X1,  # log10(Strain Rate) - x-axis
                    y=X2,  # Shock Stress - y-axis
                    z=mean_predictions,  # Mean Spall Strength - z-axis
                    colorscale=[[0, color_map[material]], [1, color_map[material]]],
                    name=f'{material} {model_name} (Mean)',
                    showscale=False,
                    opacity=0.7,
                    hoverinfo='x+y+z+name'
                )
                
                fig.add_trace(surface, row=row, col=col)
                
                # Add upper confidence interval surface (translucent)
                upper_surface = go.Surface(
                    x=X1,  # log10(Strain Rate) - x-axis
                    y=X2,  # Shock Stress - y-axis
                    z=upper_ci,  # Upper CI Spall Strength - z-axis
                    colorscale=[[0, color_map[material]], [1, color_map[material]]],
                    name=f'{material} {model_name} (Upper 90% CI)',
                    showscale=False,
                    opacity=0.2,  # Very transparent
                    hoverinfo='x+y+z+name',
                    visible=True
                )
                
                fig.add_trace(upper_surface, row=row, col=col)
                
                # Add lower confidence interval surface (translucent)
                lower_surface = go.Surface(
                    x=X1,  # log10(Strain Rate) - x-axis
                    y=X2,  # Shock Stress - y-axis
                    z=lower_ci,  # Lower CI Spall Strength - z-axis
                    colorscale=[[0, color_map[material]], [1, color_map[material]]],
                    name=f'{material} {model_name} (Lower 90% CI)',
                    showscale=False,
                    opacity=0.2,  # Very transparent
                    hoverinfo='x+y+z+name',
                    visible=True
                )
                
                fig.add_trace(lower_surface, row=row, col=col)
                
                # Add scatter points of actual data
                scatter = go.Scatter3d(
                    x=np.log10(material_data['Strain Rate (s^-1)']),  # log10(Strain Rate) - x-axis
                    y=material_data['shock stress (GPa)'],  # Shock Stress - y-axis
                    z=material_data['Spall Strength (GPa)'],  # Spall Strength - z-axis
                    mode='markers',
                    marker=dict(
                        size=3,
                        color=color_map[material],
                        opacity=0.8,
                        line=dict(color='black', width=0.5)
                    ),
                    name=f'{material} Data Points',
                    text=[f'{material}<br>log10(Strain Rate): {np.log10(x):.2f}<br>Shock Stress: {y:.1f} GPa<br>Spall Strength: {z:.2f} GPa' 
                          for x, y, z in zip(material_data['Strain Rate (s^-1)'], 
                                           material_data['shock stress (GPa)'], 
                                           material_data['Spall Strength (GPa)'])],
                    hoverinfo='text',
                    showlegend=False
                )
                
                fig.add_trace(scatter, row=row, col=col)
        
        # Update layout for 3D surface plots
        fig.update_layout(
            title=dict(
                text='Multiple ML Model Surface Plots: log₁₀(Strain Rate) vs Shock Stress',
                x=0.5,
                font=dict(size=16, color='black')
            ),
            width=1600,  # Increased from 1200
            height=1200,  # Increased from 800
            showlegend=True,
            legend=dict(
                x=0.02,
                y=0.98,
                bgcolor='rgba(255,255,255,0.8)',
                bordercolor='black',
                borderwidth=1
            ),
            margin=dict(l=50, r=50, t=80, b=50),
            template='plotly_white'
        )
        
        # Update scene configuration for all subplots to set correct axis ranges
        for row in [1, 2]:
            for col in [1, 2, 3]:
                # Skip the empty subplot (row=2, col=3)
                if row == 2 and col == 3:
                    continue
                fig.update_scenes(
                    xaxis_title='log₁₀(Strain Rate (s⁻¹))',  # x-axis: log10 strain rate
                    yaxis_title='Shock Stress (GPa)',  # y-axis: shock stress
                    zaxis_title='Spall Strength (GPa)',  # z-axis: spall strength
                    xaxis=dict(range=[5.9, 6.4]),  # Fixed range as requested
                    yaxis=dict(range=[shock_stress_min, shock_stress_max]),
                    zaxis=dict(range=[df_clean['Spall Strength (GPa)'].min(), 
                                     df_clean['Spall Strength (GPa)'].max()]),
                    aspectmode='cube',
                    aspectratio=dict(x=1, y=1, z=1),
                    row=row, col=col
        )
        
        # Update axes for all subplots
        # Top row - All Data plots
        fig.update_xaxes(title_text='log₁₀(Strain Rate (s⁻¹))', type='log', row=1, col=1)
        fig.update_yaxes(title_text='Spall Strength (GPa)', row=1, col=1)
        
        fig.update_xaxes(title_text='Shock Stress (GPa)', type='linear', row=1, col=2)
        fig.update_yaxes(title_text='Spall Strength (GPa)', row=1, col=2)
        
        # Bottom row - 95% CI plots
        fig.update_xaxes(title_text='Strain Rate (s⁻¹)', type='log', row=2, col=1)
        fig.update_yaxes(title_text='Spall Strength (GPa)', row=2, col=1)
        
        fig.update_xaxes(title_text='Shock Stress (GPa)', type='linear', row=2, col=2)
        fig.update_yaxes(title_text='Spall Strength (GPa)', row=2, col=2)
        
        # Add statistical information
        stats_text = []
        for material in materials_to_plot:
            material_data = df_clean[df_clean['Material'] == material]
            if len(material_data) > 0:
                # Strain rate statistics
                strain_rate_mean = material_data['Strain Rate (s^-1)'].mean()
                strain_rate_std = material_data['Strain Rate (s^-1)'].std()
                
                # Shock stress statistics
                shock_stress_mean = material_data['shock stress (GPa)'].mean()
                shock_stress_std = material_data['shock stress (GPa)'].std()
                
                # Spall strength statistics
                spall_strength_mean = material_data['Spall Strength (GPa)'].mean()
                spall_strength_std = material_data['Spall Strength (GPa)'].std()
                
                stats_text.append(f"{material}: n={len(material_data)}")
                stats_text.append(f"  Strain Rate: {strain_rate_mean:.2e} ± {strain_rate_std:.2e} s⁻¹")
                stats_text.append(f"  Shock Stress: {shock_stress_mean:.1f} ± {shock_stress_std:.1f} GPa")
                stats_text.append(f"  Spall Strength: {spall_strength_mean:.2f} ± {spall_strength_std:.2f} GPa")
        
        # Add statistics as annotation
        fig.add_annotation(
            text='<br>'.join(stats_text),
            xref='paper', yref='paper',
            x=0.02, y=0.02,
            showarrow=False,
            bgcolor='rgba(255,255,255,0.9)',
            bordercolor='black',
            borderwidth=1,
            font=dict(size=10)
        )
        
        # Save plot
        output_file = os.path.join(plots_dir, 'multiple_ml_models_surface_plots.html')
        fig.write_html(output_file, include_plotlyjs=True)
        
        logging.info(f"Saved multiple ML models surface plots to: {output_file}")
        
    except Exception as e:
        logging.error(f"Error generating multiple ML models surface plots: {str(e)}")
        import traceback
        logging.error(f"Full error traceback:\n{traceback.format_exc()}")

def create_surface_views_gif(df, plots_dir):
    """Create a GIF cycling through different views of the surface plots"""
    try:
        logging.info("\nCreating GIF with different surface plot views...")
        
        # Define features for modeling
        feature_cols = ['Strain Rate (s^-1)', 'shock stress (GPa)']
        target_col = 'Spall Strength (GPa)'
        
        # Filter data to only include Poly and Nano materials
        materials_to_plot = ['Poly', 'Nano']
        df_filtered = df[df['Material'].isin(materials_to_plot)].copy()
        
        logging.info(f"Filtered data for GIF: {len(df_filtered)} rows")
        
        # Handle missing values and data cleaning
        df_clean = df_filtered.dropna(subset=feature_cols + [target_col])
        logging.info(f"After removing missing values: {len(df_clean)} rows")
        
        # Remove outliers beyond 95% confidence margin of regression trend
        df_clean = remove_outliers_regression_confidence(df_clean, feature_cols, target_col)
        logging.info(f"After regression-based outlier removal: {len(df_clean)} rows")

        # Drop any rows with NaN or infinite values
        df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
        df_clean = df_clean.dropna(subset=feature_cols + [target_col])
        
        if len(df_clean) < 10:
            logging.warning("Insufficient data for GIF generation after cleaning")
            return
        
        # Prepare data
        X = df_clean[feature_cols].copy()
        y = df_clean[target_col].copy()
        
        # Apply log10 transformation to strain rate for modeling
        X['Strain Rate (s^-1)'] = np.log10(X['Strain Rate (s^-1)'])
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)
        
        # Define ML models
        models = {
            'Random Forest': RandomForestRegressor(n_estimators=20, max_depth=2, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=20, max_depth=2, random_state=42),
            'SVR': SVR(kernel='rbf', C=1.2, epsilon=0.2, gamma='scale'),
            'LASSO': LassoCV(cv=5, random_state=42, max_iter=10000),
            'Bayesian GPR': GaussianProcessRegressor(
                kernel=C(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=2.5) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e-1)),
                alpha=1e-6,
                optimizer='fmin_l_bfgs_b',
                n_restarts_optimizer=5,
                normalize_y=True,
                copy_X_train=True,
                random_state=42
            )
        }
        
        # Color mapping
        color_map = {
            'Poly': '#00ffff',  # Cyan
            'Nano': '#ff0000'   # Red
        }
        
        # Get ranges for plotting
        strain_rate_min_log = 5.9
        strain_rate_max_log = 6.4
        shock_stress_min = df_clean['shock stress (GPa)'].min()
        shock_stress_max = df_clean['shock stress (GPa)'].max()
        
        # Create prediction grid
        feat1_range = np.linspace(strain_rate_min_log, strain_rate_max_log, 30)
        feat2_range = np.linspace(shock_stress_min, shock_stress_max, 30)
        
        X1, X2 = np.meshgrid(feat1_range, feat2_range)
        pred_grid = np.zeros((900, len(feature_cols)))
        pred_grid[:, feature_cols.index('Strain Rate (s^-1)')] = X1.flatten()
        pred_grid[:, feature_cols.index('shock stress (GPa)')] = X2.flatten()
        pred_grid_scaled = scaler.transform(pred_grid)
        
        # Define different camera views
        views = [
            {'name': 'Spall Strength vs Strain Rate', 'eye': dict(x=2, y=0, z=0)},
            {'name': 'Spall Strength vs Shock Stress', 'eye': dict(x=0, y=2, z=0)},
            {'name': 'Shock Stress vs Strain Rate', 'eye': dict(x=0, y=0, z=2)},
            {'name': 'Isometric View', 'eye': dict(x=1.5, y=1.5, z=1.5)}
        ]
        
        frames = []
        
        for view_idx, view in enumerate(views):
            logging.info(f"Generating frame {view_idx + 1}/{len(views)}: {view['name']}")
            
            # Create figure for this view
            fig = make_subplots(
                rows=2, cols=3,
                subplot_titles=['Random Forest', 'Gradient Boosting', 'SVR', 'LASSO', 'Bayesian GPR', ''],
                specs=[[{'type': 'surface'}, {'type': 'surface'}, {'type': 'surface'}],
                       [{'type': 'surface'}, {'type': 'surface'}, None]],
                vertical_spacing=0.1,
                horizontal_spacing=0.08
            )
            
            # Process each material and model
            for material in materials_to_plot:
                material_data = df_clean[df_clean['Material'] == material]
                
                if len(material_data) < 5:
                    continue
                
                # Prepare material-specific data
                X_mat = material_data[feature_cols].copy()
                y_mat = material_data[target_col].copy()
                
                valid_mask = X_mat['Strain Rate (s^-1)'] > 0
                X_mat = X_mat[valid_mask]
                y_mat = y_mat[valid_mask]
                
                if len(X_mat) < 5:
                    continue
                
                X_mat['Strain Rate (s^-1)'] = np.log10(X_mat['Strain Rate (s^-1)'])
                
                if X_mat.isnull().any().any() or y_mat.isnull().any():
                    continue
                
                # Scale material-specific data
                X_mat_scaled = scaler.transform(X_mat)
                X_mat_scaled = pd.DataFrame(X_mat_scaled, columns=feature_cols)
                
                # Train models and create surface plots
                for i, (model_name, model) in enumerate(models.items()):
                    row = (i // 3) + 1
                    col = (i % 3) + 1
                    
                    # Train model
                    model.fit(X_mat_scaled, y_mat)
                    
                    # Make predictions
                    predictions = model.predict(pred_grid_scaled)
                    predictions = predictions.reshape(X1.shape)
                    
                    # Create 3D surface plot
                    surface = go.Surface(
                        x=X1,  # log10(Strain Rate) - x-axis
                        y=X2,  # Shock Stress - y-axis
                        z=predictions,  # Spall Strength - z-axis
                        colorscale=[[0, color_map[material]], [1, color_map[material]]],
                        name=f'{material} {model_name}',
                        showscale=False,
                        opacity=0.7,
                        hoverinfo='x+y+z+name'
                    )
                    
                    fig.add_trace(surface, row=row, col=col)
                    
                    # Add scatter points of actual data
                    scatter = go.Scatter3d(
                        x=np.log10(material_data['Strain Rate (s^-1)']),
                        y=material_data['shock stress (GPa)'],
                        z=material_data['Spall Strength (GPa)'],
                        mode='markers',
                        marker=dict(
                            size=3,
                            color=color_map[material],
                            opacity=0.8,
                            line=dict(color='black', width=0.5)
                        ),
                        name=f'{material} Data Points',
                        showlegend=False
                    )
                    
                    fig.add_trace(scatter, row=row, col=col)
            
            # Update layout for this view
            fig.update_layout(
                title=dict(
                    text=f'ML Model Surface Plots - {view["name"]}',
                    x=0.5,
                    font=dict(size=16, color='black')
                ),
                width=1600,  # Increased from 1200
                height=1200,  # Increased from 800
                showlegend=True,
                legend=dict(
                    x=0.02,
                    y=0.98,
                    bgcolor='rgba(255,255,255,0.8)',
                    bordercolor='black',
                    borderwidth=1
                ),
                margin=dict(l=50, r=50, t=80, b=50),
                template='plotly_white'
            )
            
            # Update scene configuration for all subplots
            for row in [1, 2]:
                for col in [1, 2, 3]:
                    # Skip the empty subplot (row=2, col=3)
                    if row == 2 and col == 3:
                        continue
                    fig.update_scenes(
                        xaxis_title='log₁₀(Strain Rate (s⁻¹))',
                        yaxis_title='Shock Stress (GPa)',
                        zaxis_title='Spall Strength (GPa)',
                        xaxis=dict(range=[5.9, 6.4]),
                        yaxis=dict(range=[shock_stress_min, shock_stress_max]),
                        zaxis=dict(range=[df_clean['Spall Strength (GPa)'].min(), 
                                         df_clean['Spall Strength (GPa)'].max()]),
                        camera=dict(eye=view['eye']),
                        aspectmode='cube',
                        aspectratio=dict(x=1, y=1, z=1),
                        row=row, col=col
                    )
            
            # Convert plot to image
            img_bytes = fig.to_image(format="png", width=1600, height=1200)  # Increased from 1200x800
            img = Image.open(io.BytesIO(img_bytes))
            frames.append(np.array(img))
        
        # Save as GIF
        gif_path = os.path.join(plots_dir, 'surface_plots_views_cycle.gif')
        imageio.mimsave(gif_path, frames, duration=15.0, loop=0)  # 15 seconds per frame - very slow
        
        logging.info(f"Saved surface plots views cycle GIF to: {gif_path}")
        
    except Exception as e:
        logging.error(f"Error creating surface views GIF: {str(e)}")
        import traceback
        logging.error(f"Full error traceback:\n{traceback.format_exc()}")

def plot_spall_strength_analysis(df, plots_dir):
    """Generate analysis plots of spall strength vs strain rate and shock stress"""
    
    try:
        logging.info("\nGenerating spall strength analysis plots...")
        
        # Filter data to only include Poly and Nano materials
        materials_to_plot = ['Poly', 'Nano']
        df_filtered = df[df['Material'].isin(materials_to_plot)].copy()
        
        logging.info(f"Filtered data for analysis: {len(df_filtered)} rows")
        logging.info(f"Materials included: {df_filtered['Material'].unique()}")
        
        # Handle missing values
        required_cols = ['Strain Rate (s^-1)', 'shock stress (GPa)', 'Spall Strength (GPa)']
        df_clean = df_filtered.dropna(subset=required_cols)
        logging.info(f"After removing missing values: {len(df_clean)} rows")
        
        # Remove outliers using IQR method
        def remove_outliers_iqr(df, columns, factor=1.5):
            df_clean = df.copy()
            for col in columns:
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - factor * IQR
                upper_bound = Q3 + factor * IQR
                
                outliers = (df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)
                outlier_count = outliers.sum()
                
                if outlier_count > 0:
                    logging.info(f"Removing {outlier_count} outliers from {col} (bounds: {lower_bound:.2e} to {upper_bound:.2e})")
                    df_clean = df_clean[~outliers]
            
            return df_clean
        
        # Remove outliers
        df_clean = remove_outliers_iqr(df_clean, required_cols, factor=1.5)
        logging.info(f"After outlier removal: {len(df_clean)} rows")
        
        if len(df_clean) < 10:
            logging.warning("Insufficient data for analysis after cleaning")
            return
        
        # Color mapping
        color_map = {
            'Poly': '#00ffff',  # Cyan
            'Nano': '#ff0000'   # Red
        }
        
        # Create subplots - 2x2 layout
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['All Data: Spall Strength vs Strain Rate (Log Scale)', 
                          'All Data: Spall Strength vs Shock Stress',
                          '95% CI: Spall Strength vs Strain Rate (Log Scale)',
                          '95% CI: Spall Strength vs Shock Stress'],
            specs=[[{'type': 'scatter'}, {'type': 'scatter'}],
                   [{'type': 'scatter'}, {'type': 'scatter'}]],
            vertical_spacing=0.12,
            horizontal_spacing=0.1
        )
        
        # Plot 1: All Data: Spall Strength vs Strain Rate (Log Scale)
        for material in materials_to_plot:
            material_data = df_clean[df_clean['Material'] == material]
            
            if len(material_data) < 3:
                logging.warning(f"Insufficient data for {material}: {len(material_data)} samples")
                continue
            
            logging.info(f"Processing {material} material: {len(material_data)} samples")
            
            # Plot strain rate on log scale (no transformation applied to data)
            fig.add_trace(
                go.Scatter(
                    x=material_data['Strain Rate (s^-1)'],
                    y=material_data['Spall Strength (GPa)'],
                    mode='markers',
                    marker=dict(
                        size=8,
                        color=color_map[material],
                        opacity=0.8,
                        line=dict(color='black', width=1)
                    ),
                    name=f'{material} (n={len(material_data)})',
                    text=[f'{material}<br>Strain Rate: {x:.2e} s⁻¹<br>Spall Strength: {y:.2f} GPa' 
                          for x, y in zip(material_data['Strain Rate (s^-1)'], 
                                        material_data['Spall Strength (GPa)'])],
                    hoverinfo='text'
                ),
                row=1, col=1
            )
        
        # Plot 2: All Data: Spall Strength vs Shock Stress
        for material in materials_to_plot:
            material_data = df_clean[df_clean['Material'] == material]
            
            if len(material_data) < 3:
                continue
            
            fig.add_trace(
                go.Scatter(
                    x=material_data['shock stress (GPa)'],
                    y=material_data['Spall Strength (GPa)'],
                    mode='markers',
                    marker=dict(
                        size=8,
                        color=color_map[material],
                        opacity=0.8,
                        line=dict(color='black', width=1)
                    ),
                    name=f'{material} (n={len(material_data)})',
                    text=[f'{material}<br>Shock Stress: {x:.1f} GPa<br>Spall Strength: {y:.2f} GPa' 
                          for x, y in zip(material_data['shock stress (GPa)'], 
                                        material_data['Spall Strength (GPa)'])],
                    hoverinfo='text',
                    showlegend=False  # Hide legend for second plot to avoid duplication
                ),
                row=1, col=2
            )
        
        # Plot 3: 95% CI: Spall Strength vs Strain Rate (Log Scale)
        for material in materials_to_plot:
            material_data = df_clean[df_clean['Material'] == material].copy()  # Make a copy to avoid issues
            
            if len(material_data) < 3:
                continue
            
            # Sort data by strain rate for proper trend line
            sorted_data = material_data.sort_values('Strain Rate (s^-1)')
            x_data = sorted_data['Strain Rate (s^-1)'].values  # Convert to numpy array
            y_data = sorted_data['Spall Strength (GPa)'].values  # Convert to numpy array
            
            # Calculate linear fit
            coeffs = np.polyfit(x_data, y_data, 1)
            trend = np.polyval(coeffs, x_data)
            
            # Calculate standard deviation of residuals
            residuals = y_data - trend
            std_residuals = np.std(residuals)
            
            # Calculate confidence bands (1.96 * std for 95% CI)
            upper_band = trend + 1.96 * std_residuals
            lower_band = trend - 1.96 * std_residuals
            
            # Ensure bands don't go below reasonable spall strength values
            min_spall = 1.0  # Minimum reasonable spall strength in GPa
            lower_band = np.maximum(lower_band, min_spall)
            
            # Log debugging information for Poly material
            if material == 'Poly':
                logging.info(f"\nPoly material std band calculation:")
                logging.info(f"  Data range: {y_data.min():.2f} to {y_data.max():.2f} GPa")
                logging.info(f"  Trend range: {trend.min():.2f} to {trend.max():.2f} GPa")
                logging.info(f"  Std of residuals: {std_residuals:.3f} GPa")
                logging.info(f"  Lower band range: {lower_band.min():.2f} to {lower_band.max():.2f} GPa")
                logging.info(f"  Upper band range: {upper_band.min():.2f} to {upper_band.max():.2f} GPa")
            
            # Add confidence interval bands (translucent)
            fig.add_trace(
                go.Scatter(
                    x=x_data,
                    y=upper_band,
                    mode='lines',
                    line=dict(color=color_map[material], width=0),
                    fill='tonexty',
                    fillcolor=color_map[material],
                    opacity=0.15,  # Increased from 0.03 to make more visible
                    name=f'{material} ±1.96σ',
                    showlegend=False
                ),
                row=2, col=1
            )
            
            fig.add_trace(
                go.Scatter(
                    x=x_data,
                    y=lower_band,
                    mode='lines',
                    line=dict(color=color_map[material], width=0),
                    fill='tonexty',
                    fillcolor=color_map[material],
                    opacity=0.15,  # Increased from 0.03 to make more visible
                    name=f'{material} ±1.96σ',
                    showlegend=False
                ),
                row=2, col=1
            )
            
            # Add trend line (thick, solid line)
            fig.add_trace(
                go.Scatter(
                    x=x_data,
                    y=trend,
                    mode='lines',
                    line=dict(color=color_map[material], width=4, dash='solid'),
                    name=f'{material} Linear Fit',
                    showlegend=False
                ),
                row=2, col=1
            )
            
            # Add scatter points of actual data
            fig.add_trace(
                go.Scatter(
                    x=material_data['Strain Rate (s^-1)'],
                    y=material_data['Spall Strength (GPa)'],
                    mode='markers',
                    marker=dict(
                        size=6,
                        color=color_map[material],
                        opacity=0.7,
                        line=dict(color='black', width=0.5)
                    ),
                    name=f'{material} Data',
                    text=[f'{material}<br>Strain Rate: {x:.2e} s⁻¹<br>Spall Strength: {y:.2f} GPa' 
                          for x, y in zip(material_data['Strain Rate (s^-1)'], 
                                        material_data['Spall Strength (GPa)'])],
                    hoverinfo='text'
                ),
                row=2, col=1
            )
        
        # Plot 4: 95% CI: Spall Strength vs Shock Stress
        for material in materials_to_plot:
            material_data = df_clean[df_clean['Material'] == material].copy()  # Make a copy to avoid issues
            
            if len(material_data) < 3:
                continue
            
            # Sort data by shock stress for proper trend line
            sorted_data = material_data.sort_values('shock stress (GPa)')
            x_data = sorted_data['shock stress (GPa)'].values  # Convert to numpy array
            y_data = sorted_data['Spall Strength (GPa)'].values  # Convert to numpy array
            
            # Calculate linear fit
            coeffs = np.polyfit(x_data, y_data, 1)
            trend = np.polyval(coeffs, x_data)
            
            # Calculate standard deviation of residuals
            residuals = y_data - trend
            std_residuals = np.std(residuals)
            
            # Calculate confidence bands (1.96 * std for 95% CI)
            upper_band = trend + 1.96 * std_residuals
            lower_band = trend - 1.96 * std_residuals
            
            # Ensure bands don't go below reasonable spall strength values
            min_spall = 1.0  # Minimum reasonable spall strength in GPa
            lower_band = np.maximum(lower_band, min_spall)
            
            # Log debugging information for Poly material
            if material == 'Poly':
                logging.info(f"\nPoly material std band calculation:")
                logging.info(f"  Data range: {y_data.min():.2f} to {y_data.max():.2f} GPa")
                logging.info(f"  Trend range: {trend.min():.2f} to {trend.max():.2f} GPa")
                logging.info(f"  Std of residuals: {std_residuals:.3f} GPa")
                logging.info(f"  Lower band range: {lower_band.min():.2f} to {lower_band.max():.2f} GPa")
                logging.info(f"  Upper band range: {upper_band.min():.2f} to {upper_band.max():.2f} GPa")
            
            # Add confidence interval bands (translucent)
            fig.add_trace(
                go.Scatter(
                    x=x_data,
                    y=upper_band,
                    mode='lines',
                    line=dict(color=color_map[material], width=0),
                    fill='tonexty',
                    fillcolor=color_map[material],
                    opacity=0.15,  # Increased from 0.03 to make more visible
                    name=f'{material} ±1.96σ',
                    showlegend=False
                ),
                row=2, col=2
            )
            
            fig.add_trace(
                go.Scatter(
                    x=x_data,
                    y=lower_band,
                    mode='lines',
                    line=dict(color=color_map[material], width=0),
                    fill='tonexty',
                    fillcolor=color_map[material],
                    opacity=0.15,  # Increased from 0.03 to make more visible
                    name=f'{material} ±1.96σ',
                    showlegend=False
                ),
                row=2, col=2
            )
            
            # Add trend line (thick, solid line)
            fig.add_trace(
                go.Scatter(
                    x=x_data,
                    y=trend,
                    mode='lines',
                    line=dict(color=color_map[material], width=4, dash='solid'),
                    name=f'{material} Linear Fit',
                    showlegend=False
                ),
                row=2, col=2
            )
            
            # Add scatter points of actual data
            fig.add_trace(
                go.Scatter(
                    x=material_data['shock stress (GPa)'],
                    y=material_data['Spall Strength (GPa)'],
                    mode='markers',
                    marker=dict(
                        size=6,
                        color=color_map[material],
                        opacity=0.7,
                        line=dict(color='black', width=0.5)
                    ),
                    name=f'{material} Data',
                    text=[f'{material}<br>Shock Stress: {x:.1f} GPa<br>Spall Strength: {y:.2f} GPa' 
                          for x, y in zip(material_data['shock stress (GPa)'], 
                                        material_data['Spall Strength (GPa)'])],
                    hoverinfo='text'
                ),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            title=dict(
                text='Spall Strength Analysis: Raw Data Relationships with Confidence Intervals',
                x=0.5,
                font=dict(size=16, color='black')
            ),
            width=1200,
            height=800,  # Increased for 2x2 layout
            showlegend=True,
            legend=dict(
                x=0.02,
                y=0.98,
                bgcolor='rgba(255,255,255,0.8)',
                bordercolor='black',
                borderwidth=1
            ),
            margin=dict(l=50, r=50, t=80, b=50),
            template='plotly_white'
        )
        
        # Update axes for all subplots
        # Top row - All Data plots
        fig.update_xaxes(title_text='Strain Rate (s⁻¹)', type='log', row=1, col=1)
        fig.update_yaxes(title_text='Spall Strength (GPa)', row=1, col=1)
        
        fig.update_xaxes(title_text='Shock Stress (GPa)', type='linear', row=1, col=2)
        fig.update_yaxes(title_text='Spall Strength (GPa)', row=1, col=2)
        
        # Bottom row - 95% CI plots
        fig.update_xaxes(title_text='Strain Rate (s⁻¹)', type='log', row=2, col=1)
        fig.update_yaxes(title_text='Spall Strength (GPa)', row=2, col=1)
        
        fig.update_xaxes(title_text='Shock Stress (GPa)', type='linear', row=2, col=2)
        fig.update_yaxes(title_text='Spall Strength (GPa)', row=2, col=2)
        
        # Add statistical information
        stats_text = []
        for material in materials_to_plot:
            material_data = df_clean[df_clean['Material'] == material]
            if len(material_data) > 0:
                # Strain rate statistics
                strain_rate_mean = material_data['Strain Rate (s^-1)'].mean()
                strain_rate_std = material_data['Strain Rate (s^-1)'].std()
                
                # Shock stress statistics
                shock_stress_mean = material_data['shock stress (GPa)'].mean()
                shock_stress_std = material_data['shock stress (GPa)'].std()
                
                # Spall strength statistics
                spall_strength_mean = material_data['Spall Strength (GPa)'].mean()
                spall_strength_std = material_data['Spall Strength (GPa)'].std()
                
                stats_text.append(f"{material}: n={len(material_data)}")
                stats_text.append(f"  Strain Rate: {strain_rate_mean:.2e} ± {strain_rate_std:.2e} s⁻¹")
                stats_text.append(f"  Shock Stress: {shock_stress_mean:.1f} ± {shock_stress_std:.1f} GPa")
                stats_text.append(f"  Spall Strength: {spall_strength_mean:.2f} ± {spall_strength_std:.2f} GPa")
        
        # Add statistics as annotation
        fig.add_annotation(
            text='<br>'.join(stats_text),
            xref='paper', yref='paper',
            x=0.02, y=0.02,
            showarrow=False,
            bgcolor='rgba(255,255,255,0.9)',
            bordercolor='black',
            borderwidth=1,
            font=dict(size=10)
        )
        
        # Save plot
        output_file = os.path.join(plots_dir, 'spall_strength_analysis.html')
        fig.write_html(output_file, include_plotlyjs=True)
        
        logging.info(f"Saved spall strength analysis plot to: {output_file}")
        
        # Log statistical summary
        logging.info("\nStatistical Summary:")
        for material in materials_to_plot:
            material_data = df_clean[df_clean['Material'] == material]
            if len(material_data) > 0:
                logging.info(f"\n{material} Material:")
                logging.info(f"  Sample size: {len(material_data)}")
                logging.info(f"  Strain Rate range: {material_data['Strain Rate (s^-1)'].min():.2e} to {material_data['Strain Rate (s^-1)'].max():.2e} s⁻¹")
                logging.info(f"  Shock Stress range: {material_data['shock stress (GPa)'].min():.1f} to {material_data['shock stress (GPa)'].max():.1f} GPa")
                logging.info(f"  Spall Strength range: {material_data['Spall Strength (GPa)'].min():.2f} to {material_data['Spall Strength (GPa)'].max():.2f} GPa")
        
    except Exception as e:
        logging.error(f"Error generating spall strength analysis plot: {str(e)}")
        import traceback
        logging.error(f"Full error traceback:\n{traceback.format_exc()}")

def generate_enhanced_bo_plots(enhanced_bo, X_train, y_train, suggestions, acq_values, 
                             bounds, plots_dir, timestamp, material="Combined"):
    """Generate comprehensive Enhanced BO visualization plots"""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create prediction grids for plotting
        strain_rate_grid = np.linspace(bounds[0, 0], bounds[0, 1], 50)
        shock_stress_grid = np.linspace(bounds[1, 0], bounds[1, 1], 50)
        
        print("  • Generating 2D plots (strain rate vs spall strength)...")
        
        # 1. Spall Strength vs Strain Rate (with shock stress fixed at median)
        median_shock = np.median(X_train[:, 1])
        X_sr_grid = np.column_stack([strain_rate_grid, np.full_like(strain_rate_grid, median_shock)])
        
        # Get GP ensemble predictions
        mean_pred_sr, total_unc_sr, epistemic_unc_sr, aleatoric_unc_sr = enhanced_bo.predict_ensemble_with_uncertainty(X_sr_grid)
        
        # Convert back to actual strain rate for plotting
        actual_strain_rates = 10**strain_rate_grid
        actual_strain_rates_data = 10**X_train[:, 0]
        
        plt.figure(figsize=(12, 8))
        
        # Plot training data
        plt.scatter(actual_strain_rates_data, y_train, c='navy', alpha=0.6, s=50, label='Training Data', zorder=5)
        
        # Plot GP mean prediction
        plt.plot(actual_strain_rates, mean_pred_sr, 'r-', linewidth=3, label='GP Ensemble Mean', zorder=4)
        
        # Plot uncertainty bands
        plt.fill_between(actual_strain_rates, 
                        mean_pred_sr - 1.96*total_unc_sr, 
                        mean_pred_sr + 1.96*total_unc_sr, 
                        alpha=0.2, color='red', label='95% Confidence (Total)', zorder=2)
        
        plt.fill_between(actual_strain_rates, 
                        mean_pred_sr - 1.96*epistemic_unc_sr, 
                        mean_pred_sr + 1.96*epistemic_unc_sr, 
                        alpha=0.3, color='orange', label='95% Confidence (Epistemic)', zorder=3)
        
        # Plot suggested experiments
        suggested_sr = 10**suggestions[:, 0]
        suggested_spall = [enhanced_bo.predict_ensemble_with_uncertainty([s])[0][0] for s in suggestions]
        plt.scatter(suggested_sr, suggested_spall, c='lime', s=100, marker='*', 
                   edgecolors='black', linewidth=2, label='Suggested Experiments', zorder=6)
        
        plt.xlabel('Strain Rate (s⁻¹)', fontsize=14)
        plt.ylabel('Spall Strength (GPa)', fontsize=14)
        plt.title(f'{material} Enhanced BO: Spall Strength vs Strain Rate\n(Shock Stress fixed at {median_shock:.1f} GPa)', fontsize=16)
        plt.xscale('log')
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(os.path.join(plots_dir, f'{material.lower()}_enhanced_bo_spall_vs_strain_rate_{timestamp}.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("  • Generating 2D plots (shock stress vs spall strength)...")
        
        # 2. Spall Strength vs Shock Stress (with strain rate fixed at median)
        median_strain = np.median(X_train[:, 0])
        X_ss_grid = np.column_stack([np.full_like(shock_stress_grid, median_strain), shock_stress_grid])
        
        # Get GP ensemble predictions
        mean_pred_ss, total_unc_ss, epistemic_unc_ss, aleatoric_unc_ss = enhanced_bo.predict_ensemble_with_uncertainty(X_ss_grid)
        
        plt.figure(figsize=(12, 8))
        
        # Plot training data
        plt.scatter(X_train[:, 1], y_train, c='navy', alpha=0.6, s=50, label='Training Data', zorder=5)
        
        # Plot GP mean prediction
        plt.plot(shock_stress_grid, mean_pred_ss, 'r-', linewidth=3, label='GP Ensemble Mean', zorder=4)
        
        # Plot uncertainty bands
        plt.fill_between(shock_stress_grid, 
                        mean_pred_ss - 1.96*total_unc_ss, 
                        mean_pred_ss + 1.96*total_unc_ss, 
                        alpha=0.2, color='red', label='95% Confidence (Total)', zorder=2)
        
        plt.fill_between(shock_stress_grid, 
                        mean_pred_ss - 1.96*epistemic_unc_ss, 
                        mean_pred_ss + 1.96*epistemic_unc_ss, 
                        alpha=0.3, color='orange', label='95% Confidence (Epistemic)', zorder=3)
        
        # Plot suggested experiments
        suggested_ss = suggestions[:, 1]
        plt.scatter(suggested_ss, suggested_spall, c='lime', s=100, marker='*', 
                   edgecolors='black', linewidth=2, label='Suggested Experiments', zorder=6)
        
        plt.xlabel('Shock Stress (GPa)', fontsize=14)
        plt.ylabel('Spall Strength (GPa)', fontsize=14)
        plt.title(f'{material} Enhanced BO: Spall Strength vs Shock Stress\n(log10(Strain Rate) fixed at {median_strain:.2f})', fontsize=16)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(os.path.join(plots_dir, f'{material.lower()}_enhanced_bo_spall_vs_shock_stress_{timestamp}.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("  • Generating 3D surface plot...")
        
        # 3. 3D Surface Plot using Plotly
        X1_grid, X2_grid = np.meshgrid(strain_rate_grid, shock_stress_grid)
        grid_points = np.column_stack([X1_grid.ravel(), X2_grid.ravel()])
        
        # Get predictions for the entire grid
        mean_pred_grid, total_unc_grid, _, _ = enhanced_bo.predict_ensemble_with_uncertainty(grid_points)
        mean_pred_surface = mean_pred_grid.reshape(X1_grid.shape)
        total_unc_surface = total_unc_grid.reshape(X1_grid.shape)
        
        # Convert strain rate grid back to actual values for plotting
        actual_sr_grid = 10**X1_grid
        
        # Create 3D surface plot
        fig = go.Figure()
        
        # Add GP mean surface
        fig.add_trace(go.Surface(
            x=actual_sr_grid,
            y=X2_grid,
            z=mean_pred_surface,
            colorscale='Viridis',
            name='GP Ensemble Mean',
            showscale=True,
            colorbar=dict(title="Spall Strength (GPa)", x=0.85)
        ))
        
        # Add training data points
        actual_strain_rates_data = 10**X_train[:, 0]
        fig.add_trace(go.Scatter3d(
            x=actual_strain_rates_data,
            y=X_train[:, 1],
            z=y_train,
            mode='markers',
            marker=dict(size=6, color='red', symbol='circle'),
            name='Training Data'
        ))
        
        # Add suggested experiments
        suggested_sr_actual = 10**suggestions[:, 0]
        fig.add_trace(go.Scatter3d(
            x=suggested_sr_actual,
            y=suggestions[:, 1],
            z=suggested_spall,
            mode='markers',
            marker=dict(size=12, color='lime', symbol='diamond', 
                       line=dict(color='black', width=2)),
            name='Suggested Experiments'
        ))
        
        # Update layout
        fig.update_layout(
            title=dict(
                text=f'{material} Enhanced BO: 3D Surface Plot - Spall Strength Dependence',
                x=0.5,
                font=dict(size=16)
            ),
            scene=dict(
                xaxis_title='Strain Rate (s⁻¹)',
                yaxis_title='Shock Stress (GPa)',
                zaxis_title='Spall Strength (GPa)',
                xaxis=dict(type='log'),
                aspectmode='cube'
            ),
            width=1000,
            height=800,
            font=dict(size=12)
        )
        
        # Save as HTML
        fig.write_html(os.path.join(plots_dir, f'{material.lower()}_enhanced_bo_3d_surface_{timestamp}.html'), 
                      include_plotlyjs=True)
        
        print("  • Generating acquisition function plot...")
        
        # 4. Acquisition Function Heatmap
        # Calculate acquisition values for the grid
        acq_grid = []
        for point in grid_points:
            # Use the same acquisition calculation as in the BO
            acq_val = enhanced_bo.ensemble_acquisition(point.reshape(1, -1))[0]
            acq_grid.append(acq_val)
        
        acq_surface = np.array(acq_grid).reshape(X1_grid.shape)
        
        plt.figure(figsize=(12, 8))
        
        # Create heatmap
        extent = [10**bounds[0,0], 10**bounds[0,1], bounds[1,0], bounds[1,1]]
        plt.imshow(acq_surface, extent=extent, origin='lower', aspect='auto', cmap='hot')
        plt.colorbar(label='Ensemble Acquisition Value')
        
        # Plot training data
        plt.scatter(actual_strain_rates_data, X_train[:, 1], c='blue', s=30, alpha=0.7, 
                   label='Training Data', edgecolors='white', linewidth=1)
        
        # Plot suggested experiments
        plt.scatter(suggested_sr_actual, suggestions[:, 1], c='lime', s=100, marker='*', 
                   edgecolors='black', linewidth=2, label='Suggested Experiments')
        
        plt.xlabel('Strain Rate (s⁻¹)', fontsize=14)
        plt.ylabel('Shock Stress (GPa)', fontsize=14)
        plt.title(f'{material} Enhanced BO: Ensemble Acquisition Function Heatmap', fontsize=16)
        plt.xscale('log')
        plt.legend(fontsize=12)
        plt.tight_layout()
        
        plt.savefig(os.path.join(plots_dir, f'{material.lower()}_enhanced_bo_acquisition_heatmap_{timestamp}.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("  • Generating uncertainty decomposition plot...")
        
        # 5. Uncertainty Decomposition Plot
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
        
        # Total uncertainty
        im1 = ax1.imshow(total_unc_surface, extent=extent, origin='lower', aspect='auto', cmap='Reds')
        ax1.set_title('Total Uncertainty', fontsize=14)
        ax1.set_xlabel('Strain Rate (s⁻¹)', fontsize=12)
        ax1.set_ylabel('Shock Stress (GPa)', fontsize=12)
        ax1.set_xscale('log')
        plt.colorbar(im1, ax=ax1, label='Uncertainty (GPa)')
        
        # Epistemic uncertainty (for one representative point)
        _, _, epistemic_grid, _ = enhanced_bo.predict_ensemble_with_uncertainty(grid_points)
        epistemic_surface = epistemic_grid.reshape(X1_grid.shape)
        im2 = ax2.imshow(epistemic_surface, extent=extent, origin='lower', aspect='auto', cmap='Oranges')
        ax2.set_title('Epistemic Uncertainty\n(Model Uncertainty)', fontsize=14)
        ax2.set_xlabel('Strain Rate (s⁻¹)', fontsize=12)
        ax2.set_xscale('log')
        plt.colorbar(im2, ax=ax2, label='Uncertainty (GPa)')
        
        # Aleatoric uncertainty
        _, _, _, aleatoric_grid = enhanced_bo.predict_ensemble_with_uncertainty(grid_points)
        aleatoric_surface = aleatoric_grid.reshape(X1_grid.shape)
        im3 = ax3.imshow(aleatoric_surface, extent=extent, origin='lower', aspect='auto', cmap='Blues')
        ax3.set_title('Aleatoric Uncertainty\n(Data Noise)', fontsize=14)
        ax3.set_xlabel('Strain Rate (s⁻¹)', fontsize=12)
        ax3.set_xscale('log')
        plt.colorbar(im3, ax=ax3, label='Uncertainty (GPa)')
        
        # Add suggested experiments to all plots
        for ax in [ax1, ax2, ax3]:
            ax.scatter(suggested_sr_actual, suggestions[:, 1], c='lime', s=60, marker='*', 
                      edgecolors='black', linewidth=1)
        
        plt.suptitle(f'{material} Enhanced BO: Uncertainty Decomposition', fontsize=16)
        plt.tight_layout()
        
        plt.savefig(os.path.join(plots_dir, f'{material.lower()}_enhanced_bo_uncertainty_decomposition_{timestamp}.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Enhanced BO visualizations complete!")
        print(f"  📁 Saved 5 visualization files to: {plots_dir}")
        
    except Exception as e:
        print(f"❌ Error generating Enhanced BO plots: {e}")
        logging.error(f"Error in Enhanced BO plotting: {e}")

def run_bayesian_optimization(df, plots_dir):
    """Run Enhanced Bayesian Optimization for experimental design"""
    try:
        logging.info("\n" + "="*60)
        logging.info("ENHANCED BAYESIAN OPTIMIZATION FOR SPALL STRENGTH EXPERIMENTS")
        logging.info("="*60)
        
        print("\n🚀 Enhanced Bayesian Optimization for Spall Strength")
        print("=" * 60)
        print("🎯 ENHANCED FEATURES:")
        print("• GP Ensemble (3 GPs with different noise levels)")
        print("• Automatic kernel selection via cross-validation")
        print("• Ensemble acquisition functions (EI + UCB + PI + Entropy)")
        print("• Batch experiment suggestions (1-5 experiments at once)")
        print("• Physics-informed constraints for feasible experiments")
        print("• Adaptive exploration parameters")
        print("• Enhanced uncertainty quantification")
        print("• Diversity-based experiment selection")
        
        # Prepare data for Enhanced Bayesian Optimization
        logging.info("Preparing data for Enhanced Bayesian Optimization...")
        
        # Define features for BO
        feature_cols = ['Strain Rate (s^-1)', 'shock stress (GPa)']
        target_col = 'Spall Strength (GPa)'
        
        # Apply Enhanced BO separately to each material
        materials_to_analyze = ['Poly', 'Nano']
        
        print("\n🔬 MATERIAL-SPECIFIC ENHANCED BAYESIAN OPTIMIZATION")
        print("=" * 60)
        print("🎯 Applying Enhanced BO separately to each material for optimal results")
        print("📊 This ensures material-specific spall strength behavior is captured")
        print("🧪 Provides targeted experiment suggestions for each material")
        print()
        
        # Store material-specific enhanced BO models
        material_enhanced_bo_models = {}
        
        for material in materials_to_analyze:
            print(f"\n{'='*20} {material.upper()} MATERIAL {'='*20}")
            
            # Filter data for current material
            df_material = df[df['Material'] == material].copy()
            
            # Clean material-specific data
            df_clean = df_material.dropna(subset=feature_cols + [target_col])
            df_clean = df_clean[df_clean['Spall Strength (GPa)'] >= 2.0]
            df_clean = df_clean[df_clean['Strain Rate (s^-1)'] > 0]
            
            logging.info(f"\n{material} material - Cleaned data: {len(df_clean)} samples")
            
            if len(df_clean) < 5:
                logging.warning(f"Insufficient {material} data for Bayesian Optimization (need at least 5 samples)")
                print(f"⚠️  Insufficient {material} data for Bayesian Optimization (only {len(df_clean)} samples)")
                continue
            
            # Extract features and target for this material
            X = df_clean[feature_cols].values
            y = df_clean[target_col].values
            
            # Apply log10 transformation to strain rate
            X[:, 0] = np.log10(X[:, 0])
            feature_names = ['log10(Strain Rate (s^-1))', 'shock stress (GPa)']
            
            # Remove any remaining invalid values
            valid_mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
            X = X[valid_mask]
            y = y[valid_mask]
            
            # Apply regression-based outlier detection and removal
            print(f"🔍 {material} - Applying regression-based outlier detection...")
            
            # Fit linear regression model to capture the trend
            from sklearn.linear_model import LinearRegression
            regressor = LinearRegression()
            regressor.fit(X, y)
            
            # Predict spall strength using the regression model
            y_pred = regressor.predict(X)
            
            # Calculate residuals (deviations from the trend)
            residuals = y - y_pred
            
            # Calculate statistics of residuals
            residual_mean = np.mean(residuals)
            residual_std = np.std(residuals)
            
            # Define outlier thresholds based on residuals (2-sigma rule)
            residual_lower = residual_mean - 2 * residual_std
            residual_upper = residual_mean + 2 * residual_std
            
            # Identify outliers based on residual deviations
            target_outliers = (residuals < residual_lower) | (residuals > residual_upper)
            
            # Also check for feature outliers (points with extreme feature values)
            X_mean = np.mean(X, axis=0)
            X_std = np.std(X, axis=0)
            X_lower = X_mean - 2 * X_std
            X_upper = X_mean + 2 * X_std
            feature_outliers = np.any((X < X_lower) | (X > X_upper), axis=1)
            
            # Check for data range-based outliers (isolated points in feature space)
            from sklearn.neighbors import NearestNeighbors
            
            # Ask user for domain outlier detection aggressiveness
            if material == 'Poly':  # Only ask once for the first material
                print("\n🔍 DOMAIN OUTLIER DETECTION SETTINGS:")
                print("Choose the aggressiveness level for detecting isolated data points:")
                print("1. Conservative (2×std) - ~5% outliers detected")
                print("2. Moderate (1.5×std) - ~10-15% outliers detected")
                print("3. Aggressive (1×std) - ~15-25% outliers detected")
                print("4. Very Aggressive (85th percentile) - ~15% outliers detected")
                print("5. Custom - Specify your own threshold")
                
                try:
                    outlier_choice = input("\nEnter your choice (1-5, default=1): ").strip()
                    if not outlier_choice:
                        outlier_choice = "1"
                    outlier_choice = int(outlier_choice)
                    if outlier_choice not in [1, 2, 3, 4, 5]:
                        print("Invalid choice, using default (Conservative)")
                        outlier_choice = 1
                except (ValueError, EOFError):
                    print("Invalid input, using default (Conservative)")
                    outlier_choice = 1
                
                # Store the choice for all materials
                global_domain_outlier_choice = outlier_choice
            
            # Use k-nearest neighbors to find isolated points
            if global_domain_outlier_choice in [1, 2, 3]:  # Conservative, Moderate, Aggressive
                n_neighbors = min(5, len(X) - 1)  # Use 5 neighbors or less if dataset is small
            else:  # Very Aggressive or Custom
                n_neighbors = min(3, len(X) - 1)  # Use fewer neighbors for more aggressive detection
            
            nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='auto').fit(X)
            distances, indices = nbrs.kneighbors(X)
            
            # Calculate average distance to k nearest neighbors for each point
            avg_distances = np.mean(distances, axis=1)
            
            # Find points with unusually large average distances (isolated points)
            distance_mean = np.mean(avg_distances)
            distance_std = np.std(avg_distances)
            
            # Set threshold based on user choice
            if global_domain_outlier_choice == 1:  # Conservative
                distance_threshold = distance_mean + 2 * distance_std
                threshold_type = "Conservative (2×std)"
            elif global_domain_outlier_choice == 2:  # Moderate
                distance_threshold = distance_mean + 1.5 * distance_std
                threshold_type = "Moderate (1.5×std)"
            elif global_domain_outlier_choice == 3:  # Aggressive
                distance_threshold = distance_mean + 1.0 * distance_std
                threshold_type = "Aggressive (1×std)"
            elif global_domain_outlier_choice == 4:  # Very Aggressive
                distance_threshold = np.percentile(avg_distances, 85)
                threshold_type = "Very Aggressive (85th percentile)"
            elif global_domain_outlier_choice == 5:  # Custom
                try:
                    custom_threshold = input(f"Enter custom threshold (current mean={distance_mean:.4f}, std={distance_std:.4f}): ").strip()
                    if custom_threshold:
                        distance_threshold = float(custom_threshold)
                    else:
                        distance_threshold = distance_mean + 1.5 * distance_std
                    threshold_type = f"Custom ({distance_threshold:.4f})"
                except (ValueError, EOFError):
                    distance_threshold = distance_mean + 1.5 * distance_std
                    threshold_type = "Custom (fallback to 1.5×std)"
            else:
                distance_threshold = distance_mean + 2 * distance_std
                threshold_type = "Conservative (2×std)"
            
            # Points with average distance > threshold are considered isolated
            range_outliers = avg_distances > distance_threshold
            
            # Combine all types of outliers
            all_outliers = feature_outliers | target_outliers | range_outliers
            
            # Count outliers
            n_outliers = np.sum(all_outliers)
            n_total = len(X)
            
            print(f"📊 {material} - Comprehensive Outlier Analysis:")
            print(f"  • Total samples: {n_total}")
            print(f"  • Outliers detected: {n_outliers} ({100*n_outliers/n_total:.1f}%)")
            print(f"  • Feature outliers: {np.sum(feature_outliers)}")
            print(f"  • Residual outliers: {np.sum(target_outliers)}")
            print(f"  • Range outliers (isolated): {np.sum(range_outliers)}")
            print(f"  • Domain outlier detection: {threshold_type}")
            print(f"  • Regression R² score: {regressor.score(X, y):.4f}")
            print(f"  • Residual statistics: mean={residual_mean:.4f}, std={residual_std:.4f}")
            print(f"  • Distance statistics: mean={distance_mean:.4f}, std={distance_std:.4f}, threshold={distance_threshold:.4f}")
            
            # Show outlier details
            if n_outliers > 0:
                outlier_indices = np.where(all_outliers)[0]
                outlier_residuals = residuals[outlier_indices]
                outlier_distances = avg_distances[outlier_indices]
                
                print(f"  • Outlier indices: {outlier_indices}")
                print(f"  • Outlier spall strengths: {y[outlier_indices]}")
                print(f"  • Outlier predicted values: {y_pred[outlier_indices]}")
                print(f"  • Outlier residuals: {outlier_residuals}")
                print(f"  • Outlier avg distances: {outlier_distances}")
                print(f"  • Outlier strain rates: {10**X[outlier_indices, 0]}")
                print(f"  • Outlier shock stresses: {X[outlier_indices, 1]}")
                
                # Show outlier types
                for i, idx in enumerate(outlier_indices):
                    outlier_types = []
                    if feature_outliers[idx]:
                        outlier_types.append("Feature")
                    if target_outliers[idx]:
                        outlier_types.append("Residual")
                    if range_outliers[idx]:
                        outlier_types.append("Range")
                    print(f"    - Index {idx}: {', '.join(outlier_types)} outlier")
            
            # Remove outliers
            X_clean = X[~all_outliers]
            y_clean = y[~all_outliers]
            
            # Update X and y with cleaned data
            X = X_clean
            y = y_clean
            
            print(f"✅ {material} - Outlier removal complete!")
            print(f"  • Cleaned dataset: {len(X)} samples")
            print(f"  • Removed {n_outliers} outliers")
            
            logging.info(f"{material} - Final dataset: {len(X)} samples, {X.shape[1]} features")
            logging.info(f"{material} - Feature ranges:")
            for i, name in enumerate(feature_names):
                logging.info(f"  {name}: [{X[:, i].min():.3f}, {X[:, i].max():.3f}]")
            logging.info(f"{material} - Target range: [{y.min():.3f}, {y.max():.3f}] GPa")
            
            print(f"📊 {material} Dataset: {len(X)} samples")
            print(f"🎯 {material} Spall Strength Range: {y.min():.2f} - {y.max():.2f} GPa")
            print(f"⚡ {material} Strain Rate Range: {10**X[:, 0].min():.2e} - {10**X[:, 0].max():.2e} s⁻¹")
            print(f"💥 {material} Shock Stress Range: {X[:, 1].min():.1f} - {X[:, 1].max():.1f} GPa")
            
            # Initialize Enhanced Bayesian Optimization for this material
            print(f"\n🔧 Initializing Enhanced BO for {material}...")
            
            # Use balanced configuration for each material
            enhanced_bo = EnhancedBayesianOptimization(
                acquisition_functions=['ei', 'ucb', 'pi'],
                batch_size=5,
                constraint_handling=True,
                physics_informed=True,
                adaptive_exploration=True,
                random_state=42
            )
            
            print(f"📊 Fitting Enhanced GP Ensemble for {material}...")
            print("• Performing automatic kernel selection...")
            print("• Training GP ensemble (3 models)...")
            print("• Calculating ensemble performance...")
            
            enhanced_bo.fit(X, y, feature_names, target_col)
            
            # Store the material-specific enhanced BO model
            material_enhanced_bo_models[material] = enhanced_bo
        
            # Define experimental bounds for this material
            data_bounds = np.array([
                [X[:, 0].min(), X[:, 0].max()],  # log10(Strain Rate) bounds
                [X[:, 1].min(), X[:, 1].max()]   # Shock Stress bounds  
            ])
            
            # Expand bounds slightly for exploration (5% on each side)
            range_expansion = 0.05
            expanded_bounds = np.array([
                [data_bounds[0, 0] - range_expansion * (data_bounds[0, 1] - data_bounds[0, 0]),
                 data_bounds[0, 1] + range_expansion * (data_bounds[0, 1] - data_bounds[0, 0])],
                [data_bounds[1, 0] - range_expansion * (data_bounds[1, 1] - data_bounds[1, 0]),
                 data_bounds[1, 1] + range_expansion * (data_bounds[1, 1] - data_bounds[1, 0])]
            ])
            
            # Apply physics-based bounds
            physics_bounds = np.array([
                [5.5, 6.8],   # log10(Strain Rate): reasonable experimental range
                [5.0, 60.0]   # Shock Stress: feasible equipment range
            ])
            
            # Use intersection of expanded bounds and physics bounds
            final_bounds = np.array([
                [max(expanded_bounds[0, 0], physics_bounds[0, 0]),
                 min(expanded_bounds[0, 1], physics_bounds[0, 1])],
                [max(expanded_bounds[1, 0], physics_bounds[1, 0]),
                 min(expanded_bounds[1, 1], physics_bounds[1, 1])]
            ])
            
            logging.info(f"{material} - Experimental bounds (with physics constraints):")
            logging.info(f"  log10(Strain Rate): [{final_bounds[0, 0]:.3f}, {final_bounds[0, 1]:.3f}]")
            logging.info(f"  Shock Stress: [{final_bounds[1, 0]:.1f}, {final_bounds[1, 1]:.1f}] GPa")
            
            # Generate batch experiment suggestions for this material
            max_batch = enhanced_bo.batch_size
            n_suggestions = max_batch  # Use default batch size for each material
            
            print(f"\n🎯 Generating {n_suggestions} experiment suggestions for {material}...")
            print("• Evaluating 2000 candidate experiments...")
            print("• Applying physics constraints...")
            print("• Calculating ensemble acquisition functions...")
            print("• Selecting diverse batch of experiments...")
            
            suggestions, acq_values = enhanced_bo.suggest_batch_experiments(
                bounds=final_bounds,
                n_suggestions=n_suggestions
            )
            
            # Display enhanced suggestions for this material
            print(f"\n📋 {material.upper()} - ENHANCED BO RECOMMENDED EXPERIMENTS:")
            print("=" * 60)
            
            for i, (suggestion, acq_val) in enumerate(zip(suggestions, acq_values)):
                strain_rate_actual = 10**suggestion[0]  # Convert back from log10
                shock_stress = suggestion[1]
                
                print(f"Experiment {i+1}:")
                print(f"  • Strain Rate: {strain_rate_actual:.2e} s⁻¹ (log10 = {suggestion[0]:.3f})")
                print(f"  • Shock Stress: {shock_stress:.1f} GPa")
                print(f"  • Ensemble Acquisition: {acq_val:.4f}")
                
                # Get enhanced prediction with uncertainty decomposition
                mean_pred, total_unc, epistemic_unc, aleatoric_unc = enhanced_bo.predict_ensemble_with_uncertainty([suggestion])
                
                print(f"  • Predicted Spall Strength: {mean_pred[0]:.2f} ± {1.96*total_unc[0]:.2f} GPa (95% CI)")
                print(f"  • Uncertainty breakdown:")
                print(f"    - Total: ±{total_unc[0]:.3f} GPa")
                print(f"    - Epistemic (model): ±{epistemic_unc[0]:.3f} GPa")
                print(f"    - Aleatoric (noise): ±{aleatoric_unc[0]:.3f} GPa")
                print()
            
            # Save results for this material
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            bo_plots_dir = os.path.join(plots_dir, 'enhanced_bayesian_optimization')
            if not os.path.exists(bo_plots_dir):
                os.makedirs(bo_plots_dir)
            
            # Save experiment suggestions to CSV for this material
            suggestions_df = pd.DataFrame({
                'Material': [material] * len(suggestions),
                'Experiment_ID': [f'{material}_EXP_{i+1:03d}' for i in range(len(suggestions))],
                'log10_Strain_Rate': suggestions[:, 0],
                'Strain_Rate_s-1': [10**x for x in suggestions[:, 0]],
                'Shock_Stress_GPa': suggestions[:, 1],
                'Ensemble_Acquisition': acq_values,
                'Predicted_Spall_Strength_GPa': [enhanced_bo.predict_ensemble_with_uncertainty([s])[0][0] for s in suggestions],
                'Total_Uncertainty_GPa': [enhanced_bo.predict_ensemble_with_uncertainty([s])[1][0] for s in suggestions],
                'Epistemic_Uncertainty_GPa': [enhanced_bo.predict_ensemble_with_uncertainty([s])[2][0] for s in suggestions],
                'Aleatoric_Uncertainty_GPa': [enhanced_bo.predict_ensemble_with_uncertainty([s])[3][0] for s in suggestions]
            })
            
            suggestions_file = os.path.join(bo_plots_dir, f'{material.lower()}_enhanced_bo_suggestions_{timestamp}.csv')
            suggestions_df.to_csv(suggestions_file, index=False)
            logging.info(f"Saved {material} experiment suggestions to: {suggestions_file}")
            
            # Save model performance summary for this material
            performance_data = {
                'Metric': [
                    'Material',
                    'Ensemble_R2_Score',
                    'Number_of_GPs',
                    'Training_Samples',
                    'Best_Observed_Value',
                    'Acquisition_Functions',
                    'Batch_Size',
                    'Physics_Constraints',
                    'Adaptive_Exploration',
                    'Outliers_Removed',
                    'Outlier_Percentage',
                    'Original_Samples',
                    'Cleaned_Samples'
                ],
                'Value': [
                    material,
                    enhanced_bo.evaluate_ensemble(),
                    len(enhanced_bo.gp_ensemble),
                    len(X),
                    enhanced_bo.best_y,
                    str(enhanced_bo.acquisition_functions),
                    enhanced_bo.batch_size,
                    enhanced_bo.physics_informed,
                    enhanced_bo.adaptive_exploration,
                    n_outliers,
                    f"{100*n_outliers/n_total:.1f}%",
                    n_total,
                    len(X)
                ]
            }
            
            performance_df = pd.DataFrame(performance_data)
            performance_file = os.path.join(bo_plots_dir, f'{material.lower()}_enhanced_bo_performance_{timestamp}.csv')
            performance_df.to_csv(performance_file, index=False)
            logging.info(f"Saved {material} performance summary to: {performance_file}")
            
            # Skip material-specific plotting to avoid duplicates - will be done in combined analysis
            print(f"✅ {material} Enhanced BO analysis complete!")
            
            print(f"✅ {material} Enhanced BO analysis complete!")
            print(f"📁 Results saved to: {bo_plots_dir}")
            print(f"📊 {material} GP Ensemble R² score: {enhanced_bo.evaluate_ensemble():.4f}")
            print(f"🔧 {material} GP ensemble: {len(enhanced_bo.gp_ensemble)} models")
            print(f"📈 {material} Training samples: {len(X)}")
            print(f"🎯 {material} Generated {len(suggestions)} diverse experiment suggestions")
            print()
        
        print("\n🎉 MATERIAL-SPECIFIC ENHANCED BO COMPLETE!")
        print("=" * 60)
        print("✅ Applied Enhanced BO separately to each material")
        print("✅ Generated material-specific experiment suggestions")
        print("✅ Saved separate CSV files for each material")
        print("✅ Captured material-specific spall strength behavior")
        print()
        print("🔬 MATERIAL-SPECIFIC ADVANTAGES:")
        print("• Poly and Nano materials have different spall strength behaviors")
        print("• Material-specific GP models capture unique characteristics")
        print("• Targeted experiment suggestions for each material")
        print("• Separate uncertainty quantification per material")
        print("• Material-specific bounds and constraints")
        print()
        print("💡 Next steps:")
        print("   1. Review material-specific experiment suggestions")
        print("   2. Check separate CSV files for each material")
        print("   3. Perform material-specific experiments")
        print("   4. Update material-specific models with new data")
        print("   5. Compare Poly vs Nano spall strength behaviors")
        
        logging.info("Material-specific Enhanced Bayesian Optimization analysis completed successfully")
        
        # Now run combined analysis for comparison
        print("\n" + "="*20 + " COMBINED MATERIAL ANALYSIS " + "="*20)
        
        # Combine all data for comparison
        df_combined = df[df['Material'].isin(['Poly', 'Nano'])].copy()
        df_clean_combined = df_combined.dropna(subset=feature_cols + [target_col])
        df_clean_combined = df_clean_combined[df_clean_combined['Spall Strength (GPa)'] >= 2.0]
        df_clean_combined = df_clean_combined[df_clean_combined['Strain Rate (s^-1)'] > 0]
        
        if len(df_clean_combined) >= 10:
            # Extract features and target for combined analysis
            X_combined = df_clean_combined[feature_cols].values
            y_combined = df_clean_combined[target_col].values
            
            # Apply log10 transformation to strain rate
            X_combined[:, 0] = np.log10(X_combined[:, 0])
            
            # Remove any remaining invalid values
            valid_mask = np.isfinite(X_combined).all(axis=1) & np.isfinite(y_combined)
            X_combined = X_combined[valid_mask]
            y_combined = y_combined[valid_mask]
            
            # Apply 3-sigma outlier detection and removal for combined data
            print(f"🔍 Combined - Applying 3-sigma outlier detection...")
            
            # Calculate statistics for each feature and target
            X_combined_mean = np.mean(X_combined, axis=0)
            X_combined_std = np.std(X_combined, axis=0)
            y_combined_mean = np.mean(y_combined)
            y_combined_std = np.std(y_combined)
            
            # Define outlier thresholds (3-sigma rule)
            X_combined_lower = X_combined_mean - 3 * X_combined_std
            X_combined_upper = X_combined_mean + 3 * X_combined_std
            y_combined_lower = y_combined_mean - 3 * y_combined_std
            y_combined_upper = y_combined_mean + 3 * y_combined_std
            
            # Identify outliers
            feature_outliers_combined = np.any((X_combined < X_combined_lower) | (X_combined > X_combined_upper), axis=1)
            target_outliers_combined = (y_combined < y_combined_lower) | (y_combined > y_combined_upper)
            all_outliers_combined = feature_outliers_combined | target_outliers_combined
            
            # Count outliers
            n_outliers_combined = np.sum(all_outliers_combined)
            n_total_combined = len(X_combined)
            
            print(f"📊 Combined - Outlier Analysis:")
            print(f"  • Total samples: {n_total_combined}")
            print(f"  • Outliers detected: {n_outliers_combined} ({100*n_outliers_combined/n_total_combined:.1f}%)")
            print(f"  • Feature outliers: {np.sum(feature_outliers_combined)}")
            print(f"  • Target outliers: {np.sum(target_outliers_combined)}")
            
            # Show outlier details
            if n_outliers_combined > 0:
                outlier_indices_combined = np.where(all_outliers_combined)[0]
                print(f"  • Outlier indices: {outlier_indices_combined}")
                print(f"  • Outlier spall strengths: {y_combined[outlier_indices_combined]}")
                print(f"  • Outlier strain rates: {10**X_combined[outlier_indices_combined, 0]}")
                print(f"  • Outlier shock stresses: {X_combined[outlier_indices_combined, 1]}")
            
            # Remove outliers
            X_combined_clean = X_combined[~all_outliers_combined]
            y_combined_clean = y_combined[~all_outliers_combined]
            
            # Update X_combined and y_combined with cleaned data
            X_combined = X_combined_clean
            y_combined = y_combined_clean
            
            print(f"✅ Combined - Outlier removal complete!")
            print(f"  • Cleaned dataset: {len(X_combined)} samples")
            print(f"  • Removed {n_outliers_combined} outliers")
            
            print(f"📊 Combined Dataset: {len(X_combined)} samples")
            print(f"🎯 Combined Spall Strength Range: {y_combined.min():.2f} - {y_combined.max():.2f} GPa")
            
            # Initialize Enhanced BO for combined data
            enhanced_bo_combined = EnhancedBayesianOptimization(
                acquisition_functions=['ei', 'ucb', 'pi'],
                batch_size=5,
                constraint_handling=True,
                physics_informed=True,
                adaptive_exploration=True,
                random_state=42
            )
            
            print("🔧 Initializing Enhanced BO for Combined Data...")
            enhanced_bo_combined.fit(X_combined, y_combined, feature_names, target_col)
            
            # Define bounds for combined analysis
            data_bounds_combined = np.array([
                [X_combined[:, 0].min(), X_combined[:, 0].max()],
                [X_combined[:, 1].min(), X_combined[:, 1].max()]
            ])
            
            range_expansion = 0.05
            expanded_bounds_combined = np.array([
                [data_bounds_combined[0, 0] - range_expansion * (data_bounds_combined[0, 1] - data_bounds_combined[0, 0]),
                 data_bounds_combined[0, 1] + range_expansion * (data_bounds_combined[0, 1] - data_bounds_combined[0, 0])],
                [data_bounds_combined[1, 0] - range_expansion * (data_bounds_combined[1, 1] - data_bounds_combined[1, 0]),
                 data_bounds_combined[1, 1] + range_expansion * (data_bounds_combined[1, 1] - data_bounds_combined[1, 0])]
            ])
            
            # Apply physics-based bounds
            physics_bounds_combined = np.array([
                [5.5, 6.8],   # log10(Strain Rate): reasonable experimental range
                [5.0, 60.0]   # Shock Stress: feasible equipment range
            ])
            
            # Use intersection of expanded bounds and physics bounds
            final_bounds_combined = np.array([
                [max(expanded_bounds_combined[0, 0], physics_bounds_combined[0, 0]),
                 min(expanded_bounds_combined[0, 1], physics_bounds_combined[0, 1])],
                [max(expanded_bounds_combined[1, 0], physics_bounds_combined[1, 0]),
                 min(expanded_bounds_combined[1, 1], physics_bounds_combined[1, 1])]
            ])
            
            logging.info(f"Combined - Experimental bounds (with physics constraints):")
            logging.info(f"  log10(Strain Rate): [{final_bounds_combined[0, 0]:.3f}, {final_bounds_combined[0, 1]:.3f}]")
            logging.info(f"  Shock Stress: [{final_bounds_combined[1, 0]:.1f}, {final_bounds_combined[1, 1]:.1f}] GPa")
            
            # Generate batch experiment suggestions for combined data
            print(f"\n🎯 Generating {n_suggestions} experiment suggestions for combined data...")
            print("• Evaluating 2000 candidate experiments...")
            print("• Applying physics constraints...")
            print("• Calculating ensemble acquisition functions...")
            print("• Selecting diverse batch of experiments...")
            
            suggestions_combined, acq_values_combined = enhanced_bo_combined.suggest_batch_experiments(
                bounds=final_bounds_combined,
                n_suggestions=n_suggestions
            )
            
            # Display combined suggestions
            print(f"\n📋 COMBINED - ENHANCED BO RECOMMENDED EXPERIMENTS:")
            print("=" * 60)
            
            for i, (suggestion, acq_val) in enumerate(zip(suggestions_combined, acq_values_combined)):
                strain_rate_actual = 10**suggestion[0]  # Convert back from log10
                shock_stress = suggestion[1]
                
                print(f"Experiment {i+1}:")
                print(f"  • Strain Rate: {strain_rate_actual:.2e} s⁻¹ (log10 = {suggestion[0]:.3f})")
                print(f"  • Shock Stress: {shock_stress:.1f} GPa")
                print(f"  • Ensemble Acquisition: {acq_val:.4f}")
                
                # Get enhanced prediction with uncertainty decomposition
                mean_pred, total_unc, epistemic_unc, aleatoric_unc = enhanced_bo_combined.predict_ensemble_with_uncertainty([suggestion])
                
                print(f"  • Predicted Spall Strength: {mean_pred[0]:.2f} ± {1.96*total_unc[0]:.2f} GPa (95% CI)")
                print(f"  • Uncertainty breakdown:")
                print(f"    - Total: ±{total_unc[0]:.3f} GPa")
                print(f"    - Epistemic (model): ±{epistemic_unc[0]:.3f} GPa")
                print(f"    - Aleatoric (noise): ±{aleatoric_unc[0]:.3f} GPa")
                print()
            
            # Save combined suggestions to CSV
            suggestions_df_combined = pd.DataFrame({
                'Material': ['Combined'] * len(suggestions_combined),
                'Experiment_ID': [f'Combined_EXP_{i+1:03d}' for i in range(len(suggestions_combined))],
                'log10_Strain_Rate': suggestions_combined[:, 0],
                'Strain_Rate_s-1': [10**x for x in suggestions_combined[:, 0]],
                'Shock_Stress_GPa': suggestions_combined[:, 1],
                'Ensemble_Acquisition': acq_values_combined,
                'Predicted_Spall_Strength_GPa': [enhanced_bo_combined.predict_ensemble_with_uncertainty([s])[0][0] for s in suggestions_combined],
                'Total_Uncertainty_GPa': [enhanced_bo_combined.predict_ensemble_with_uncertainty([s])[1][0] for s in suggestions_combined],
                'Epistemic_Uncertainty_GPa': [enhanced_bo_combined.predict_ensemble_with_uncertainty([s])[2][0] for s in suggestions_combined],
                'Aleatoric_Uncertainty_GPa': [enhanced_bo_combined.predict_ensemble_with_uncertainty([s])[3][0] for s in suggestions_combined]
            })
            
            suggestions_file_combined = os.path.join(bo_plots_dir, f'combined_enhanced_bo_suggestions_{timestamp}.csv')
            suggestions_df_combined.to_csv(suggestions_file_combined, index=False)
            logging.info(f"Saved combined experiment suggestions to: {suggestions_file_combined}")
            
            # Generate combined plots with separate Poly and Nano surfaces
            print("📊 Generating Combined Enhanced BO visualizations with both materials on single 3D plot...")
            try:
                # First generate the standard combined plots (2D plots, acquisition heatmap, etc.)
                generate_enhanced_bo_plots(enhanced_bo_combined, X_combined, y_combined, suggestions_combined, acq_values_combined, 
                                         final_bounds_combined, bo_plots_dir, timestamp, "Combined")
                
                # Then generate the combined surface plot with both materials overlaid
                generate_combined_material_surfaces(df, feature_cols, target_col, enhanced_bo_combined, 
                                                  X_combined, y_combined, suggestions_combined, acq_values_combined,
                                                  final_bounds_combined, bo_plots_dir, timestamp, material_enhanced_bo_models)
                
                print("✅ Combined Enhanced BO plots with both materials on single 3D plot generated successfully!")
            except Exception as e:
                print(f"⚠️  Combined plotting error: {e}")
                logging.warning(f"Combined Enhanced BO plotting failed: {e}")
            
            print(f"✅ Combined Enhanced BO analysis complete!")
            print(f"📊 Combined GP Ensemble R² score: {enhanced_bo_combined.evaluate_ensemble():.4f}")
            print(f"🔧 Combined GP ensemble: {len(enhanced_bo_combined.gp_ensemble)} models")
            print(f"📈 Combined Training samples: {len(X_combined)}")
            print(f"🎯 Combined Generated {len(suggestions_combined)} diverse experiment suggestions")
            print(f"🔍 Combined Outliers removed: {n_outliers_combined} ({100*n_outliers_combined/n_total_combined:.1f}%)")
        else:
            print("⚠️  Insufficient combined data for analysis (need at least 10 samples)")
        
    except Exception as e:
        logging.error(f"Error in Enhanced Bayesian Optimization: {str(e)}")
        import traceback
        logging.error(f"Full error traceback:\n{traceback.format_exc()}")
        print(f"❌ Error in Enhanced Bayesian Optimization: {str(e)}")

def generate_combined_material_surfaces(df, feature_cols, target_col, enhanced_bo, X_combined, y_combined, 
                                      suggestions, acq_values, bounds, plots_dir, timestamp, material_enhanced_bo_models=None):
    """Generate a single 3D plot with both Poly and Nano surfaces overlaid"""
    try:
        import plotly.graph_objects as go
        
        print("  • Generating combined 3D surface plot with both Poly and Nano materials...")
        
        # Create a single 3D figure
        fig = go.Figure()
        
        materials = ['Poly', 'Nano']
        colors = ['blue', 'red']
        opacities = [0.7, 0.7]
        
        for idx, material in enumerate(materials):
            print(f"    • Processing {material} material for combined surface...")
            
            # Filter data for current material
            df_material = df[df['Material'] == material].copy()
            print(f"      {material} - Raw data: {len(df_material)} samples")
            
            # Clean material-specific data (same as in individual plots)
            df_clean = df_material.dropna(subset=feature_cols + [target_col])
            df_clean = df_clean[df_clean['Spall Strength (GPa)'] >= 2.0]
            df_clean = df_clean[df_clean['Strain Rate (s^-1)'] > 0]
            print(f"      {material} - After basic cleaning: {len(df_clean)} samples")
            
            # Apply regression-based outlier detection (same as in main BO)
            X_temp = df_clean[feature_cols].values
            y_temp = df_clean[target_col].values
            X_temp[:, 0] = np.log10(X_temp[:, 0])  # Apply log10 transformation
            
            # Fit linear regression model to capture the trend
            from sklearn.linear_model import LinearRegression
            regressor = LinearRegression()
            regressor.fit(X_temp, y_temp)
            
            # Predict spall strength using the regression model
            y_pred = regressor.predict(X_temp)
            
            # Calculate residuals (deviations from the trend)
            residuals = y_temp - y_pred
            
            # Calculate statistics of residuals
            residual_mean = np.mean(residuals)
            residual_std = np.std(residuals)
            
            # Define outlier thresholds based on residuals (2-sigma rule)
            residual_lower = residual_mean - 2 * residual_std
            residual_upper = residual_mean + 2 * residual_std
            
            # Identify outliers based on residual deviations
            target_outliers = (residuals < residual_lower) | (residuals > residual_upper)
            
            # Also check for feature outliers (points with extreme feature values)
            X_mean = np.mean(X_temp, axis=0)
            X_std = np.std(X_temp, axis=0)
            X_lower = X_mean - 2 * X_std
            X_upper = X_mean + 2 * X_std
            feature_outliers = np.any((X_temp < X_lower) | (X_temp > X_upper), axis=1)
            
            # Combine feature and target outliers
            all_outliers = feature_outliers | target_outliers
            
            # Remove outliers
            df_clean = df_clean[~all_outliers]
            print(f"      {material} - After outlier removal: {len(df_clean)} samples")
            
            if len(df_clean) < 5:
                print(f"⚠️  Insufficient {material} data for surface plot (need at least 5 samples)")
                continue
            
            # Extract features and target
            X = df_clean[feature_cols].values
            y = df_clean[target_col].values
            
            # Apply log10 transformation to strain rate
            X[:, 0] = np.log10(X[:, 0])
            
            # Remove any remaining invalid values
            valid_mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
            X = X[valid_mask]
            y = y[valid_mask]
            
            if len(X) < 5:
                print(f"⚠️  Insufficient {material} data after cleaning (need at least 5 samples)")
                continue
            
            # Define bounds for this material
            data_bounds = np.array([
                [X[:, 0].min(), X[:, 0].max()],
                [X[:, 1].min(), X[:, 1].max()]
            ])
            
            # Create prediction grid
            strain_rate_grid = np.linspace(data_bounds[0, 0], data_bounds[0, 1], 30)
            shock_stress_grid = np.linspace(data_bounds[1, 0], data_bounds[1, 1], 30)
            X1_grid, X2_grid = np.meshgrid(strain_rate_grid, shock_stress_grid)
            grid_points = np.column_stack([X1_grid.ravel(), X2_grid.ravel()])
            
            # Use material-specific enhanced BO ensemble for consistent predictions
            if material_enhanced_bo_models and material in material_enhanced_bo_models:
                # Use the material-specific enhanced BO model
                material_enhanced_bo = material_enhanced_bo_models[material]
                predictions = []
                for point in grid_points:
                    pred, _, _, _ = material_enhanced_bo.predict_ensemble_with_uncertainty([point])
                    predictions.append(pred[0])
                mean_pred_surface = np.array(predictions).reshape(X1_grid.shape)
            else:
                # If material-specific model not available, skip this material
                print(f"    ⚠️  Material-specific enhanced BO model not available for {material}, skipping surface generation")
                continue
            
            # Debug: Check if predictions are reasonable
            print(f"    {material} - Surface range: {mean_pred_surface.min():.3f} to {mean_pred_surface.max():.3f} GPa")
            print(f"    {material} - Data range: {y.min():.3f} to {y.max():.3f} GPa")
            
            # Convert strain rate grid back to actual values for plotting
            actual_sr_grid = 10**X1_grid
            
            # Add surface to the single plot
            fig.add_trace(
                go.Surface(
                    x=actual_sr_grid,
                    y=X2_grid,
                    z=mean_pred_surface,
                    colorscale='Viridis',
                    name=f'{material} Surface',
                    showscale=True,
                    colorbar=dict(title=f"{material} Spall Strength (GPa)", x=0.85 if idx == 1 else 0.15),
                    opacity=opacities[idx],
                    surfacecolor=mean_pred_surface,
                    colorbar_x=0.85 if idx == 1 else 0.15
                )
            )
            
            # Add training data points
            actual_strain_rates_data = 10**X[:, 0]
            fig.add_trace(
                go.Scatter3d(
                    x=actual_strain_rates_data,
                    y=X[:, 1],
                    z=y,
                    mode='markers',
                    marker=dict(size=6, color=colors[idx], symbol='circle'),
                    name=f'{material} Training Data',
                    showlegend=True
                )
            )
        
        # Load material-specific suggested experiments from saved CSV files
        material_suggestions = {}
        for material in materials:
            suggestions_file = os.path.join(plots_dir, f'{material.lower()}_enhanced_bo_suggestions_{timestamp}.csv')
            # Also try the correct path with the full timestamp
            if not os.path.exists(suggestions_file):
                # Try to find the file with the correct timestamp
                import glob
                pattern = os.path.join(plots_dir, f'{material.lower()}_enhanced_bo_suggestions_*.csv')
                matching_files = glob.glob(pattern)
                if matching_files:
                    suggestions_file = matching_files[-1]  # Use the most recent file
            if os.path.exists(suggestions_file):
                try:
                    material_suggestions[material] = pd.read_csv(suggestions_file)
                    print(f"    • Loaded {len(material_suggestions[material])} {material} suggested experiments")
                except Exception as e:
                    print(f"    ⚠️  Could not load {material} suggestions: {e}")
                    material_suggestions[material] = None
            else:
                print(f"    ⚠️  {material} suggestions file not found: {suggestions_file}")
                material_suggestions[material] = None
        
        # Add material-specific suggested experiments
        for idx, material in enumerate(materials):
            if material_suggestions[material] is not None:
                # Extract suggested experiments for this material
                material_suggestions_df = material_suggestions[material]
                if 'Strain Rate (s^-1)' in material_suggestions_df.columns and 'shock stress (GPa)' in material_suggestions_df.columns:
                    suggested_sr = material_suggestions_df['Strain Rate (s^-1)'].values
                    suggested_stress = material_suggestions_df['shock stress (GPa)'].values
                    
                    # Convert strain rate to log10 for prediction
                    suggested_sr_log = np.log10(suggested_sr)
                    suggested_points = np.column_stack([suggested_sr_log, suggested_stress])
                    
                    # Predict spall strength for suggested experiments using the material-specific GP
                    suggested_spall = []
                    for point in suggested_points:
                        # Use the GP fitted for this material's surface
                        X_temp = df_clean[feature_cols].values
                        y_temp = df_clean[target_col].values
                        X_temp[:, 0] = np.log10(X_temp[:, 0])
                        
                        # Fit GP for this material
                        kernel = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-10, 1e-1))
                        gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, random_state=42, normalize_y=True)
                        gp.fit(X_temp, y_temp)
                        
                        # Predict
                        pred, _ = gp.predict([point], return_std=True)
                        suggested_spall.append(pred[0])
                    
                    # Add material-specific suggested experiments
                    fig.add_trace(
                        go.Scatter3d(
                            x=suggested_sr,
                            y=suggested_stress,
                            z=suggested_spall,
                            mode='markers',
                            marker=dict(size=10, color=colors[idx], symbol='diamond', 
                                       line=dict(color='black', width=2)),
                            name=f'{material} Suggested Experiments',
                            showlegend=True
                        )
                    )
        
        # Add combined suggested experiments (if available)
        if len(suggestions) > 0:
            suggested_sr_actual = 10**suggestions[:, 0]
            suggested_spall = [enhanced_bo.predict_ensemble_with_uncertainty([s])[0][0] for s in suggestions]
            fig.add_trace(
                go.Scatter3d(
                    x=suggested_sr_actual,
                    y=suggestions[:, 1],
                    z=suggested_spall,
                    mode='markers',
                    marker=dict(size=8, color='orange', symbol='cross', 
                               line=dict(color='black', width=1)),
                    name='Combined Suggested Experiments',
                    showlegend=True
                )
            )
        
        # Update layout
        fig.update_layout(
            title=dict(
                text='Combined Poly and Nano: 3D GP Surface Plot - Spall Strength Dependence<br><sub>Surfaces: Gaussian Process (GP) functions fitted to experimental data</sub>',
                x=0.5,
                font=dict(size=18)
            ),
            width=1200,
            height=800,
            font=dict(size=12),
            showlegend=True,
            scene=dict(
                xaxis_title='Strain Rate (s⁻¹)',
                yaxis_title='Shock Stress (GPa)',
                zaxis_title='Spall Strength (GPa)',
                xaxis=dict(type='log'),
                aspectmode='cube'
            )
        )
        
        # Save as HTML
        fig.write_html(os.path.join(plots_dir, f'combined_poly_nano_surface_{timestamp}.html'), 
                      include_plotlyjs=True)
        
        print("✅ Combined Poly and Nano surface plot generated successfully!")
        
        # Generate individual material surface plots
        generate_individual_material_surfaces(df, feature_cols, target_col, enhanced_bo, 
                                            X_combined, y_combined, suggestions, acq_values, 
                                            bounds, plots_dir, timestamp, material_enhanced_bo_models)
        
    except Exception as e:
        print(f"❌ Error generating combined material surfaces: {e}")
        logging.error(f"Error in combined material surface generation: {e}")

def generate_individual_material_surfaces(df, feature_cols, target_col, enhanced_bo, X_combined, y_combined, 
                                        suggestions, acq_values, bounds, plots_dir, timestamp, material_enhanced_bo_models=None):
    """Generate individual 3D surface plots and 2D plots for Poly and Nano materials"""
    try:
        import plotly.graph_objects as go
        
        print("  • Generating individual material surface plots and 2D plots...")
        
        materials = ['Poly', 'Nano']
        colors = ['blue', 'red']
        
        # Create subplots for 2D plots
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        
        # Create 2x2 subplot layout for individual material 2D plots
        fig_2d = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Poly: Spall Strength vs Strain Rate', 'Poly: Spall Strength vs Shock Stress',
                          'Nano: Spall Strength vs Strain Rate', 'Nano: Spall Strength vs Shock Stress'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        for idx, material in enumerate(materials):
            print(f"    • Generating {material} individual surface plot...")
            
            # Filter data for current material
            df_material = df[df['Material'] == material].copy()
            
            # Clean material-specific data
            df_clean = df_material.dropna(subset=feature_cols + [target_col])
            df_clean = df_clean[df_clean['Spall Strength (GPa)'] >= 2.0]
            df_clean = df_clean[df_clean['Strain Rate (s^-1)'] > 0]
            
            if len(df_clean) < 5:
                print(f"⚠️  Insufficient {material} data for individual surface plot (need at least 5 samples)")
                continue
            
            # Extract features and target
            X = df_clean[feature_cols].values
            y = df_clean[target_col].values
            
            # Apply log10 transformation to strain rate
            X[:, 0] = np.log10(X[:, 0])
            
            # Remove any remaining invalid values
            valid_mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
            X = X[valid_mask]
            y = y[valid_mask]
            
            if len(X) < 5:
                print(f"⚠️  Insufficient {material} data after cleaning (need at least 5 samples)")
                continue
            
            # Apply the same comprehensive outlier detection as in main BO
            # Fit linear regression model to capture the trend
            from sklearn.linear_model import LinearRegression
            regressor = LinearRegression()
            regressor.fit(X, y)
            
            # Predict spall strength using the regression model
            y_pred = regressor.predict(X)
            
            # Calculate residuals (deviations from the trend)
            residuals = y - y_pred
            
            # Calculate statistics of residuals
            residual_mean = np.mean(residuals)
            residual_std = np.std(residuals)
            
            # Define outlier thresholds based on residuals (2-sigma rule)
            residual_lower = residual_mean - 2 * residual_std
            residual_upper = residual_mean + 2 * residual_std
            
            # Identify outliers based on residual deviations
            target_outliers = (residuals < residual_lower) | (residuals > residual_upper)
            
            # Also check for feature outliers (points with extreme feature values)
            X_mean = np.mean(X, axis=0)
            X_std = np.std(X, axis=0)
            X_lower = X_mean - 2 * X_std
            X_upper = X_mean + 2 * X_std
            feature_outliers = np.any((X < X_lower) | (X > X_upper), axis=1)
            
            # Check for data range-based outliers (isolated points in feature space)
            from sklearn.neighbors import NearestNeighbors
            
            # Get the global variable, default to conservative if not found
            try:
                global_domain_outlier_choice = globals()['global_domain_outlier_choice']
            except KeyError:
                global_domain_outlier_choice = 1  # Default to conservative
            
            # Use k-nearest neighbors to find isolated points
            if global_domain_outlier_choice in [1, 2, 3]:  # Conservative, Moderate, Aggressive
                n_neighbors = min(5, len(X) - 1)
            else:  # Very Aggressive or Custom
                n_neighbors = min(3, len(X) - 1)
            
            nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='auto').fit(X)
            distances, indices = nbrs.kneighbors(X)
            
            # Calculate average distance to k nearest neighbors for each point
            avg_distances = np.mean(distances, axis=1)
            
            # Find points with unusually large average distances (isolated points)
            distance_mean = np.mean(avg_distances)
            distance_std = np.std(avg_distances)
            
            # Set threshold based on user choice (same as in main BO)
            if global_domain_outlier_choice == 1:  # Conservative
                distance_threshold = distance_mean + 2 * distance_std
            elif global_domain_outlier_choice == 2:  # Moderate
                distance_threshold = distance_mean + 1.5 * distance_std
            elif global_domain_outlier_choice == 3:  # Aggressive
                distance_threshold = distance_mean + 1.0 * distance_std
            elif global_domain_outlier_choice == 4:  # Very Aggressive
                distance_threshold = np.percentile(avg_distances, 85)
            else:  # Custom or fallback
                distance_threshold = distance_mean + 1.5 * distance_std
            
            # Points with average distance > threshold are considered isolated
            range_outliers = avg_distances > distance_threshold
            
            # Combine all types of outliers
            all_outliers = feature_outliers | target_outliers | range_outliers
            
            # Remove outliers
            X_clean = X[~all_outliers]
            y_clean = y[~all_outliers]
            
            # Update X and y with cleaned data
            X = X_clean
            y = y_clean
            
            if len(X) < 5:
                print(f"⚠️  Insufficient {material} data after outlier removal (need at least 5 samples)")
                continue
            
            # Create a new figure for this material
            fig = go.Figure()
            
            # Define bounds for this material
            data_bounds = np.array([
                [X[:, 0].min(), X[:, 0].max()],
                [X[:, 1].min(), X[:, 1].max()]
            ])
            
            # Create prediction grid
            strain_rate_grid = np.linspace(data_bounds[0, 0], data_bounds[0, 1], 30)
            shock_stress_grid = np.linspace(data_bounds[1, 0], data_bounds[1, 1], 30)
            X1_grid, X2_grid = np.meshgrid(strain_rate_grid, shock_stress_grid)
            grid_points = np.column_stack([X1_grid.ravel(), X2_grid.ravel()])
            
            # Fit a robust GP for surface generation
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import RBF, WhiteKernel
            
            kernel = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-10, 1e-1))
            gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, random_state=42, normalize_y=True)
            gp.fit(X, y)
            
            # Get predictions for the grid
            mean_pred_grid, std_pred_grid = gp.predict(grid_points, return_std=True)
            mean_pred_surface = mean_pred_grid.reshape(X1_grid.shape)
            
            # Debug: Check if predictions are reasonable
            print(f"      {material} - Surface range: {mean_pred_surface.min():.3f} to {mean_pred_surface.max():.3f} GPa")
            print(f"      {material} - Data range: {y.min():.3f} to {y.max():.3f} GPa")
            
            # Convert strain rate grid back to actual values for plotting
            actual_sr_grid = 10**X1_grid
            
            # Add surface to the plot
            fig.add_trace(
                go.Surface(
                    x=actual_sr_grid,
                    y=X2_grid,
                    z=mean_pred_surface,
                    colorscale='Viridis',
                    name=f'{material} Surface',
                    showscale=True,
                    colorbar=dict(title=f"{material} Spall Strength (GPa)"),
                    opacity=0.8,
                    surfacecolor=mean_pred_surface
                )
            )
            
            # Add training data points
            actual_strain_rates_data = 10**X[:, 0]
            fig.add_trace(
                go.Scatter3d(
                    x=actual_strain_rates_data,
                    y=X[:, 1],
                    z=y,
                    mode='markers',
                    marker=dict(size=8, color=colors[idx], symbol='circle'),
                    name=f'{material} Training Data',
                    showlegend=True
                )
            )
            
            # Add 2D plots for this material
            # Strain Rate vs Spall Strength
            fig_2d.add_trace(
                go.Scatter(
                    x=actual_strain_rates_data,
                    y=y,
                    mode='markers',
                    marker=dict(size=8, color=colors[idx], symbol='circle'),
                    name=f'{material} Training Data',
                    showlegend=False
                ),
                row=idx+1, col=1
            )
            
            # Shock Stress vs Spall Strength
            fig_2d.add_trace(
                go.Scatter(
                    x=X[:, 1],
                    y=y,
                    mode='markers',
                    marker=dict(size=8, color=colors[idx], symbol='circle'),
                    name=f'{material} Training Data',
                    showlegend=False
                ),
                row=idx+1, col=2
            )
            
            # Add suggested experiments for this material (filter from combined suggestions)
            # Find suggestions that are within this material's bounds
            material_bounds = np.array([
                [X[:, 0].min() - 0.1, X[:, 0].max() + 0.1],  # Strain rate bounds with margin
                [X[:, 1].min() - 0.5, X[:, 1].max() + 0.5]   # Shock stress bounds with margin
            ])
            
            material_suggestions_mask = (
                (suggestions[:, 0] >= material_bounds[0, 0]) & 
                (suggestions[:, 0] <= material_bounds[0, 1]) &
                (suggestions[:, 1] >= material_bounds[1, 0]) & 
                (suggestions[:, 1] <= material_bounds[1, 1])
            )
            
            if np.any(material_suggestions_mask):
                material_suggestions = suggestions[material_suggestions_mask]
                suggested_sr_actual = 10**material_suggestions[:, 0]
                suggested_spall = [enhanced_bo.predict_ensemble_with_uncertainty([s])[0][0] for s in material_suggestions]
                
                fig.add_trace(
                    go.Scatter3d(
                        x=suggested_sr_actual,
                        y=material_suggestions[:, 1],
                        z=suggested_spall,
                        mode='markers',
                        marker=dict(size=12, color='lime', symbol='diamond', 
                                   line=dict(color='black', width=2)),
                        name=f'{material} Suggested Experiments',
                        showlegend=True
                    )
                )
            
            # Update layout
            fig.update_layout(
                title=dict(
                    text=f'{material} Material: 3D Surface Plot - Spall Strength Dependence',
                    x=0.5,
                    font=dict(size=18)
                ),
                width=1000,
                height=700,
                font=dict(size=12),
                showlegend=True,
                scene=dict(
                    xaxis_title='Strain Rate (s⁻¹)',
                    yaxis_title='Shock Stress (GPa)',
                    zaxis_title='Spall Strength (GPa)',
                    xaxis=dict(type='log'),
                    aspectmode='cube'
                )
            )
            
            # Add suggested experiments to 2D plots for this material
            if np.any(material_suggestions_mask):
                material_suggestions = suggestions[material_suggestions_mask]
                suggested_sr_actual = 10**material_suggestions[:, 0]
                suggested_spall = [enhanced_bo.predict_ensemble_with_uncertainty([s])[0][0] for s in material_suggestions]
                
                # Add to strain rate plot
                fig_2d.add_trace(
                    go.Scatter(
                        x=suggested_sr_actual,
                        y=suggested_spall,
                        mode='markers',
                        marker=dict(size=12, color='lime', symbol='diamond', 
                                   line=dict(color='black', width=2)),
                        name=f'{material} Suggested Experiments',
                        showlegend=False
                    ),
                    row=idx+1, col=1
                )
                
                # Add to shock stress plot
                fig_2d.add_trace(
                    go.Scatter(
                        x=material_suggestions[:, 1],
                        y=suggested_spall,
                        mode='markers',
                        marker=dict(size=12, color='lime', symbol='diamond', 
                                   line=dict(color='black', width=2)),
                        name=f'{material} Suggested Experiments',
                        showlegend=False
                    ),
                    row=idx+1, col=2
                )
            
            # Save 3D surface plot as HTML
            fig.write_html(os.path.join(plots_dir, f'{material.lower()}_individual_surface_{timestamp}.html'), 
                          include_plotlyjs=True)
            
            print(f"    ✅ {material} individual surface plot generated successfully!")
        
        # Update 2D plot layout
        fig_2d.update_layout(
            title=dict(
                text='Individual Material 2D Plots: Spall Strength Analysis',
                x=0.5,
                font=dict(size=18)
            ),
            width=1400,
            height=1000,
            font=dict(size=12),
            showlegend=True
        )
        
        # Update x-axis for strain rate plots (log scale)
        fig_2d.update_xaxes(type="log", row=1, col=1)
        fig_2d.update_xaxes(type="log", row=2, col=1)
        
        # Update axis labels
        fig_2d.update_xaxes(title_text="Strain Rate (s⁻¹)", row=1, col=1)
        fig_2d.update_yaxes(title_text="Spall Strength (GPa)", row=1, col=1)
        fig_2d.update_xaxes(title_text="Shock Stress (GPa)", row=1, col=2)
        fig_2d.update_yaxes(title_text="Spall Strength (GPa)", row=1, col=2)
        fig_2d.update_xaxes(title_text="Strain Rate (s⁻¹)", row=2, col=1)
        fig_2d.update_yaxes(title_text="Spall Strength (GPa)", row=2, col=1)
        fig_2d.update_xaxes(title_text="Shock Stress (GPa)", row=2, col=2)
        fig_2d.update_yaxes(title_text="Spall Strength (GPa)", row=2, col=2)
        
        # Save 2D plots as HTML
        fig_2d.write_html(os.path.join(plots_dir, f'individual_material_2d_plots_{timestamp}.html'), 
                         include_plotlyjs=True)
        
        print("✅ All individual material surface plots and 2D plots generated successfully!")
        
        # Generate individual PNG plots with GP trends, uncertainty bands, and predictions
        generate_individual_material_png_plots(df, feature_cols, target_col, enhanced_bo, 
                                             X_combined, y_combined, suggestions, acq_values, 
                                             bounds, plots_dir, timestamp, material_enhanced_bo_models)
        
    except Exception as e:
        print(f"❌ Error generating individual material surfaces: {e}")
        logging.error(f"Error in individual material surface generation: {e}")

def generate_individual_material_png_plots(df, feature_cols, target_col, enhanced_bo, X_combined, y_combined, 
                                         suggestions, acq_values, bounds, plots_dir, timestamp, material_enhanced_bo_models=None):
    """Generate individual PNG plots for Poly and Nano materials with GP trends, uncertainty bands, and predictions"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from matplotlib.patches import Rectangle
        
        print("  • Generating individual material PNG plots with GP trends and uncertainty bands...")
        print("    DEBUG: PNG function called successfully")
        
        materials = ['Poly', 'Nano']
        colors = ['blue', 'red']
        
        for idx, material in enumerate(materials):
            print(f"    • Generating {material} individual PNG plots...")
            print(f"    DEBUG: Processing {material} material")
            
            # Use cleaned data from material-specific BO model if available
            if material_enhanced_bo_models and material in material_enhanced_bo_models:
                # Get cleaned training data from the BO model
                enhanced_bo_model = material_enhanced_bo_models[material]
                if enhanced_bo_model.X_train is not None and enhanced_bo_model.y_train is not None:
                    X = enhanced_bo_model.X_train
                    y = enhanced_bo_model.y_train
                    print(f"      DEBUG: Using cleaned data from {material} BO model: {len(X)} samples")
                    print(f"      DEBUG: {material} strain rate range: {10**X[:, 0].min():.0f} - {10**X[:, 0].max():.0f}")
                else:
                    print(f"      DEBUG: {material} BO model has no training data, using original data")
                    # Fallback to original data processing
                    df_material = df[df['Material'] == material].copy()
                    df_clean = df_material.dropna(subset=feature_cols + [target_col])
                    df_clean = df_clean[df_clean['Spall Strength (GPa)'] >= 2.0]
                    df_clean = df_clean[df_clean['Strain Rate (s^-1)'] > 0]
                    
                    if len(df_clean) < 5:
                        print(f"⚠️  Insufficient {material} data for PNG plots (need at least 5 samples)")
                        continue
                    
                    X = df_clean[feature_cols].values
                    y = df_clean[target_col].values
                    X[:, 0] = np.log10(X[:, 0])
                    
                    valid_mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
                    X = X[valid_mask]
                    y = y[valid_mask]
                    
                    if len(X) < 5:
                        print(f"⚠️  Insufficient {material} data after cleaning (need at least 5 samples)")
                        continue
            else:
                print(f"      DEBUG: No {material} BO model available, using original data")
                # Fallback to original data processing
                df_material = df[df['Material'] == material].copy()
                df_clean = df_material.dropna(subset=feature_cols + [target_col])
                df_clean = df_clean[df_clean['Spall Strength (GPa)'] >= 2.0]
                df_clean = df_clean[df_clean['Strain Rate (s^-1)'] > 0]
                
                if len(df_clean) < 5:
                    print(f"⚠️  Insufficient {material} data for PNG plots (need at least 5 samples)")
                    continue
                
                X = df_clean[feature_cols].values
                y = df_clean[target_col].values
                X[:, 0] = np.log10(X[:, 0])
                
                valid_mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
                X = X[valid_mask]
                y = y[valid_mask]
                
                if len(X) < 5:
                    print(f"⚠️  Insufficient {material} data after cleaning (need at least 5 samples)")
                    continue
            
            # Data is already cleaned from the BO model, no need for additional outlier detection
            if len(X) < 5:
                print(f"⚠️  Insufficient {material} data (need at least 5 samples)")
                continue
            
            # Create figure with 2 subplots
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
            fig.suptitle(f'{material} Material: GP Predictions with Uncertainty Bands', fontsize=16, fontweight='bold')
            
            # Plot 1: Spall Strength vs Strain Rate
            actual_strain_rates = 10**X[:, 0]
            
            # Sort data for plotting
            sort_idx = np.argsort(actual_strain_rates)
            strain_rates_sorted = actual_strain_rates[sort_idx]
            spall_strengths_sorted = y[sort_idx]
            
            # Create prediction grid for strain rate
            strain_rate_min, strain_rate_max = strain_rates_sorted.min(), strain_rates_sorted.max()
            strain_rate_grid = np.logspace(np.log10(strain_rate_min * 0.8), np.log10(strain_rate_max * 1.2), 100)
            strain_rate_grid_log = np.log10(strain_rate_grid)
            
            # Use median shock stress for predictions
            median_shock_stress = np.median(X[:, 1])
            prediction_points = np.column_stack([strain_rate_grid_log, np.full_like(strain_rate_grid_log, median_shock_stress)])
            
            # Get GP predictions with uncertainty using material-specific model
            predictions = []
            uncertainties = []
            if material_enhanced_bo_models and material in material_enhanced_bo_models:
                material_enhanced_bo = material_enhanced_bo_models[material]
                for point in prediction_points:
                    pred, total_unc, epistemic_unc, aleatoric_unc = material_enhanced_bo.predict_ensemble_with_uncertainty([point])
                    predictions.append(pred[0])
                    uncertainties.append(total_unc[0])
            else:
                # Fallback to combined model
                for point in prediction_points:
                    pred, total_unc, epistemic_unc, aleatoric_unc = enhanced_bo.predict_ensemble_with_uncertainty([point])
                    predictions.append(pred[0])
                    uncertainties.append(total_unc[0])
            
            predictions = np.array(predictions)
            uncertainties = np.array(uncertainties)
            
            # Plot GP trend and uncertainty bands
            ax1.fill_between(strain_rate_grid, predictions - 2*uncertainties, predictions + 2*uncertainties, 
                           alpha=0.3, color=colors[idx], label='95% Confidence Interval')
            ax1.fill_between(strain_rate_grid, predictions - uncertainties, predictions + uncertainties, 
                           alpha=0.5, color=colors[idx], label='68% Confidence Interval')
            ax1.plot(strain_rate_grid, predictions, color=colors[idx], linewidth=2, label='GP Prediction')
            
            # Plot training data points
            ax1.scatter(actual_strain_rates, y, color=colors[idx], s=60, alpha=0.7, 
                       edgecolors='black', linewidth=1, label=f'{material} Training Data')
            
            # Add suggested experiments for this material
            material_bounds = np.array([
                [X[:, 0].min() - 0.1, X[:, 0].max() + 0.1],
                [X[:, 1].min() - 0.5, X[:, 1].max() + 0.5]
            ])
            
            material_suggestions_mask = (
                (suggestions[:, 0] >= material_bounds[0, 0]) & 
                (suggestions[:, 0] <= material_bounds[0, 1]) &
                (suggestions[:, 1] >= material_bounds[1, 0]) & 
                (suggestions[:, 1] <= material_bounds[1, 1])
            )
            
            if np.any(material_suggestions_mask):
                material_suggestions = suggestions[material_suggestions_mask]
                suggested_sr_actual = 10**material_suggestions[:, 0]
                # Use material-specific model for suggested experiments
                if material_enhanced_bo_models and material in material_enhanced_bo_models:
                    material_enhanced_bo = material_enhanced_bo_models[material]
                    suggested_spall = [material_enhanced_bo.predict_ensemble_with_uncertainty([s])[0][0] for s in material_suggestions]
                else:
                    suggested_spall = [enhanced_bo.predict_ensemble_with_uncertainty([s])[0][0] for s in material_suggestions]
                
                ax1.scatter(suggested_sr_actual, suggested_spall, color='lime', s=100, 
                           marker='D', edgecolors='black', linewidth=2, 
                           label=f'{material} Suggested Experiments')
            
            ax1.set_xscale('log')
            ax1.set_xlabel('Strain Rate (s⁻¹)', fontsize=12)
            ax1.set_ylabel('Spall Strength (GPa)', fontsize=12)
            ax1.set_title(f'{material}: Spall Strength vs Strain Rate', fontsize=14, fontweight='bold')
            ax1.legend(fontsize=10)
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Spall Strength vs Shock Stress
            shock_stresses = X[:, 1]
            
            # Sort data for plotting
            sort_idx = np.argsort(shock_stresses)
            shock_stresses_sorted = shock_stresses[sort_idx]
            spall_strengths_sorted = y[sort_idx]
            
            # Create prediction grid for shock stress
            shock_stress_min, shock_stress_max = shock_stresses_sorted.min(), shock_stresses_sorted.max()
            shock_stress_grid = np.linspace(shock_stress_min * 0.9, shock_stress_max * 1.1, 100)
            
            # Use median strain rate for predictions
            median_strain_rate_log = np.median(X[:, 0])
            prediction_points = np.column_stack([np.full_like(shock_stress_grid, median_strain_rate_log), shock_stress_grid])
            
            # Get GP predictions with uncertainty using material-specific model
            predictions = []
            uncertainties = []
            if material_enhanced_bo_models and material in material_enhanced_bo_models:
                material_enhanced_bo = material_enhanced_bo_models[material]
                for point in prediction_points:
                    pred, total_unc, epistemic_unc, aleatoric_unc = material_enhanced_bo.predict_ensemble_with_uncertainty([point])
                    predictions.append(pred[0])
                    uncertainties.append(total_unc[0])
            else:
                # Fallback to combined model
                for point in prediction_points:
                    pred, total_unc, epistemic_unc, aleatoric_unc = enhanced_bo.predict_ensemble_with_uncertainty([point])
                    predictions.append(pred[0])
                    uncertainties.append(total_unc[0])
            
            predictions = np.array(predictions)
            uncertainties = np.array(uncertainties)
            
            # Plot GP trend and uncertainty bands
            ax2.fill_between(shock_stress_grid, predictions - 2*uncertainties, predictions + 2*uncertainties, 
                           alpha=0.3, color=colors[idx], label='95% Confidence Interval')
            ax2.fill_between(shock_stress_grid, predictions - uncertainties, predictions + uncertainties, 
                           alpha=0.5, color=colors[idx], label='68% Confidence Interval')
            ax2.plot(shock_stress_grid, predictions, color=colors[idx], linewidth=2, label='GP Prediction')
            
            # Plot training data points
            ax2.scatter(shock_stresses, y, color=colors[idx], s=60, alpha=0.7, 
                       edgecolors='black', linewidth=1, label=f'{material} Training Data')
            
            # Add suggested experiments
            if np.any(material_suggestions_mask):
                material_suggestions = suggestions[material_suggestions_mask]
                # Use material-specific model for suggested experiments
                if material_enhanced_bo_models and material in material_enhanced_bo_models:
                    material_enhanced_bo = material_enhanced_bo_models[material]
                    suggested_spall = [material_enhanced_bo.predict_ensemble_with_uncertainty([s])[0][0] for s in material_suggestions]
                else:
                    suggested_spall = [enhanced_bo.predict_ensemble_with_uncertainty([s])[0][0] for s in material_suggestions]
                
                ax2.scatter(material_suggestions[:, 1], suggested_spall, color='lime', s=100, 
                           marker='D', edgecolors='black', linewidth=2, 
                           label=f'{material} Suggested Experiments')
            
            ax2.set_xlabel('Shock Stress (GPa)', fontsize=12)
            ax2.set_ylabel('Spall Strength (GPa)', fontsize=12)
            ax2.set_title(f'{material}: Spall Strength vs Shock Stress', fontsize=14, fontweight='bold')
            ax2.legend(fontsize=10)
            ax2.grid(True, alpha=0.3)
            
            # Adjust layout and save
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, f'{material.lower()}_individual_gp_predictions_{timestamp}.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"    ✅ {material} individual PNG plots generated successfully!")
        
        print("✅ All individual material PNG plots generated successfully!")
        
    except Exception as e:
        print(f"❌ Error generating individual material PNG plots: {e}")
        logging.error(f"Error in individual material PNG plot generation: {e}")

def generate_separate_material_surfaces(df, feature_cols, target_col, plots_dir, timestamp):
    """Generate separate 3D surface plots for Poly and Nano materials for comparison"""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        
        print("  • Generating separate Poly and Nano 3D surface plots...")
        
        # Create subplot with 1 row and 2 columns
        fig = make_subplots(
            rows=1, cols=2,
            specs=[[{'type': 'surface'}, {'type': 'surface'}]],
            subplot_titles=('Poly Material Surface', 'Nano Material Surface'),
            horizontal_spacing=0.1
        )
        
        materials = ['Poly', 'Nano']
        colors = ['blue', 'red']
        
        for idx, material in enumerate(materials):
            # Filter data for current material
            df_material = df[df['Material'] == material].copy()
            
            # Clean material-specific data
            df_clean = df_material.dropna(subset=feature_cols + [target_col])
            df_clean = df_clean[df_clean['Spall Strength (GPa)'] >= 2.0]
            df_clean = df_clean[df_clean['Strain Rate (s^-1)'] > 0]
            
            if len(df_clean) < 5:
                print(f"⚠️  Insufficient {material} data for surface plot (need at least 5 samples)")
                continue
            
            # Extract features and target
            X = df_clean[feature_cols].values
            y = df_clean[target_col].values
            
            # Apply log10 transformation to strain rate
            X[:, 0] = np.log10(X[:, 0])
            
            # Remove any remaining invalid values
            valid_mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
            X = X[valid_mask]
            y = y[valid_mask]
            
            if len(X) < 5:
                print(f"⚠️  Insufficient {material} data after cleaning (need at least 5 samples)")
                continue
            
            # Define bounds for this material
            data_bounds = np.array([
                [X[:, 0].min(), X[:, 0].max()],
                [X[:, 1].min(), X[:, 1].max()]
            ])
            
            # Create prediction grid
            strain_rate_grid = np.linspace(data_bounds[0, 0], data_bounds[0, 1], 30)
            shock_stress_grid = np.linspace(data_bounds[1, 0], data_bounds[1, 1], 30)
            X1_grid, X2_grid = np.meshgrid(strain_rate_grid, shock_stress_grid)
            grid_points = np.column_stack([X1_grid.ravel(), X2_grid.ravel()])
            
            # Fit a simple GP for surface generation
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import RBF, WhiteKernel
            
            kernel = RBF(length_scale=1.0) + WhiteKernel(noise_level=1e-6)
            gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, random_state=42)
            gp.fit(X, y)
            
            # Get predictions for the grid
            mean_pred_grid, std_pred_grid = gp.predict(grid_points, return_std=True)
            mean_pred_surface = mean_pred_grid.reshape(X1_grid.shape)
            
            # Convert strain rate grid back to actual values for plotting
            actual_sr_grid = 10**X1_grid
            
            # Add surface to subplot
            fig.add_trace(
                go.Surface(
                    x=actual_sr_grid,
                    y=X2_grid,
                    z=mean_pred_surface,
                    colorscale='Viridis',
                    name=f'{material} Surface',
                    showscale=True,
                    colorbar=dict(title=f"{material} Spall Strength (GPa)", x=0.85 if idx == 1 else 0.15),
                    opacity=0.8
                ),
                row=1, col=idx+1
            )
            
            # Add training data points
            actual_strain_rates_data = 10**X[:, 0]
            fig.add_trace(
                go.Scatter3d(
                    x=actual_strain_rates_data,
                    y=X[:, 1],
                    z=y,
                    mode='markers',
                    marker=dict(size=6, color=colors[idx], symbol='circle'),
                    name=f'{material} Training Data',
                    showlegend=False
                ),
                row=1, col=idx+1
            )
        
        # Update layout
        fig.update_layout(
            title=dict(
                text='Poly vs Nano: 3D Surface Comparison - Spall Strength Dependence',
                x=0.5,
                font=dict(size=18)
            ),
            width=1600,
            height=800,
            font=dict(size=12),
            showlegend=True
        )
        
        # Update scene properties for both subplots
        for i in range(1, 3):
            fig.update_scenes(
                {
                    'xaxis_title': 'Strain Rate (s⁻¹)',
                    'yaxis_title': 'Shock Stress (GPa)',
                    'zaxis_title': 'Spall Strength (GPa)',
                    'xaxis': {'type': 'log'},
                    'aspectmode': 'cube'
                },
                row=1, col=i
            )
        
        # Save as HTML
        fig.write_html(os.path.join(plots_dir, f'poly_vs_nano_surface_comparison_{timestamp}.html'), 
                      include_plotlyjs=True)
        
        print("✅ Separate Poly and Nano surface plots generated successfully!")
        
    except Exception as e:
        print(f"❌ Error generating separate material surfaces: {e}")
        logging.error(f"Error in separate material surface generation: {e}")
        
        # Define experimental bounds with some expansion for exploration
        data_bounds = np.array([
            [X[:, 0].min(), X[:, 0].max()],  # log10(Strain Rate) bounds
            [X[:, 1].min(), X[:, 1].max()]   # Hugoniot Stress bounds  
        ])
        
        # Expand bounds slightly for exploration (5% on each side)
        range_expansion = 0.05
        expanded_bounds = np.array([
            [data_bounds[0, 0] - range_expansion * (data_bounds[0, 1] - data_bounds[0, 0]),
             data_bounds[0, 1] + range_expansion * (data_bounds[0, 1] - data_bounds[0, 0])],
            [data_bounds[1, 0] - range_expansion * (data_bounds[1, 1] - data_bounds[1, 0]),
             data_bounds[1, 1] + range_expansion * (data_bounds[1, 1] - data_bounds[1, 0])]
        ])
        
        # Apply physics-based bounds
        physics_bounds = np.array([
            [5.5, 6.8],   # log10(Strain Rate): reasonable experimental range
            [5.0, 60.0]   # Shock Stress: feasible equipment range
        ])
        
        # Use intersection of expanded bounds and physics bounds
        final_bounds = np.array([
            [max(expanded_bounds[0, 0], physics_bounds[0, 0]),
             min(expanded_bounds[0, 1], physics_bounds[0, 1])],
            [max(expanded_bounds[1, 0], physics_bounds[1, 0]),
             min(expanded_bounds[1, 1], physics_bounds[1, 1])]
        ])
        
        logging.info(f"Experimental bounds (with physics constraints):")
        logging.info(f"  log10(Strain Rate): [{final_bounds[0, 0]:.3f}, {final_bounds[0, 1]:.3f}]")
        logging.info(f"  Shock Stress: [{final_bounds[1, 0]:.1f}, {final_bounds[1, 1]:.1f}] GPa")
        
        # Ask user for number of experiment suggestions
        max_batch = enhanced_bo_combined.batch_size
        try:
            n_suggestions_input = input(f"\nNumber of experiment suggestions (1-{max_batch}, default={max_batch}): ").strip()
        except EOFError:
            n_suggestions_input = str(max_batch)
            print(f"Using default: {max_batch} suggestions")
        try:
            n_suggestions = int(n_suggestions_input) if n_suggestions_input else max_batch
            n_suggestions = max(1, min(n_suggestions, max_batch))
        except ValueError:
            n_suggestions = max_batch
        
        # Generate batch experiment suggestions
        print(f"\n🎯 Generating {n_suggestions} experiment suggestions using enhanced BO...")
        print("• Evaluating 2000 candidate experiments...")
        print("• Applying physics constraints...")
        print("• Calculating ensemble acquisition functions...")
        print("• Selecting diverse batch of experiments...")
        
        suggestions, acq_values = enhanced_bo_combined.suggest_batch_experiments(
            bounds=final_bounds,
            n_suggestions=n_suggestions
        )
        
        # Display enhanced suggestions
        print(f"\n📋 ENHANCED BO RECOMMENDED EXPERIMENTS:")
        print("=" * 60)
        
        for i, (suggestion, acq_val) in enumerate(zip(suggestions, acq_values)):
            strain_rate_actual = 10**suggestion[0]  # Convert back from log10
            shock_stress = suggestion[1]
            
            print(f"Experiment {i+1}:")
            print(f"  • Strain Rate: {strain_rate_actual:.2e} s⁻¹ (log10 = {suggestion[0]:.3f})")
            print(f"  • Shock Stress: {shock_stress:.1f} GPa")
            print(f"  • Ensemble Acquisition: {acq_val:.4f}")
            
            # Get enhanced prediction with uncertainty decomposition
            mean_pred, total_unc, epistemic_unc, aleatoric_unc = enhanced_bo_combined.predict_ensemble_with_uncertainty([suggestion])
            
            print(f"  • Predicted Spall Strength: {mean_pred[0]:.2f} ± {1.96*total_unc[0]:.2f} GPa (95% CI)")
            print(f"  • Uncertainty breakdown:")
            print(f"    - Total: ±{total_unc[0]:.3f} GPa")
            print(f"    - Epistemic (model): ±{epistemic_unc[0]:.3f} GPa")
            print(f"    - Aleatoric (noise): ±{aleatoric_unc[0]:.3f} GPa")
            print()
        
        # Create Enhanced BO results directory
        bo_plots_dir = os.path.join(plots_dir, 'enhanced_bayesian_optimization')
        if not os.path.exists(bo_plots_dir):
            os.makedirs(bo_plots_dir)
        
        # Now run combined analysis for comparison
        print("\n" + "="*20 + " COMBINED MATERIAL ANALYSIS " + "="*20)
        
        # Combine all data for comparison
        df_combined = df[df['Material'].isin(['Poly', 'Nano'])].copy()
        df_clean_combined = df_combined.dropna(subset=feature_cols + [target_col])
        df_clean_combined = df_clean_combined[df_clean_combined['Spall Strength (GPa)'] >= 2.0]
        df_clean_combined = df_clean_combined[df_clean_combined['Strain Rate (s^-1)'] > 0]
        
        if len(df_clean_combined) >= 10:
            # Extract features and target for combined analysis
            X_combined = df_clean_combined[feature_cols].values
            y_combined = df_clean_combined[target_col].values
            
            # Apply log10 transformation to strain rate
            X_combined[:, 0] = np.log10(X_combined[:, 0])
            
            # Remove any remaining invalid values
            valid_mask = np.isfinite(X_combined).all(axis=1) & np.isfinite(y_combined)
            X_combined = X_combined[valid_mask]
            y_combined = y_combined[valid_mask]
            
            # Apply 3-sigma outlier detection and removal for combined data
            print(f"🔍 Combined - Applying 3-sigma outlier detection...")
            
            # Calculate statistics for each feature and target
            X_combined_mean = np.mean(X_combined, axis=0)
            X_combined_std = np.std(X_combined, axis=0)
            y_combined_mean = np.mean(y_combined)
            y_combined_std = np.std(y_combined)
            
            # Define outlier thresholds (3-sigma rule)
            X_combined_lower = X_combined_mean - 3 * X_combined_std
            X_combined_upper = X_combined_mean + 3 * X_combined_std
            y_combined_lower = y_combined_mean - 3 * y_combined_std
            y_combined_upper = y_combined_mean + 3 * y_combined_std
            
            # Identify outliers
            feature_outliers_combined = np.any((X_combined < X_combined_lower) | (X_combined > X_combined_upper), axis=1)
            target_outliers_combined = (y_combined < y_combined_lower) | (y_combined > y_combined_upper)
            all_outliers_combined = feature_outliers_combined | target_outliers_combined
            
            # Count outliers
            n_outliers_combined = np.sum(all_outliers_combined)
            n_total_combined = len(X_combined)
            
            print(f"📊 Combined - Outlier Analysis:")
            print(f"  • Total samples: {n_total_combined}")
            print(f"  • Outliers detected: {n_outliers_combined} ({100*n_outliers_combined/n_total_combined:.1f}%)")
            print(f"  • Feature outliers: {np.sum(feature_outliers_combined)}")
            print(f"  • Target outliers: {np.sum(target_outliers_combined)}")
            
            # Show outlier details
            if n_outliers_combined > 0:
                outlier_indices_combined = np.where(all_outliers_combined)[0]
                print(f"  • Outlier indices: {outlier_indices_combined}")
                print(f"  • Outlier spall strengths: {y_combined[outlier_indices_combined]}")
                print(f"  • Outlier strain rates: {10**X_combined[outlier_indices_combined, 0]}")
                print(f"  • Outlier shock stresses: {X_combined[outlier_indices_combined, 1]}")
            
            # Remove outliers
            X_combined_clean = X_combined[~all_outliers_combined]
            y_combined_clean = y_combined[~all_outliers_combined]
            
            # Update X_combined and y_combined with cleaned data
            X_combined = X_combined_clean
            y_combined = y_combined_clean
            
            print(f"✅ Combined - Outlier removal complete!")
            print(f"  • Cleaned dataset: {len(X_combined)} samples")
            print(f"  • Removed {n_outliers_combined} outliers")
            
            print(f"📊 Combined Dataset: {len(X_combined)} samples")
            print(f"🎯 Combined Spall Strength Range: {y_combined.min():.2f} - {y_combined.max():.2f} GPa")
            
            # Initialize Enhanced BO for combined data
            enhanced_bo_combined = EnhancedBayesianOptimization(
                acquisition_functions=['ei', 'ucb', 'pi'],
                batch_size=5,
                constraint_handling=True,
                physics_informed=True,
                adaptive_exploration=True,
                random_state=42
            )
            
            print("🔧 Initializing Enhanced BO for Combined Data...")
            enhanced_bo_combined.fit(X_combined, y_combined, feature_names, target_col)
            
            # Define bounds for combined analysis
            data_bounds_combined = np.array([
                [X_combined[:, 0].min(), X_combined[:, 0].max()],
                [X_combined[:, 1].min(), X_combined[:, 1].max()]
            ])
            
            range_expansion = 0.05
            expanded_bounds_combined = np.array([
                [data_bounds_combined[0, 0] - range_expansion * (data_bounds_combined[0, 1] - data_bounds_combined[0, 0]),
                 data_bounds_combined[0, 1] + range_expansion * (data_bounds_combined[0, 1] - data_bounds_combined[0, 0])],
                [data_bounds_combined[1, 0] - range_expansion * (data_bounds_combined[1, 1] - data_bounds_combined[1, 0]),
                 data_bounds_combined[1, 1] + range_expansion * (data_bounds_combined[1, 1] - data_bounds_combined[1, 0])]
            ])
            
            physics_bounds = np.array([
                [5.5, 6.8],
                [5.0, 60.0]
            ])
            
            final_bounds_combined = np.array([
                [max(expanded_bounds_combined[0, 0], physics_bounds[0, 0]),
                 min(expanded_bounds_combined[0, 1], physics_bounds[0, 1])],
                [max(expanded_bounds_combined[1, 0], physics_bounds[1, 0]),
                 min(expanded_bounds_combined[1, 1], physics_bounds[1, 1])]
            ])
            
            # Generate suggestions for combined data
            suggestions_combined, acq_values_combined = enhanced_bo_combined.suggest_batch_experiments(
                bounds=final_bounds_combined,
                n_suggestions=3
            )
            
            # Display combined suggestions
            print(f"\n📋 COMBINED - ENHANCED BO RECOMMENDED EXPERIMENTS:")
            print("=" * 60)
            
            for i, (suggestion, acq_val) in enumerate(zip(suggestions_combined, acq_values_combined)):
                strain_rate_actual = 10**suggestion[0]
                shock_stress = suggestion[1]
                
                print(f"Experiment {i+1}:")
                print(f"  • Strain Rate: {strain_rate_actual:.2e} s⁻¹ (log10 = {suggestion[0]:.3f})")
                print(f"  • Shock Stress: {shock_stress:.1f} GPa")
                print(f"  • Ensemble Acquisition: {acq_val:.4f}")
                
                mean_pred, total_unc, epistemic_unc, aleatoric_unc = enhanced_bo_combined.predict_ensemble_with_uncertainty([suggestion])
                
                print(f"  • Predicted Spall Strength: {mean_pred[0]:.2f} ± {1.96*total_unc[0]:.2f} GPa (95% CI)")
                print(f"  • Uncertainty breakdown:")
                print(f"    - Total: ±{total_unc[0]:.3f} GPa")
                print(f"    - Epistemic (model): ±{epistemic_unc[0]:.3f} GPa")
                print(f"    - Aleatoric (noise): ±{aleatoric_unc[0]:.3f} GPa")
                print()
            
            # Save combined results
            suggestions_df_combined = pd.DataFrame({
                'Material': ['Combined'] * len(suggestions_combined),
                'Experiment_ID': [f'Combined_EXP_{i+1:03d}' for i in range(len(suggestions_combined))],
                'log10_Strain_Rate': suggestions_combined[:, 0],
                'Strain_Rate_s-1': [10**x for x in suggestions_combined[:, 0]],
                'Shock_Stress_GPa': suggestions_combined[:, 1],
                'Ensemble_Acquisition': acq_values_combined,
                'Predicted_Spall_Strength_GPa': [enhanced_bo_combined.predict_ensemble_with_uncertainty([s])[0][0] for s in suggestions_combined],
                'Total_Uncertainty_GPa': [enhanced_bo_combined.predict_ensemble_with_uncertainty([s])[1][0] for s in suggestions_combined],
                'Epistemic_Uncertainty_GPa': [enhanced_bo_combined.predict_ensemble_with_uncertainty([s])[2][0] for s in suggestions_combined],
                'Aleatoric_Uncertainty_GPa': [enhanced_bo_combined.predict_ensemble_with_uncertainty([s])[3][0] for s in suggestions_combined]
            })
            
            suggestions_file_combined = os.path.join(bo_plots_dir, f'combined_enhanced_bo_suggestions_{timestamp}.csv')
            suggestions_df_combined.to_csv(suggestions_file_combined, index=False)
            logging.info(f"Saved combined experiment suggestions to: {suggestions_file_combined}")
            
            # Generate combined plots with separate Poly and Nano surfaces
            print("📊 Generating Combined Enhanced BO visualizations with separate material surfaces...")
            try:
                # Generate separate Poly and Nano surfaces for comparison
                generate_individual_material_surfaces(df, feature_cols, target_col, enhanced_bo_combined, 
                                                    X_combined, y_combined, suggestions_combined, acq_values_combined,
                                                    final_bounds_combined, bo_plots_dir, timestamp, material_enhanced_bo_models)
                
                print("✅ Combined Enhanced BO plots with separate material surfaces generated successfully!")
            except Exception as e:
                print(f"⚠️  Combined plotting error: {e}")
                logging.warning(f"Combined Enhanced BO plotting failed: {e}")
            
            print(f"✅ Combined Enhanced BO analysis complete!")
            print(f"📊 Combined GP Ensemble R² score: {enhanced_bo_combined.evaluate_ensemble():.4f}")
            print(f"🔧 Combined GP ensemble: {len(enhanced_bo_combined.gp_ensemble)} models")
            print(f"📈 Combined Training samples: {len(X_combined)}")
            print(f"🎯 Combined Generated {len(suggestions_combined)} diverse experiment suggestions")
            print(f"🔍 Combined Outliers removed: {n_outliers_combined} ({100*n_outliers_combined/n_total_combined:.1f}%)")
        else:
            print("⚠️  Insufficient combined data for analysis (need at least 10 samples)")
        

        
    except Exception as e:
        logging.error(f"Error in Enhanced Bayesian Optimization: {str(e)}")
        import traceback
        logging.error(f"Full error traceback:\n{traceback.format_exc()}")
        print(f"❌ Error in Enhanced Bayesian Optimization: {str(e)}")

# --- Main Execution ---
def main():
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description='Copper spall GPR and Bayesian optimization')
    parser.add_argument('--data', type=Path, default=project_dir / 'data/copper_spall_aug2025.csv')
    parser.add_argument('--output-dir', type=Path, default=project_dir / 'runs/spall')
    parser.add_argument('--choice', choices=[str(i) for i in range(1, 11)], help='Select a menu option')
    args = parser.parse_args()

    log_file = setup_logging(args.output_dir / 'logs')
    plots_dir = setup_plots_directory(args.output_dir / 'plots')
    df = load_data(args.data)
    
    # Get user input for desired outputs
    print("\nAvailable analysis options:")
    print("1. Combined Spall Effect Plot")
    print("2. Correlation Heatmap")
    print("3. Material Distributions")
    print("4. SVR Interactive Surfaces")
    print("5. GPR Interactive Surfaces with Uncertainty")
    print("6. Separate GPR Surfaces (Micro & Nano)")
    print("7. Multiple ML Models")
    print("8. Spall Strength Analysis")
    print("9. All of the above")
    print("10. Bayesian Optimization (Experiment Design)")
    
    choice = args.choice or input("\nEnter your choice (1-10): ").strip()
    
    if choice == '1' or choice == '9':
        plot_combined_spall_effect(df, plots_dir)
    
    if choice == '2' or choice == '9':
        plot_correlation_heatmap(df, plots_dir)
    
    if choice == '3' or choice == '9':
        plot_material_distributions(df, plots_dir)
    
    if choice == '4' or choice == '9':
        plot_svr_interactive_surfaces(df, plots_dir)
    
    if choice == '5' or choice == '9':
        plot_gpr_interactive_surfaces(df, plots_dir)
    
    if choice == '6' or choice == '9':
        plot_separate_gpr_surfaces(df, plots_dir)
    
    if choice == '7' or choice == '9':
        plot_multiple_ml_models(df, plots_dir)
        create_surface_views_gif(df, plots_dir)
    
    if choice == '8' or choice == '9':
        plot_spall_strength_analysis(df, plots_dir)
    
    if choice == '10':
        run_bayesian_optimization(df, plots_dir)
    
    print(f"\nAnalysis complete. Check the logs directory for details: {log_file}")
    print(f"Generated plots are saved in: {plots_dir}")

if __name__ == "__main__":
    main()


# %%