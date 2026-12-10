#!/usr/bin/env python3
"""
Bayesian Optimization for Spall Strength Prediction
===================================================

A complete Bayesian Optimization pipeline using Gaussian Processes for:
1. Modeling spall strength as a function of experimental parameters
2. Suggesting optimal experiments for maximum information gain
3. Uncertainty quantification and active learning

Author: Piyush Wanchoo
Date: August 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from scipy.stats import norm
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn imports
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# Visualization
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

import os
import logging
from datetime import datetime
from pathlib import Path


class BayesianOptimizationSpall:
    """
    Bayesian Optimization for Spall Strength Experiments
    
    This class implements a complete BO pipeline for optimizing spall strength
    experiments using Gaussian Process regression as the surrogate model.
    """
    
    def __init__(self, acquisition_function='ei', xi=0.01, kappa=2.576, random_state=42, log_dir='bo_logs'):
        """
        Initialize the Bayesian Optimization framework
        
        Parameters:
        -----------
        acquisition_function : str
            Acquisition function to use ('ei', 'ucb', 'pi')
        xi : float
            Exploration parameter for EI and PI
        kappa : float
            Exploration parameter for UCB (corresponds to 99% confidence)
        random_state : int
            Random seed for reproducibility
        """
        self.acquisition_function = acquisition_function
        self.xi = xi
        self.kappa = kappa
        self.random_state = random_state
        
        # Initialize components
        self.gp = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.X_observed = None
        self.y_observed = None
        self.bounds = None
        
        # Tracking
        self.optimization_history = []
        self.suggested_experiments = []
        
        # Set up logging
        self.setup_logging(log_dir)
    
    def setup_logging(self, log_dir='bo_logs'):
        """Set up logging for the BO process"""
        os.makedirs(log_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = os.path.join(log_dir, f'bayesian_optimization_{timestamp}.log')
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info("Bayesian Optimization for Spall Strength initialized")
    
    def initialize_gp(self):
        """Initialize the Gaussian Process with optimized kernel"""
        
        # Composite kernel for spall strength modeling
        kernel = (
            C(1.0, (1e-3, 1e3)) *                              # Signal variance
            Matern(length_scale=1.0, nu=2.5,                   # Main correlation
                   length_scale_bounds=(1e-2, 1e2)) +
            WhiteKernel(noise_level=1e-2,                       # Observation noise
                       noise_level_bounds=(1e-5, 1e-1))
        )
        
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,                    # Additional numerical stability
            optimizer='fmin_l_bfgs_b',     # L-BFGS-B for bounded optimization
            n_restarts_optimizer=10,       # Multiple restarts for global optimum
            normalize_y=False,             # We handle normalization manually
            copy_X_train=True,
            random_state=self.random_state
        )
        
        self.logger.info("Gaussian Process initialized with Matérn 5/2 kernel")
    
    def fit(self, X, y, feature_names=None, target_name='Spall Strength (GPa)'):
        """
        Fit the Gaussian Process to observed data
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Input features (experimental parameters)
        y : array-like, shape (n_samples,)
            Target values (spall strength)
        feature_names : list
            Names of input features
        target_name : str
            Name of target variable
        """
        self.logger.info(f"Fitting GP to {len(X)} observations...")
        
        # Store data
        self.X_observed = np.array(X)
        self.y_observed = np.array(y)
        self.feature_names = feature_names or [f'Feature_{i}' for i in range(X.shape[1])]
        self.target_name = target_name
        
        # Normalize features and targets
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).ravel()
        
        # Initialize and fit GP
        if self.gp is None:
            self.initialize_gp()
        
        self.gp.fit(X_scaled, y_scaled)
        
        # Calculate and log model performance
        y_pred_scaled = self.gp.predict(X_scaled)
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        
        r2 = r2_score(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        
        self.logger.info(f"GP fitted - R²: {r2:.3f}, RMSE: {rmse:.3f}")
        self.logger.info(f"Optimized kernel: {self.gp.kernel_}")
        
        return self
    
    def predict(self, X, return_std=True):
        """
        Make predictions with uncertainty estimates
        
        Parameters:
        -----------
        X : array-like
            Input points for prediction
        return_std : bool
            Whether to return standard deviation
            
        Returns:
        --------
        mean : array
            Predicted mean values
        std : array (optional)
            Predicted standard deviations
        """
        if self.gp is None:
            raise ValueError("GP not fitted. Call fit() first.")
        
        X_scaled = self.scaler_X.transform(X)
        
        if return_std:
            mean_scaled, std_scaled = self.gp.predict(X_scaled, return_std=True)
            mean = self.scaler_y.inverse_transform(mean_scaled.reshape(-1, 1)).ravel()
            # Standard deviation scales with target scaling
            std = std_scaled * self.scaler_y.scale_[0]
            return mean, std
        else:
            mean_scaled = self.gp.predict(X_scaled)
            mean = self.scaler_y.inverse_transform(mean_scaled.reshape(-1, 1)).ravel()
            return mean
    
    def acquisition_expected_improvement(self, X, xi=None):
        """
        Expected Improvement acquisition function
        
        Parameters:
        -----------
        X : array-like
            Candidate points
        xi : float
            Exploration parameter
            
        Returns:
        --------
        ei : array
            Expected improvement values
        """
        xi = xi or self.xi
        
        # Get predictions
        mean, std = self.predict(X, return_std=True)
        
        # Current best observed value
        f_best = np.max(self.y_observed)
        
        # Calculate EI
        with np.errstate(divide='warn', invalid='warn'):
            improvement = mean - f_best - xi
            Z = improvement / std
            ei = improvement * norm.cdf(Z) + std * norm.pdf(Z)
            ei[std == 0.0] = 0.0
        
        return ei
    
    def acquisition_upper_confidence_bound(self, X, kappa=None):
        """
        Upper Confidence Bound acquisition function
        
        Parameters:
        -----------
        X : array-like
            Candidate points
        kappa : float
            Exploration parameter
            
        Returns:
        --------
        ucb : array
            UCB values
        """
        kappa = kappa or self.kappa
        
        mean, std = self.predict(X, return_std=True)
        return mean + kappa * std
    
    def acquisition_probability_improvement(self, X, xi=None):
        """
        Probability of Improvement acquisition function
        
        Parameters:
        -----------
        X : array-like
            Candidate points
        xi : float
            Exploration parameter
            
        Returns:
        --------
        pi : array
            Probability of improvement values
        """
        xi = xi or self.xi
        
        mean, std = self.predict(X, return_std=True)
        f_best = np.max(self.y_observed)
        
        with np.errstate(divide='warn', invalid='warn'):
            Z = (mean - f_best - xi) / std
            pi = norm.cdf(Z)
            pi[std == 0.0] = 0.0
        
        return pi
    
    def acquisition_function_wrapper(self, X):
        """Wrapper for acquisition functions"""
        if self.acquisition_function == 'ei':
            return self.acquisition_expected_improvement(X)
        elif self.acquisition_function == 'ucb':
            return self.acquisition_upper_confidence_bound(X)
        elif self.acquisition_function == 'pi':
            return self.acquisition_probability_improvement(X)
        else:
            raise ValueError(f"Unknown acquisition function: {self.acquisition_function}")
    
    def suggest_next_experiment(self, bounds, n_candidates=1000, n_suggestions=1):
        """
        Suggest next experiment(s) to perform
        
        Parameters:
        -----------
        bounds : array-like, shape (n_features, 2)
            Bounds for each feature [min, max]
        n_candidates : int
            Number of candidate points to evaluate
        n_suggestions : int
            Number of experiments to suggest
            
        Returns:
        --------
        suggestions : array, shape (n_suggestions, n_features)
            Suggested experiment parameters
        acquisition_values : array
            Acquisition function values for suggestions
        """
        self.logger.info(f"Suggesting {n_suggestions} next experiment(s)...")
        
        self.bounds = np.array(bounds)
        
        # Generate candidate points
        candidates = np.random.uniform(
            self.bounds[:, 0], 
            self.bounds[:, 1], 
            size=(n_candidates, self.bounds.shape[0])
        )
        
        # Evaluate acquisition function
        acquisition_values = self.acquisition_function_wrapper(candidates)
        
        # Find best candidates
        best_indices = np.argsort(acquisition_values)[-n_suggestions:][::-1]
        suggestions = candidates[best_indices]
        best_acquisition_values = acquisition_values[best_indices]
        
        # Store suggestions
        for i, (suggestion, acq_val) in enumerate(zip(suggestions, best_acquisition_values)):
            self.suggested_experiments.append({
                'experiment_id': len(self.suggested_experiments) + 1,
                'parameters': suggestion,
                'acquisition_value': acq_val,
                'timestamp': datetime.now()
            })
            
            self.logger.info(f"Suggestion {i+1}: {dict(zip(self.feature_names, suggestion))}")
            self.logger.info(f"  Acquisition value: {acq_val:.4f}")
        
        return suggestions, best_acquisition_values
    
    def update_with_new_data(self, X_new, y_new):
        """
        Update the GP with new experimental data
        
        Parameters:
        -----------
        X_new : array-like
            New input observations
        y_new : array-like
            New target observations
        """
        self.logger.info(f"Updating GP with {len(X_new)} new observations...")
        
        # Combine with existing data
        if self.X_observed is not None:
            X_combined = np.vstack([self.X_observed, X_new])
            y_combined = np.hstack([self.y_observed, y_new])
        else:
            X_combined = X_new
            y_combined = y_new
        
        # Refit the model
        self.fit(X_combined, y_combined, self.feature_names, self.target_name)
        
        # Track optimization history
        for x, y in zip(X_new, y_new):
            self.optimization_history.append({
                'iteration': len(self.optimization_history) + 1,
                'parameters': x,
                'spall_strength': y,
                'timestamp': datetime.now()
            })
    
    def plot_1d_acquisition(self, feature_idx=0, n_points=100, figsize=(12, 8)):
        """
        Plot 1D slice of acquisition function
        
        Parameters:
        -----------
        feature_idx : int
            Index of feature to vary
        n_points : int
            Number of points in the slice
        figsize : tuple
            Figure size
        """
        if self.bounds is None:
            raise ValueError("Bounds not set. Call suggest_next_experiment() first.")
        
        # Create 1D slice
        X_slice = np.zeros((n_points, len(self.bounds)))
        
        # Set other features to their median observed values
        for i in range(len(self.bounds)):
            if i == feature_idx:
                X_slice[:, i] = np.linspace(self.bounds[i, 0], self.bounds[i, 1], n_points)
            else:
                X_slice[:, i] = np.median(self.X_observed[:, i])
        
        # Get predictions and acquisition values
        mean, std = self.predict(X_slice, return_std=True)
        acquisition = self.acquisition_function_wrapper(X_slice)
        
        # Plot
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        
        # Plot GP predictions
        x_vals = X_slice[:, feature_idx]
        ax1.plot(x_vals, mean, 'b-', label='GP Mean', linewidth=2)
        ax1.fill_between(x_vals, mean - 2*std, mean + 2*std, alpha=0.2, color='blue', label='95% CI')
        
        # Plot observed data
        ax1.scatter(self.X_observed[:, feature_idx], self.y_observed, 
                   color='red', s=50, zorder=5, label='Observations')
        
        ax1.set_ylabel(self.target_name)
        ax1.set_title(f'Gaussian Process Predictions - {self.feature_names[feature_idx]}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot acquisition function
        ax2.plot(x_vals, acquisition, 'g-', linewidth=2)
        ax2.set_xlabel(self.feature_names[feature_idx])
        ax2.set_ylabel(f'Acquisition ({self.acquisition_function.upper()})')
        ax2.set_title('Acquisition Function')
        ax2.grid(True, alpha=0.3)
        
        # Highlight suggested points
        if self.suggested_experiments:
            latest_suggestion = self.suggested_experiments[-1]['parameters']
            ax1.axvline(latest_suggestion[feature_idx], color='orange', linestyle='--', 
                       label='Latest Suggestion', alpha=0.7)
            ax2.axvline(latest_suggestion[feature_idx], color='orange', linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        return fig
    
    def plot_convergence(self, figsize=(10, 6)):
        """
        Plot optimization convergence
        
        Parameters:
        -----------
        figsize : tuple
            Figure size
        """
        if not self.optimization_history:
            self.logger.warning("No optimization history to plot")
            return None
        
        iterations = [entry['iteration'] for entry in self.optimization_history]
        spall_strengths = [entry['spall_strength'] for entry in self.optimization_history]
        
        # Calculate running maximum
        running_max = np.maximum.accumulate(spall_strengths)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot all observations
        ax.scatter(iterations, spall_strengths, alpha=0.6, s=50, label='Observations')
        
        # Plot running maximum
        ax.plot(iterations, running_max, 'r-', linewidth=2, label='Best So Far')
        
        ax.set_xlabel('Iteration')
        ax.set_ylabel(self.target_name)
        ax.set_title('Bayesian Optimization Convergence')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_2d_acquisition_surface(self, feature_indices=(0, 1), n_points=50, figsize=(12, 5)):
        """
        Plot 2D surface of acquisition function
        
        Parameters:
        -----------
        feature_indices : tuple
            Indices of features to plot
        n_points : int
            Number of points per dimension
        figsize : tuple
            Figure size
        """
        if self.bounds is None:
            raise ValueError("Bounds not set. Call suggest_next_experiment() first.")
        
        if len(feature_indices) != 2:
            raise ValueError("feature_indices must contain exactly 2 indices")
        
        idx1, idx2 = feature_indices
        
        # Create 2D grid
        x1 = np.linspace(self.bounds[idx1, 0], self.bounds[idx1, 1], n_points)
        x2 = np.linspace(self.bounds[idx2, 0], self.bounds[idx2, 1], n_points)
        X1, X2 = np.meshgrid(x1, x2)
        
        # Create full feature space
        X_grid = np.zeros((n_points * n_points, len(self.bounds)))
        X_grid[:, idx1] = X1.ravel()
        X_grid[:, idx2] = X2.ravel()
        
        # Set other features to median values
        for i in range(len(self.bounds)):
            if i not in feature_indices:
                X_grid[:, i] = np.median(self.X_observed[:, i])
        
        # Get predictions and acquisition values
        mean, std = self.predict(X_grid, return_std=True)
        acquisition = self.acquisition_function_wrapper(X_grid)
        
        # Reshape for plotting
        mean = mean.reshape(n_points, n_points)
        std = std.reshape(n_points, n_points)
        acquisition = acquisition.reshape(n_points, n_points)
        
        # Create subplots
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # Plot GP mean
        im1 = axes[0].contourf(X1, X2, mean, levels=20, cmap='viridis')
        axes[0].scatter(self.X_observed[:, idx1], self.X_observed[:, idx2], 
                       c=self.y_observed, s=50, edgecolors='white', cmap='viridis')
        axes[0].set_title('GP Mean Prediction')
        axes[0].set_xlabel(self.feature_names[idx1])
        axes[0].set_ylabel(self.feature_names[idx2])
        plt.colorbar(im1, ax=axes[0])
        
        # Plot GP uncertainty
        im2 = axes[1].contourf(X1, X2, std, levels=20, cmap='Reds')
        axes[1].scatter(self.X_observed[:, idx1], self.X_observed[:, idx2], 
                       c='white', s=50, edgecolors='black')
        axes[1].set_title('GP Uncertainty (Std)')
        axes[1].set_xlabel(self.feature_names[idx1])
        axes[1].set_ylabel(self.feature_names[idx2])
        plt.colorbar(im2, ax=axes[1])
        
        # Plot acquisition function
        im3 = axes[2].contourf(X1, X2, acquisition, levels=20, cmap='plasma')
        axes[2].scatter(self.X_observed[:, idx1], self.X_observed[:, idx2], 
                       c='white', s=50, edgecolors='black')
        
        # Highlight suggestions
        if self.suggested_experiments:
            latest_suggestion = self.suggested_experiments[-1]['parameters']
            axes[2].scatter(latest_suggestion[idx1], latest_suggestion[idx2], 
                          c='orange', s=100, marker='*', edgecolors='black', 
                          label='Suggestion')
        
        axes[2].set_title(f'Acquisition Function ({self.acquisition_function.upper()})')
        axes[2].set_xlabel(self.feature_names[idx1])
        axes[2].set_ylabel(self.feature_names[idx2])
        plt.colorbar(im3, ax=axes[2])
        
        plt.tight_layout()
        return fig
    
    def generate_report(self, output_dir='bo_results'):
        """
        Generate a comprehensive report of the BO results
        
        Parameters:
        -----------
        output_dir : str
            Directory to save results
        """
        # Create output directory
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        self.logger.info(f"Generating BO report in {output_dir}...")
        
        # Save model performance metrics
        if self.X_observed is not None:
            y_pred, y_std = self.predict(self.X_observed, return_std=True)
            
            performance_data = {
                'R²_Score': r2_score(self.y_observed, y_pred),
                'RMSE': np.sqrt(mean_squared_error(self.y_observed, y_pred)),
                'Mean_Prediction_Uncertainty': np.mean(y_std),
                'Kernel_Parameters': str(self.gp.kernel_),
                'Log_Marginal_Likelihood': self.gp.log_marginal_likelihood(),
                'N_Observations': len(self.y_observed),
                'N_Features': self.X_observed.shape[1]
            }
            
            performance_df = pd.DataFrame([performance_data])
            performance_file = os.path.join(output_dir, f'bo_performance_{timestamp}.csv')
            performance_df.to_csv(performance_file, index=False)
            self.logger.info(f"Saved performance metrics to {performance_file}")
        
        # Save suggested experiments
        if self.suggested_experiments:
            suggestions_data = []
            for suggestion in self.suggested_experiments:
                row = {'experiment_id': suggestion['experiment_id'],
                       'acquisition_value': suggestion['acquisition_value']}
                for i, param in enumerate(suggestion['parameters']):
                    row[self.feature_names[i]] = param
                suggestions_data.append(row)
            
            suggestions_df = pd.DataFrame(suggestions_data)
            suggestions_file = os.path.join(output_dir, f'bo_suggestions_{timestamp}.csv')
            suggestions_df.to_csv(suggestions_file, index=False)
            self.logger.info(f"Saved experiment suggestions to {suggestions_file}")
        
        # Save optimization history
        if self.optimization_history:
            history_data = []
            for entry in self.optimization_history:
                row = {'iteration': entry['iteration'],
                       'spall_strength': entry['spall_strength']}
                for i, param in enumerate(entry['parameters']):
                    row[self.feature_names[i]] = param
                history_data.append(row)
            
            history_df = pd.DataFrame(history_data)
            history_file = os.path.join(output_dir, f'bo_history_{timestamp}.csv')
            history_df.to_csv(history_file, index=False)
            self.logger.info(f"Saved optimization history to {history_file}")
        
        self.logger.info("BO report generation complete")


def load_spall_data(file_path):
    """
    Load and preprocess spall strength data
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV data file
        
    Returns:
    --------
    X : array
        Input features
    y : array
        Target values (spall strength)
    feature_names : list
        Names of input features
    """
    try:
        df = pd.read_csv(file_path)
        
        # Basic preprocessing
        df = df.dropna(subset=['Spall Strength (GPa)'])
        df = df[df['Spall Strength (GPa)'] >= 2.0]
        
        # Filter to Poly and Nano materials
        df = df[df['Material'].isin(['Poly', 'Nano'])]
        
        # Define features
        feature_names = ['Strain Rate (s^-1)', 'Hugoniot Stress (GPa)']
        
        # Extract features and target
        X = df[feature_names].values
        y = df['Spall Strength (GPa)'].values
        
        # Apply log transformation to strain rate
        X[:, 0] = np.log10(X[:, 0])
        feature_names[0] = 'log10(Strain Rate (s^-1))'
        
        # Remove any remaining invalid values
        valid_mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X = X[valid_mask]
        y = y[valid_mask]
        
        print(f"Loaded {len(X)} samples with {X.shape[1]} features")
        print(f"Feature ranges:")
        for i, name in enumerate(feature_names):
            print(f"  {name}: [{X[:, i].min():.3f}, {X[:, i].max():.3f}]")
        print(f"Target range: [{y.min():.3f}, {y.max():.3f}] GPa")
        
        return X, y, feature_names
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None, None


def demo_bayesian_optimization():
    """
    Demonstration of the Bayesian Optimization pipeline
    """
    print("=" * 60)
    print("Bayesian Optimization for Spall Strength - Demo")
    print("=" * 60)
    
    # Load data
    project_dir = Path(__file__).resolve().parents[1]
    data_file = project_dir / 'data/copper_spall_aug2025.csv'
    output_dir = project_dir / 'runs/spall_basic'
    X, y, feature_names = load_spall_data(data_file)
    
    if X is None:
        print("Could not load data. Using synthetic data for demo.")
        # Generate synthetic data
        np.random.seed(42)
        X = np.random.uniform([5.9, 10], [6.4, 50], (50, 2))
        y = 5 + 2 * X[:, 0] + 0.1 * X[:, 1] + np.random.normal(0, 0.5, 50)
        feature_names = ['log10(Strain Rate (s^-1))', 'Hugoniot Stress (GPa)']
    
    # Split data for demonstration
    X_initial, X_test, y_initial, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    print(f"\nInitial training data: {len(X_initial)} samples")
    print(f"Test data: {len(X_test)} samples")
    
    # Initialize Bayesian Optimization
    bo = BayesianOptimizationSpall(
        acquisition_function='ei',
        xi=0.01,
        random_state=42,
        log_dir=output_dir / 'logs'
    )
    
    # Fit initial model
    bo.fit(X_initial, y_initial, feature_names)
    
    # Define bounds for suggestions
    bounds = np.array([
        [X[:, 0].min(), X[:, 0].max()],  # log10(Strain Rate)
        [X[:, 1].min(), X[:, 1].max()]   # Hugoniot Stress
    ])
    
    # Suggest next experiments
    suggestions, acq_values = bo.suggest_next_experiment(
        bounds=bounds, 
        n_suggestions=3
    )
    
    # Simulate adding new data (use some test data)
    X_new = X_test[:3]
    y_new = y_test[:3]
    bo.update_with_new_data(X_new, y_new)
    
    # Generate plots
    print("\nGenerating visualization plots...")
    
    # 1D acquisition plot
    fig1 = bo.plot_1d_acquisition(feature_idx=0)
    fig1.savefig(output_dir / '1d_acquisition_strain_rate.png', dpi=300, bbox_inches='tight')
    plt.close(fig1)
    
    # 2D acquisition surface
    fig2 = bo.plot_2d_acquisition_surface(feature_indices=(0, 1))
    fig2.savefig(output_dir / '2d_acquisition_surface.png', dpi=300, bbox_inches='tight')
    plt.close(fig2)
    
    # Convergence plot
    fig3 = bo.plot_convergence()
    if fig3 is not None:
        fig3.savefig(output_dir / 'convergence_plot.png', dpi=300, bbox_inches='tight')
        plt.close(fig3)
    
    # Generate comprehensive report
    bo.generate_report(output_dir)
    
    print("\nBayesian Optimization demo complete!")
    print(f"Results saved in {output_dir}")
    
    return bo


if __name__ == "__main__":
    # Run the demonstration
    bo_instance = demo_bayesian_optimization()
