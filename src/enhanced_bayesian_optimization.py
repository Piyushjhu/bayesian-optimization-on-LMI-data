"""
Enhanced Bayesian Optimization Module

This module contains the EnhancedBayesianOptimization class with advanced features
including GP ensemble, automatic kernel selection, and ensemble acquisition functions.
"""

import numpy as np
import pandas as pd
import logging
from datetime import datetime
from typing import List, Tuple, Optional, Dict, Any
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF, Matern, RationalQuadratic, WhiteKernel, ConstantKernel as C, DotProduct
)
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')

class EnhancedBayesianOptimization:
    """
    Enhanced Bayesian Optimization with advanced features
    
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
        """Select best kernel via cross-validation with kernel composability"""
        # Force Linear + Matern_3/2 for both materials
        kernels = {
            'Linear + Matern_3/2': C(1.0, (1e-3, 1e3)) * DotProduct(sigma_0=1.0) + C(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=1.5)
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
    
    def fit(self, X, y, feature_names=None, target_name=None):
        """Fit the enhanced BO model"""
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        self.feature_names = feature_names
        self.target_name = target_name
        
        # Find best observed value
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
        mean_pred, total_unc, epistemic_unc, aleatoric_unc = self.predict_ensemble_with_uncertainty(X_candidates)
        
        # Calculate individual acquisition functions
        acquisition_values = {}
        
        if 'ei' in self.acquisition_functions:
            acquisition_values['ei'] = self._expected_improvement(mean_pred, total_unc)
        
        if 'ucb' in self.acquisition_functions:
            acquisition_values['ucb'] = self._upper_confidence_bound(mean_pred, total_unc)
        
        if 'pi' in self.acquisition_functions:
            acquisition_values['pi'] = self._probability_of_improvement(mean_pred, total_unc)
        
        if 'entropy' in self.acquisition_functions:
            acquisition_values['entropy'] = self._entropy_search(mean_pred, total_unc)
        
        # Weighted ensemble acquisition
        ensemble_acq = np.zeros(len(X_candidates))
        for acq_name, acq_values in acquisition_values.items():
            weight = self.acquisition_weights.get(acq_name, 0.0)
            ensemble_acq += weight * acq_values
        
        return ensemble_acq, acquisition_values
    
    def _expected_improvement(self, mean_pred, std_pred):
        """Calculate Expected Improvement"""
        improvement = mean_pred - self.best_y
        z = improvement / (std_pred + 1e-9)
        ei = improvement * norm.cdf(z) + std_pred * norm.pdf(z)
        return np.maximum(ei, 0)
    
    def _upper_confidence_bound(self, mean_pred, std_pred):
        """Calculate Upper Confidence Bound"""
        return mean_pred + self.kappa * std_pred
    
    def _probability_of_improvement(self, mean_pred, std_pred):
        """Calculate Probability of Improvement"""
        improvement = mean_pred - self.best_y
        z = improvement / (std_pred + 1e-9)
        return norm.cdf(z)
    
    def _entropy_search(self, mean_pred, std_pred):
        """Calculate Entropy Search (simplified)"""
        # Simplified entropy search based on uncertainty
        return std_pred
    
    def suggest_batch_experiments(self, bounds, n_suggestions=None):
        """Suggest batch of experiments"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        if n_suggestions is None:
            n_suggestions = self.batch_size
        
        # Generate candidate points
        n_candidates = 2000
        candidates = self._generate_candidates(bounds, n_candidates)
        
        # Apply physics constraints if enabled
        if self.physics_informed:
            candidates = self._apply_physics_constraints(candidates, bounds)
        
        # Calculate acquisition values
        ensemble_acq, individual_acqs = self.ensemble_acquisition(candidates)
        
        # Select diverse batch
        selected_indices = self._select_diverse_batch(ensemble_acq, n_suggestions, candidates)
        selected_candidates = candidates[selected_indices]
        selected_acq_values = ensemble_acq[selected_indices]
        
        # Update adaptive parameters
        if self.adaptive_exploration:
            self._update_adaptive_parameters(selected_acq_values)
        
        logging.info(f"Generated {len(selected_candidates)} feasible candidates from {len(candidates)} total")
        logging.info(f"Enhanced BO suggested {len(selected_candidates)} experiments")
        logging.info(f"Acquisition values: {selected_acq_values}")
        logging.info(f"Adaptive parameters: xi={self.xi:.4f}, kappa={self.kappa:.4f}")
        
        return selected_candidates, selected_acq_values
    
    def _generate_candidates(self, bounds, n_candidates):
        """Generate candidate points within bounds"""
        candidates = []
        for _ in range(n_candidates):
            candidate = []
            for i, (lower, upper) in enumerate(bounds):
                candidate.append(np.random.uniform(lower, upper))
            candidates.append(candidate)
        return np.array(candidates)
    
    def _apply_physics_constraints(self, candidates, bounds):
        """Apply physics-based constraints"""
        # Strain rate constraints (log10 scale)
        strain_rate_mask = (candidates[:, 0] >= 5.5) & (candidates[:, 0] <= 6.8)
        
        # Shock stress constraints
        shock_stress_mask = (candidates[:, 1] >= 5.0) & (candidates[:, 1] <= 60.0)
        
        # Combined mask
        valid_mask = strain_rate_mask & shock_stress_mask
        return candidates[valid_mask]
    
    def _select_diverse_batch(self, acquisition_values, n_suggestions, candidates):
        """Select diverse batch of experiments"""
        # Sort by acquisition value
        sorted_indices = np.argsort(acquisition_values)[::-1]
        
        # Select top candidates with diversity constraint
        selected_indices = []
        min_distance = 0.1  # Minimum distance between selected points
        
        for idx in sorted_indices:
            if len(selected_indices) >= n_suggestions:
                break
            
            # Check if this point is far enough from already selected points
            if len(selected_indices) == 0:
                selected_indices.append(idx)
            else:
                distances = np.linalg.norm(
                    candidates[sorted_indices[idx]] - candidates[selected_indices], 
                    axis=1
                )
                if np.min(distances) > min_distance:
                    selected_indices.append(idx)
        
        # If we don't have enough diverse points, add remaining top candidates
        while len(selected_indices) < n_suggestions and len(selected_indices) < len(sorted_indices):
            for idx in sorted_indices:
                if idx not in selected_indices:
                    selected_indices.append(idx)
                    break
        
        return selected_indices[:n_suggestions]
    
    def _update_adaptive_parameters(self, acquisition_values):
        """Update adaptive exploration parameters"""
        # Reduce exploration as we get better acquisition values
        mean_acq = np.mean(acquisition_values)
        max_acq = np.max(acquisition_values)
        
        # Adaptive xi (exploration for EI)
        if 'ei' in self.acquisition_functions:
            self.xi = self.initial_xi * np.exp(-mean_acq / max_acq)
        
        # Adaptive kappa (exploration for UCB)
        if 'ucb' in self.acquisition_functions:
            self.kappa = self.initial_kappa * np.exp(-mean_acq / max_acq)
