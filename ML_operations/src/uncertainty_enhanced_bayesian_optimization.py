"""
Uncertainty-Enhanced Bayesian Optimization Module

This module extends the enhanced Bayesian optimization to incorporate
uncertainty information in the surrogate model and acquisition functions.
"""

import numpy as np
import pandas as pd
import logging
from datetime import datetime
from typing import List, Tuple, Optional, Dict, Any
from scipy.optimize import minimize
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')

from .uncertainty_aware_gp import UncertaintyAwareGP

class UncertaintyEnhancedBayesianOptimization:
    """
    Uncertainty-Enhanced Bayesian Optimization with advanced features
    
    Key improvements:
    1. Uncertainty-aware Gaussian Process surrogate
    2. Input and target uncertainty incorporation
    3. Uncertainty-weighted acquisition functions
    4. Uncertainty-aware batch selection
    5. Stochastic predictions with proper uncertainty quantification
    6. Uncertainty decomposition (epistemic vs aleatoric)
    """
    
    def __init__(self, acquisition_functions=['ei', 'ucb', 'pi'], batch_size=5,
                 constraint_handling=True, physics_informed=True, 
                 adaptive_exploration=True, uncertainty_weighting=True,
                 random_state=42):
        
        self.acquisition_functions = acquisition_functions
        self.batch_size = batch_size
        self.constraint_handling = constraint_handling
        self.physics_informed = physics_informed
        self.adaptive_exploration = adaptive_exploration
        self.uncertainty_weighting = uncertainty_weighting
        self.random_state = random_state
        
        # Uncertainty-aware GP ensemble
        self.gp_ensemble = []
        kernel_types = ['matern', 'rbf', 'rq']
        
        for kernel_type in kernel_types:
            gp = UncertaintyAwareGP(
                kernel_type=kernel_type,
                nu=2.5,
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
        self.input_uncertainties = None
        self.target_uncertainties = None
        self.feature_names = None
        self.target_name = None
        self.bounds = None
        self.is_fitted = False
        
        # Best values tracking
        self.best_x = None
        self.best_y = None
        
        # Uncertainty tracking
        self.uncertainty_history = []
        
    def fit(self, X: np.ndarray, y: np.ndarray,
            input_uncertainties: Optional[np.ndarray] = None,
            target_uncertainties: Optional[np.ndarray] = None,
            feature_names: Optional[list] = None,
            target_name: Optional[str] = None) -> 'UncertaintyEnhancedBayesianOptimization':
        """
        Fit the uncertainty-enhanced Bayesian optimization model
        
        Parameters:
        -----------
        X : np.ndarray
            Input features (n_samples, n_features)
        y : np.ndarray
            Target values (n_samples,)
        input_uncertainties : np.ndarray, optional
            Input uncertainties (n_samples, n_features)
        target_uncertainties : np.ndarray, optional
            Target uncertainties (n_samples,)
        feature_names : list, optional
            Names of features
        target_name : str, optional
            Name of target variable
        """
        self.X_train = X.copy()
        self.y_train = y.copy()
        self.input_uncertainties = input_uncertainties
        self.target_uncertainties = target_uncertainties
        self.feature_names = feature_names
        self.target_name = target_name
        
        # Update best values
        best_idx = np.argmin(y) if self.acquisition_functions[0] == 'ei' else np.argmax(y)
        self.best_x = X[best_idx]
        self.best_y = y[best_idx]
        
        # Fit GP ensemble
        for i, gp in enumerate(self.gp_ensemble):
            try:
                gp.fit(X, y, input_uncertainties, target_uncertainties, 
                      feature_names, target_name)
                logging.info(f"GP {i+1} ({gp.kernel_type}) fitted successfully")
            except Exception as e:
                logging.warning(f"GP {i+1} ({gp.kernel_type}) failed to fit: {e}")
        
        # Remove failed GPs
        self.gp_ensemble = [gp for gp in self.gp_ensemble if gp.is_fitted]
        
        if not self.gp_ensemble:
            raise ValueError("No Gaussian Processes could be fitted")
        
        self.is_fitted = True
        
        # Log uncertainty information
        if input_uncertainties is not None or target_uncertainties is not None:
            logging.info("Uncertainty information incorporated in model fitting")
            if input_uncertainties is not None:
                logging.info(f"Input uncertainty range: [{np.min(input_uncertainties):.3e}, {np.max(input_uncertainties):.3e}]")
            if target_uncertainties is not None:
                logging.info(f"Target uncertainty range: [{np.min(target_uncertainties):.3e}, {np.max(target_uncertainties):.3e}]")
        
        return self
    
    def predict(self, X: np.ndarray, return_std: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make ensemble predictions with uncertainty quantification
        
        Parameters:
        -----------
        X : np.ndarray
            Input features (n_samples, n_features)
        return_std : bool
            Whether to return standard deviations
            
        Returns:
        --------
        y_pred : np.ndarray
            Ensemble predictions
        y_std : np.ndarray
            Ensemble standard deviations
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        predictions = []
        uncertainties = []
        
        for gp in self.gp_ensemble:
            if return_std:
                y_pred, y_std = gp.predict(X, return_std=True)
                predictions.append(y_pred)
                uncertainties.append(y_std)
            else:
                y_pred = gp.predict(X, return_std=False)
                predictions.append(y_pred)
        
        # Ensemble prediction (mean)
        y_pred_ensemble = np.mean(predictions, axis=0)
        
        if return_std:
            # Ensemble uncertainty (combine epistemic and aleatoric)
            epistemic_uncertainty = np.std(predictions, axis=0)  # Model disagreement
            aleatoric_uncertainty = np.mean(uncertainties, axis=0)  # Average data uncertainty
            y_std_ensemble = np.sqrt(epistemic_uncertainty**2 + aleatoric_uncertainty**2)
            return y_pred_ensemble, y_std_ensemble
        else:
            return y_pred_ensemble
    
    def _expected_improvement(self, X: np.ndarray, xi: float = 0.01) -> np.ndarray:
        """Calculate Expected Improvement acquisition function"""
        y_pred, y_std = self.predict(X, return_std=True)
        
        # Calculate improvement
        improvement = self.best_y - y_pred - xi
        
        # Calculate EI
        z = improvement / (y_std + 1e-8)
        ei = improvement * norm.cdf(z) + y_std * norm.pdf(z)
        ei = np.maximum(ei, 0)
        
        return ei
    
    def _upper_confidence_bound(self, X: np.ndarray, kappa: float = 2.576) -> np.ndarray:
        """Calculate Upper Confidence Bound acquisition function"""
        y_pred, y_std = self.predict(X, return_std=True)
        
        # Calculate UCB
        ucb = y_pred + kappa * y_std
        
        return ucb
    
    def _probability_improvement(self, X: np.ndarray, xi: float = 0.01) -> np.ndarray:
        """Calculate Probability of Improvement acquisition function"""
        y_pred, y_std = self.predict(X, return_std=True)
        
        # Calculate PI
        improvement = self.best_y - y_pred - xi
        z = improvement / (y_std + 1e-8)
        pi = norm.cdf(z)
        
        return pi
    
    def _entropy_search(self, X: np.ndarray) -> np.ndarray:
        """Calculate Entropy Search acquisition function"""
        y_pred, y_std = self.predict(X, return_std=True)
        
        # Calculate entropy (simplified version)
        entropy = 0.5 * np.log(2 * np.pi * np.e * y_std**2)
        
        return entropy
    
    def _uncertainty_weighted_acquisition(self, X: np.ndarray, 
                                        acquisition_values: np.ndarray) -> np.ndarray:
        """
        Weight acquisition function values based on uncertainties
        
        Parameters:
        -----------
        X : np.ndarray
            Input features
        acquisition_values : np.ndarray
            Raw acquisition function values
            
        Returns:
        --------
        weighted_values : np.ndarray
            Uncertainty-weighted acquisition values
        """
        if not self.uncertainty_weighting or self.input_uncertainties is None:
            return acquisition_values
        
        # Calculate uncertainty weights for new points
        # Use average uncertainty from training data as proxy
        avg_input_uncertainty = np.mean(self.input_uncertainties, axis=1)
        avg_uncertainty = np.mean(avg_input_uncertainty)
        
        # Weight based on uncertainty (higher uncertainty = higher weight for exploration)
        uncertainty_weights = 1.0 + avg_uncertainty / np.mean(avg_uncertainty)
        
        # Apply weights
        weighted_values = acquisition_values * uncertainty_weights
        
        return weighted_values
    
    def _calculate_acquisition_function(self, X: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Calculate ensemble acquisition function values
        
        Parameters:
        -----------
        X : np.ndarray
            Input features
            
        Returns:
        --------
        acq_values : np.ndarray
            Ensemble acquisition function values
        acq_components : dict
            Individual acquisition function components
        """
        acq_components = {}
        
        # Calculate individual acquisition functions
        if 'ei' in self.acquisition_functions:
            acq_components['ei'] = self._expected_improvement(X, self.xi)
        
        if 'ucb' in self.acquisition_functions:
            acq_components['ucb'] = self._upper_confidence_bound(X, self.kappa)
        
        if 'pi' in self.acquisition_functions:
            acq_components['pi'] = self._probability_improvement(X, self.xi)
        
        if 'entropy' in self.acquisition_functions:
            acq_components['entropy'] = self._entropy_search(X)
        
        # Combine acquisition functions
        acq_values = np.zeros(len(X))
        for func_name, values in acq_components.items():
            weight = self.acquisition_weights.get(func_name, 0.0)
            acq_values += weight * values
        
        # Apply uncertainty weighting
        acq_values = self._uncertainty_weighted_acquisition(X, acq_values)
        
        return acq_values, acq_components
    
    def suggest_batch_experiments(self, bounds: dict, n_candidates: int = 2000) -> Tuple[np.ndarray, np.ndarray]:
        """
        Suggest a batch of experiments using uncertainty-aware selection
        
        Parameters:
        -----------
        bounds : dict
            Dictionary of feature bounds
        n_candidates : int
            Number of candidate points to evaluate
            
        Returns:
        --------
        suggestions : np.ndarray
            Suggested experiment points
        acq_values : np.ndarray
            Acquisition function values
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before suggesting experiments")
        
        # Generate candidate points
        candidates = self._generate_candidates(bounds, n_candidates)
        
        # Calculate acquisition function values
        acq_values, acq_components = self._calculate_acquisition_function(candidates)
        
        # Apply physics constraints if enabled
        if self.physics_informed:
            valid_mask = self._apply_physics_constraints(candidates)
            candidates = candidates[valid_mask]
            acq_values = acq_values[valid_mask]
            for key in acq_components:
                acq_components[key] = acq_components[key][valid_mask]
        
        # Select batch using uncertainty-aware diversity
        suggestions, final_acq_values = self._select_uncertainty_diverse_batch(
            candidates, acq_values, acq_components
        )
        
        # Update exploration parameters
        if self.adaptive_exploration:
            self._update_exploration_parameters()
        
        # Store uncertainty information
        self._store_uncertainty_info(suggestions, final_acq_values)
        
        return suggestions, final_acq_values
    
    def _generate_candidates(self, bounds, n_candidates: int) -> np.ndarray:
        """Generate candidate points within bounds"""
        np.random.seed(self.random_state)
        
        candidates = []
        for _ in range(n_candidates):
            candidate = []
            
            # Handle both list and dictionary bounds formats
            if isinstance(bounds, list):
                # bounds is a list of [min, max] pairs
                for i, (min_val, max_val) in enumerate(bounds):
                    val = np.random.uniform(min_val, max_val)
                    candidate.append(val)
            elif isinstance(bounds, dict):
                # bounds is a dictionary mapping feature names to [min, max] pairs
                for feature in self.feature_names:
                    min_val, max_val = bounds[feature]
                    val = np.random.uniform(min_val, max_val)
                    candidate.append(val)
            else:
                raise ValueError(f"Unsupported bounds format: {type(bounds)}")
            
            candidates.append(candidate)
        
        return np.array(candidates)
    
    def _apply_physics_constraints(self, X: np.ndarray) -> np.ndarray:
        """Apply physics-based constraints"""
        valid_mask = np.ones(len(X), dtype=bool)
        
        for i, feature in enumerate(self.feature_names):
            if "Strain Rate" in feature:
                # Strain rate constraints (log10 scale)
                valid_mask &= (X[:, i] >= 5.5) & (X[:, i] <= 6.8)
            elif "Hugoniot Stress" in feature or "Shock Stress" in feature:
                # Shock stress constraints
                valid_mask &= (X[:, i] >= 5.0) & (X[:, i] <= 60.0)
        
        return valid_mask
    
    def _select_uncertainty_diverse_batch(self, candidates: np.ndarray, 
                                        acq_values: np.ndarray,
                                        acq_components: dict) -> Tuple[np.ndarray, np.ndarray]:
        """
        Select diverse batch considering uncertainties
        
        Parameters:
        -----------
        candidates : np.ndarray
            Candidate points
        acq_values : np.ndarray
            Acquisition function values
        acq_components : dict
            Individual acquisition function components
            
        Returns:
        --------
        selected_points : np.ndarray
            Selected batch points
        selected_acq_values : np.ndarray
            Acquisition values for selected points
        """
        selected_indices = []
        selected_points = []
        selected_acq_values = []
        
        # Get predictions and uncertainties for candidates
        y_pred, y_std = self.predict(candidates, return_std=True)
        
        # Select first point (highest acquisition value)
        first_idx = np.argmax(acq_values)
        selected_indices.append(first_idx)
        selected_points.append(candidates[first_idx])
        selected_acq_values.append(acq_values[first_idx])
        
        # Select remaining points with diversity consideration
        for _ in range(self.batch_size - 1):
            if len(selected_indices) >= len(candidates):
                break
            
            # Calculate diversity penalty
            diversity_penalty = np.zeros(len(candidates))
            for i, candidate in enumerate(candidates):
                if i in selected_indices:
                    diversity_penalty[i] = -np.inf
                    continue
                
                # Distance-based diversity
                min_distance = np.min([
                    np.linalg.norm(candidate - selected_points[j]) 
                    for j in range(len(selected_points))
                ])
                diversity_penalty[i] = min_distance
            
            # Uncertainty-based diversity
            uncertainty_diversity = y_std.copy()
            uncertainty_diversity[selected_indices] = -np.inf
            
            # Combine acquisition value, diversity, and uncertainty
            combined_score = (
                0.6 * acq_values + 
                0.2 * diversity_penalty / np.max(diversity_penalty) +
                0.2 * uncertainty_diversity / np.max(uncertainty_diversity)
            )
            
            # Select next point
            next_idx = np.argmax(combined_score)
            selected_indices.append(next_idx)
            selected_points.append(candidates[next_idx])
            selected_acq_values.append(acq_values[next_idx])
        
        return np.array(selected_points), np.array(selected_acq_values)
    
    def _update_exploration_parameters(self):
        """Update exploration parameters adaptively"""
        # Simple adaptive strategy
        self.xi = max(0.001, self.xi * 0.95)  # Decrease exploration over time
        self.kappa = max(1.0, self.kappa * 0.98)  # Decrease exploration over time
    
    def _store_uncertainty_info(self, suggestions: np.ndarray, acq_values: np.ndarray):
        """Store uncertainty information for analysis"""
        y_pred, y_std = self.predict(suggestions, return_std=True)
        
        uncertainty_info = {
            'timestamp': datetime.now().isoformat(),
            'suggestions': suggestions,
            'predictions': y_pred,
            'uncertainties': y_std,
            'acquisition_values': acq_values
        }
        
        self.uncertainty_history.append(uncertainty_info)
    
    def get_uncertainty_analysis(self) -> dict:
        """
        Get comprehensive uncertainty analysis
        
        Returns:
        --------
        analysis : dict
            Dictionary containing uncertainty analysis results
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before uncertainty analysis")
        
        # Get predictions on training data
        y_pred, y_std = self.predict(self.X_train, return_std=True)
        
        # Calculate uncertainty decomposition
        uncertainty_decomp = self.gp_ensemble[0].get_uncertainty_decomposition(self.X_train)
        
        # Calculate model metrics
        model_metrics = self.gp_ensemble[0].get_model_uncertainty()
        
        # Feature importance
        feature_importance = self.gp_ensemble[0].get_feature_importance()
        
        # Uncertainty statistics
        uncertainty_stats = {
            'mean_prediction_uncertainty': np.mean(y_std),
            'std_prediction_uncertainty': np.std(y_std),
            'min_prediction_uncertainty': np.min(y_std),
            'max_prediction_uncertainty': np.max(y_std),
            'uncertainty_cv': np.std(y_std) / np.mean(y_std)  # Coefficient of variation
        }
        
        return {
            'model_metrics': model_metrics,
            'uncertainty_decomposition': uncertainty_decomp,
            'feature_importance': feature_importance,
            'uncertainty_statistics': uncertainty_stats,
            'has_input_uncertainties': self.input_uncertainties is not None,
            'has_target_uncertainties': self.target_uncertainties is not None,
            'n_gp_models': len(self.gp_ensemble)
        }
    
    def get_uncertainty_history(self) -> list:
        """Get uncertainty history from batch suggestions"""
        return self.uncertainty_history
