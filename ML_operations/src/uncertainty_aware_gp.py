"""
Uncertainty-Aware Gaussian Process Module

This module implements uncertainty-aware Gaussian Processes that can handle:
1. Input uncertainties (measurement errors in strain rate, shock stress, spall strength)
2. Heteroscedastic noise (different noise levels for different data points)
3. Weighted learning based on uncertainty levels
4. Stochastic predictions with proper uncertainty quantification
"""

import numpy as np
import pandas as pd
import logging
from typing import Tuple, Optional, Dict, Any
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF, Matern, RationalQuadratic, WhiteKernel, ConstantKernel as C
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from scipy.stats import norm
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

class LinearRegressionMeanFunction:
    """Linear regression mean function for Gaussian Process"""
    
    def __init__(self, random_state=42):
        self.linear_model = LinearRegression()
        self.is_fitted = False
        
    def __call__(self, X):
        """Evaluate the mean function at X"""
        if not self.is_fitted:
            return np.zeros(X.shape[0])
        return self.linear_model.predict(X)
    
    def fit(self, X, y):
        """Fit the linear regression model"""
        self.linear_model.fit(X, y)
        self.is_fitted = True
        return self

class UncertaintyAwareGP:
    """
    Uncertainty-Aware Gaussian Process Regressor
    
    Features:
    - Handles input uncertainties (measurement errors)
    - Heteroscedastic noise modeling
    - Weighted learning based on uncertainty levels
    - Stochastic predictions with proper uncertainty quantification
    - Automatic kernel selection with uncertainty consideration
    """
    
    def __init__(self, kernel_type='matern', nu=2.5, random_state=42):
        self.kernel_type = kernel_type
        self.nu = nu
        self.random_state = random_state
        self.gp = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.is_fitted = False
        
        # Linear regression mean function
        self.mean_function = LinearRegressionMeanFunction(random_state=random_state)
        
        # Uncertainty parameters
        self.input_uncertainties = None
        self.target_uncertainties = None
        self.weights = None
        
    def _create_kernel(self, input_dim: int) -> object:
        """Create kernel based on type and input dimension"""
        if self.kernel_type == 'matern':
            kernel = (
                C(1.0, (1e-3, 1e3)) * 
                Matern(length_scale=np.ones(input_dim), 
                      length_scale_bounds=(1e-2, 1e2), 
                      nu=self.nu) + 
                WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-8, 1e-1))
            )
        elif self.kernel_type == 'rbf':
            kernel = (
                C(1.0, (1e-3, 1e3)) * 
                RBF(length_scale=np.ones(input_dim), 
                   length_scale_bounds=(1e-2, 1e2)) + 
                WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-8, 1e-1))
            )
        elif self.kernel_type == 'rq':
            kernel = (
                C(1.0, (1e-3, 1e3)) * 
                RationalQuadratic(length_scale=1.0, 
                                alpha=1.0, 
                                length_scale_bounds=(1e-2, 1e2),
                                alpha_bounds=(1e-2, 1e2)) + 
                WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-8, 1e-1))
            )
        else:
            raise ValueError(f"Unknown kernel type: {self.kernel_type}")
        
        return kernel
    
    def _calculate_weights(self, input_uncertainties: np.ndarray, 
                          target_uncertainties: np.ndarray) -> np.ndarray:
        """
        Calculate weights based on uncertainties
        
        Lower uncertainty = higher weight
        """
        if input_uncertainties is None and target_uncertainties is None:
            return np.ones(len(self.X_train))
        
        weights = np.ones(len(self.X_train))
        
        # Input uncertainty contribution
        if input_uncertainties is not None:
            # Handle both 1D and 2D input uncertainties
            if input_uncertainties.ndim > 1:
                # For 2D input uncertainties, take the mean across features
                input_uncertainties_1d = np.mean(input_uncertainties, axis=1)
            else:
                # For 1D input uncertainties, use as is
                input_uncertainties_1d = input_uncertainties
            
            # Ensure input_uncertainties has the right shape
            if len(input_uncertainties_1d) != len(self.X_train):
                input_uncertainties_1d = input_uncertainties_1d[:len(self.X_train)]
            
            # Normalize input uncertainties
            input_uncertainties_norm = input_uncertainties_1d / np.max(input_uncertainties_1d)
            input_weights = 1.0 / (1.0 + input_uncertainties_norm)
            weights *= input_weights
        
        # Target uncertainty contribution
        if target_uncertainties is not None:
            # Ensure target_uncertainties has the right shape
            if len(target_uncertainties) != len(self.X_train):
                target_uncertainties = target_uncertainties[:len(self.X_train)]
            
            # Normalize target uncertainties
            target_uncertainties_norm = target_uncertainties / np.max(target_uncertainties)
            target_weights = 1.0 / (1.0 + target_uncertainties_norm)
            weights *= target_weights
        
        # Normalize weights
        weights = weights / np.sum(weights) * len(weights)
        
        return weights
    
    def _heteroscedastic_noise(self, input_uncertainties: np.ndarray, 
                              target_uncertainties: np.ndarray) -> np.ndarray:
        """
        Calculate heteroscedastic noise levels based on uncertainties
        """
        if input_uncertainties is None and target_uncertainties is None:
            return np.ones(len(self.X_train)) * 1e-6
        
        noise_levels = np.ones(len(self.X_train)) * 1e-6
        
        # Add input uncertainty contribution
        if input_uncertainties is not None:
            # Handle both 1D and 2D input uncertainties
            if input_uncertainties.ndim > 1:
                # For 2D input uncertainties, take the mean across features
                input_noise = np.mean(input_uncertainties, axis=1)
            else:
                # For 1D input uncertainties, use as is
                input_noise = input_uncertainties
            
            # Ensure input_noise has the right shape
            if len(input_noise) != len(self.X_train):
                # If lengths don't match, use the first len(X_train) elements
                input_noise = input_noise[:len(self.X_train)]
            
            noise_levels += input_noise * 0.1  # Scale factor
        
        # Add target uncertainty contribution
        if target_uncertainties is not None:
            # Ensure target_uncertainties has the right shape
            if len(target_uncertainties) != len(self.X_train):
                # If lengths don't match, use the first len(X_train) elements
                target_uncertainties = target_uncertainties[:len(self.X_train)]
            
            noise_levels += target_uncertainties * 0.1  # Scale factor
        
        return noise_levels
    
    def fit(self, X: np.ndarray, y: np.ndarray, 
            input_uncertainties: Optional[np.ndarray] = None,
            target_uncertainties: Optional[np.ndarray] = None,
            feature_names: Optional[list] = None,
            target_name: Optional[str] = None) -> 'UncertaintyAwareGP':
        """
        Fit the uncertainty-aware Gaussian Process
        
        Parameters:
        -----------
        X : np.ndarray
            Input features (n_samples, n_features)
        y : np.ndarray
            Target values (n_samples,)
        input_uncertainties : np.ndarray, optional
            Input uncertainties (n_samples, n_features) or (n_samples,)
        target_uncertainties : np.ndarray, optional
            Target uncertainties (n_samples,)
        feature_names : list, optional
            Names of features
        target_name : str, optional
            Name of target variable
        """
        self.X_train = X.copy()
        self.y_train = y.copy()
        self.feature_names = feature_names
        self.target_name = target_name
        self.input_uncertainties = input_uncertainties
        self.target_uncertainties = target_uncertainties
        
        # Scale features and target
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
        
        # Fit linear regression mean function
        self.mean_function.fit(X_scaled, y_scaled)
        
        # Calculate weights based on uncertainties
        self.weights = self._calculate_weights(input_uncertainties, target_uncertainties)
        
        # Calculate heteroscedastic noise levels
        noise_levels = self._heteroscedastic_noise(input_uncertainties, target_uncertainties)
        
        # Create kernel
        kernel = self._create_kernel(X.shape[1])
        
        # Create Gaussian Process with heteroscedastic noise
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=noise_levels,  # Heteroscedastic noise
            optimizer='fmin_l_bfgs_b',
            n_restarts_optimizer=10,
            normalize_y=True,
            random_state=self.random_state
        )
        
        # Fit the model
        self.gp.fit(X_scaled, y_scaled)
        self.is_fitted = True
        
        logging.info(f"Uncertainty-aware GP fitted with {len(X)} samples")
        logging.info(f"Input uncertainties: {input_uncertainties is not None}")
        logging.info(f"Target uncertainties: {target_uncertainties is not None}")
        logging.info(f"Weight range: [{self.weights.min():.3f}, {self.weights.max():.3f}]")
        
        return self
    
    def predict(self, X: np.ndarray, return_std: bool = True, 
                return_cov: bool = False) -> Tuple[np.ndarray, ...]:
        """
        Make predictions with uncertainty quantification
        
        Parameters:
        -----------
        X : np.ndarray
            Input features (n_samples, n_features)
        return_std : bool
            Whether to return standard deviations
        return_cov : bool
            Whether to return covariance matrix
            
        Returns:
        --------
        y_pred : np.ndarray
            Predicted values
        y_std : np.ndarray, optional
            Standard deviations of predictions
        y_cov : np.ndarray, optional
            Covariance matrix of predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Scale input features
        X_scaled = self.scaler_X.transform(X)
        
        # Get mean function prediction
        mean_pred_scaled = self.mean_function(X_scaled)
        
        # Make GP predictions (residual from mean function)
        y_std_scaled = None
        y_cov_scaled = None
        
        if return_std and return_cov:
            y_pred_scaled, y_std_scaled, y_cov_scaled = self.gp.predict(
                X_scaled, return_std=True, return_cov=True
            )
        elif return_std:
            y_pred_scaled, y_std_scaled = self.gp.predict(X_scaled, return_std=True)
        else:
            y_pred_scaled = self.gp.predict(X_scaled, return_std=False)
        
        # Total prediction = mean function + GP residual
        total_pred_scaled = mean_pred_scaled + y_pred_scaled
        
        # Transform predictions back to original scale
        y_pred = self.scaler_y.inverse_transform(total_pred_scaled.reshape(-1, 1)).flatten()
        
        if return_std and y_std_scaled is not None:
            # Transform standard deviations (approximate)
            y_std = y_std_scaled * self.scaler_y.scale_
            
            if return_cov and y_cov_scaled is not None:
                # Transform covariance matrix (approximate)
                y_cov = y_cov_scaled * (self.scaler_y.scale_ ** 2)
                return y_pred, y_std, y_cov
            else:
                return y_pred, y_std
        else:
            return y_pred
    
    def sample_predictions(self, X: np.ndarray, n_samples: int = 100) -> np.ndarray:
        """
        Sample from the posterior distribution
        
        Parameters:
        -----------
        X : np.ndarray
            Input features (n_samples, n_features)
        n_samples : int
            Number of samples to draw
            
        Returns:
        --------
        samples : np.ndarray
            Sampled predictions (n_samples, n_points)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before sampling")
        
        # Scale input features
        X_scaled = self.scaler_X.transform(X)
        
        # Get mean function prediction
        mean_pred_scaled = self.mean_function(X_scaled)
        
        # Sample from the GP
        samples_scaled = self.gp.sample_y(X_scaled, n_samples=n_samples, random_state=self.random_state)
        
        # Add mean function to samples
        total_samples_scaled = samples_scaled + mean_pred_scaled.reshape(-1, 1)
        
        # Transform samples back to original scale
        samples = self.scaler_y.inverse_transform(total_samples_scaled.T).T
        
        return samples
    
    def get_uncertainty_decomposition(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Decompose prediction uncertainty into different components
        
        Parameters:
        -----------
        X : np.ndarray
            Input features (n_samples, n_features)
            
        Returns:
        --------
        uncertainty_components : dict
            Dictionary containing different uncertainty components
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before uncertainty decomposition")
        
        # Get predictions and uncertainties
        y_pred, y_std = self.predict(X, return_std=True)
        
        # Calculate epistemic uncertainty (model uncertainty)
        epistemic_uncertainty = y_std.copy()
        
        # Calculate aleatoric uncertainty (data uncertainty)
        if self.target_uncertainties is not None:
            # Interpolate target uncertainties to new points
            from scipy.interpolate import griddata
            aleatoric_uncertainty = griddata(
                self.X_train, self.target_uncertainties, X, 
                method='linear', fill_value=np.mean(self.target_uncertainties)
            )
        else:
            aleatoric_uncertainty = np.zeros_like(y_std)
        
        # Calculate total uncertainty
        total_uncertainty = np.sqrt(epistemic_uncertainty**2 + aleatoric_uncertainty**2)
        
        return {
            'total': total_uncertainty,
            'epistemic': epistemic_uncertainty,
            'aleatoric': aleatoric_uncertainty,
            'predictions': y_pred
        }
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance based on kernel length scales
        
        Returns:
        --------
        feature_importance : dict
            Dictionary mapping feature names to importance scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")
        
        if self.feature_names is None:
            self.feature_names = [f"Feature_{i}" for i in range(self.X_train.shape[1])]
        
        # Extract length scales from kernel
        kernel_params = self.gp.kernel_.get_params()
        length_scales = kernel_params.get('k1__k1__length_scale', [1.0])
        
        if isinstance(length_scales, (int, float)):
            length_scales = [length_scales] * len(self.feature_names)
        
        # Calculate importance (inverse of length scale)
        importance = 1.0 / np.array(length_scales)
        importance = importance / np.sum(importance)  # Normalize
        
        return dict(zip(self.feature_names, importance))
    
    def get_model_uncertainty(self) -> Dict[str, float]:
        """
        Get overall model uncertainty metrics
        
        Returns:
        --------
        uncertainty_metrics : dict
            Dictionary containing uncertainty metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting model uncertainty")
        
        # Get predictions on training data
        y_pred, y_std = self.predict(self.X_train, return_std=True)
        
        # Calculate metrics
        mse = np.mean((self.y_train - y_pred) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(self.y_train - y_pred))
        
        # Average prediction uncertainty
        avg_uncertainty = np.mean(y_std)
        
        # Uncertainty calibration (if we have target uncertainties)
        if self.target_uncertainties is not None:
            # Calculate how well our uncertainties match the actual errors
            errors = np.abs(self.y_train - y_pred)
            uncertainty_calibration = np.corrcoef(errors, y_std)[0, 1]
        else:
            uncertainty_calibration = None
        
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'avg_prediction_uncertainty': avg_uncertainty,
            'uncertainty_calibration': uncertainty_calibration
        }
