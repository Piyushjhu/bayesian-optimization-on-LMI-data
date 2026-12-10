"""
Visualization Wrapper Module

This module provides a unified interface for visualization that works with both
standard and uncertainty-aware Bayesian optimization modules.
"""

import numpy as np
import logging

class VisualizationWrapper:
    """
    Wrapper class to provide unified visualization interface for both
    standard and uncertainty-aware Bayesian optimization
    """
    
    def __init__(self, enhanced_bo):
        """
        Initialize wrapper with a Bayesian optimization object
        
        Parameters:
        -----------
        enhanced_bo : EnhancedBayesianOptimization or UncertaintyEnhancedBayesianOptimization
            The Bayesian optimization object to wrap
        """
        self.enhanced_bo = enhanced_bo
        self.logger = logging.getLogger(__name__)
    
    def predict_ensemble_with_uncertainty(self, X):
        """
        Unified prediction method that works with both standard and uncertainty-aware BO
        
        Parameters:
        -----------
        X : np.ndarray
            Input features for prediction
            
        Returns:
        --------
        tuple : (mean_pred, total_unc, epistemic_unc, aleatoric_unc)
            Predictions and uncertainty components
        """
        try:
            # Try uncertainty-aware method first
            if hasattr(self.enhanced_bo, 'predict_ensemble_with_uncertainty'):
                return self.enhanced_bo.predict_ensemble_with_uncertainty(X)
            
            # Fall back to standard prediction with uncertainty
            elif hasattr(self.enhanced_bo, 'predict'):
                mean_pred, std_pred = self.enhanced_bo.predict(X, return_std=True)
                # For standard BO, treat all uncertainty as epistemic
                total_unc = std_pred
                epistemic_unc = std_pred
                aleatoric_unc = np.zeros_like(std_pred)
                return mean_pred, total_unc, epistemic_unc, aleatoric_unc
            
            # Final fallback
            else:
                mean_pred = self.enhanced_bo.predict(X)
                total_unc = np.zeros_like(mean_pred)
                epistemic_unc = np.zeros_like(mean_pred)
                aleatoric_unc = np.zeros_like(mean_pred)
                return mean_pred, total_unc, epistemic_unc, aleatoric_unc
                
        except Exception as e:
            self.logger.warning(f"Error in prediction: {e}")
            # Return zeros as fallback
            mean_pred = np.zeros(X.shape[0])
            total_unc = np.zeros(X.shape[0])
            epistemic_unc = np.zeros(X.shape[0])
            aleatoric_unc = np.zeros(X.shape[0])
            return mean_pred, total_unc, epistemic_unc, aleatoric_unc
    
    def evaluate_ensemble(self):
        """
        Unified evaluation method
        """
        if hasattr(self.enhanced_bo, 'evaluate_ensemble'):
            return self.enhanced_bo.evaluate_ensemble()
        else:
            return 0.0  # Default fallback
    
    def get_uncertainty_analysis(self):
        """
        Get uncertainty analysis if available
        """
        if hasattr(self.enhanced_bo, 'get_uncertainty_analysis'):
            return self.enhanced_bo.get_uncertainty_analysis()
        else:
            return {
                'has_input_uncertainties': False,
                'has_target_uncertainties': False,
                'model_metrics': {'rmse': 0.0, 'mae': 0.0},
                'uncertainty_statistics': {
                    'mean_prediction_uncertainty': 0.0,
                    'uncertainty_cv': 0.0
                }
            }
    
    def __getattr__(self, name):
        """
        Delegate all other attributes to the wrapped object
        """
        return getattr(self.enhanced_bo, name)
