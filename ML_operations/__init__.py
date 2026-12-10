"""
ML Operations Package for Spall Strength Analysis

A comprehensive machine learning package for analyzing spall strength data
with Bayesian Optimization, Gaussian Processes, and advanced visualization.

Author: ML Operations Team
Version: 1.0.0
"""

from .src.main import run_ml_analysis
from .src.enhanced_bayesian_optimization import EnhancedBayesianOptimization
from .src.uncertainty_enhanced_bayesian_optimization import UncertaintyEnhancedBayesianOptimization
from .src.uncertainty_aware_gp import UncertaintyAwareGP
from .src.uncertainty_data_processor import UncertaintyDataProcessor

__version__ = "1.1.0"
__author__ = "ML Operations Team"

__all__ = [
    'run_ml_analysis',
    'EnhancedBayesianOptimization',
    'UncertaintyEnhancedBayesianOptimization',
    'UncertaintyAwareGP',
    'UncertaintyDataProcessor'
]
