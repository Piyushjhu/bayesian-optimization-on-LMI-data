"""
ML Operations Package for Spall Strength Analysis

A comprehensive machine learning package for analyzing spall strength data
with Bayesian Optimization, Gaussian Processes, and advanced visualization.

Author: ML Operations Team
Version: 1.0.0
"""

from .src.main import run_ml_analysis
from .src.enhanced_bayesian_optimization import EnhancedBayesianOptimization

__version__ = "1.0.0"
__author__ = "ML Operations Team"

__all__ = [
    'run_ml_analysis',
    'EnhancedBayesianOptimization'
]
