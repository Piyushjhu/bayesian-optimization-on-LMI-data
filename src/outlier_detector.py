"""
Outlier Detector Module

This module implements comprehensive outlier detection methods including:
- Regression-based outlier detection
- Feature-based outlier detection  
- Domain-based outlier detection using K-Nearest Neighbors
"""

import numpy as np
import logging
from typing import Tuple, Optional
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import NearestNeighbors

class OutlierDetector:
    """
    Comprehensive outlier detector for spall strength data
    
    Methods:
    - Regression-based outlier detection
    - Feature-based outlier detection
    - Domain-based outlier detection (K-NN)
    """
    
    def __init__(self, config):
        self.config = config
        
    def detect_and_remove_outliers(self, X: np.ndarray, y: np.ndarray, material: str) -> Tuple[np.ndarray, np.ndarray]:
        """Main method to detect and remove outliers using all methods"""
        
        # Initialize outlier masks
        feature_outliers = np.zeros(len(X), dtype=bool)
        target_outliers = np.zeros(len(X), dtype=bool)
        range_outliers = np.zeros(len(X), dtype=bool)
        
        # 1. Regression-based outlier detection
        if self.config.use_regression_outliers:
            target_outliers = self._detect_regression_outliers(X, y)
        
        # 2. Feature-based outlier detection
        if self.config.use_feature_outliers:
            feature_outliers = self._detect_feature_outliers(X)
        
        # 3. Domain-based outlier detection
        if self.config.use_domain_outliers:
            range_outliers = self._detect_domain_outliers(X)
        
        # Combine all outlier masks
        all_outliers = feature_outliers | target_outliers | range_outliers
        
        # Remove outliers
        X_clean = X[~all_outliers]
        y_clean = y[~all_outliers]
        
        # Log results
        n_outliers = np.sum(all_outliers)
        n_total = len(X)
        
        print(f"📊 {material} - Comprehensive Outlier Analysis:")
        print(f"  • Total samples: {n_total}")
        print(f"  • Outliers detected: {n_outliers} ({100*n_outliers/n_total:.1f}%)")
        print(f"  • Feature outliers: {np.sum(feature_outliers)}")
        print(f"  • Residual outliers: {np.sum(target_outliers)}")
        print(f"  • Range outliers (isolated): {np.sum(range_outliers)}")
        
        # Get domain outlier detection type
        threshold_type = self._get_threshold_type()
        print(f"  • Domain outlier detection: {threshold_type}")
        
        # Log regression statistics if regression outliers were detected
        if self.config.use_regression_outliers and np.sum(target_outliers) > 0:
            regressor = LinearRegression()
            regressor.fit(X, y)
            print(f"  • Regression R² score: {regressor.score(X, y):.4f}")
            
            y_pred = regressor.predict(X)
            residuals = y - y_pred
            residual_mean = np.mean(residuals)
            residual_std = np.std(residuals)
            print(f"  • Residual statistics: mean={residual_mean:.4f}, std={residual_std:.4f}")
        
        # Log distance statistics if domain outliers were detected
        if self.config.use_domain_outliers and np.sum(range_outliers) > 0:
            n_neighbors = self._get_n_neighbors()
            nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='auto').fit(X)
            distances, _ = nbrs.kneighbors(X)
            avg_distances = np.mean(distances, axis=1)
            
            distance_mean = np.mean(avg_distances)
            distance_std = np.std(avg_distances)
            distance_threshold = self._get_distance_threshold(avg_distances)
            
            print(f"  • Distance statistics: mean={distance_mean:.4f}, std={distance_std:.4f}, threshold={distance_threshold:.4f}")
        
        # Show outlier details
        if n_outliers > 0:
            outlier_indices = np.where(all_outliers)[0]
            print(f"  • Outlier indices: {outlier_indices}")
            print(f"  • Outlier spall strengths: {y[outlier_indices]}")
            
            if self.config.use_regression_outliers:
                regressor = LinearRegression()
                regressor.fit(X, y)
                y_pred = regressor.predict(X)
                residuals = y - y_pred
                print(f"  • Outlier predicted values: {y_pred[outlier_indices]}")
                print(f"  • Outlier residuals: {residuals[outlier_indices]}")
            
            if self.config.use_domain_outliers:
                n_neighbors = self._get_n_neighbors()
                nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='auto').fit(X)
                distances, _ = nbrs.kneighbors(X)
                avg_distances = np.mean(distances, axis=1)
                print(f"  • Outlier avg distances: {avg_distances[outlier_indices]}")
            
            # Show strain rates and shock stresses for outliers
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
        
        print(f"✅ {material} - Outlier removal complete!")
        print(f"  • Cleaned dataset: {len(X_clean)} samples")
        print(f"  • Removed {n_outliers} outliers")
        
        return X_clean, y_clean
    
    def _detect_regression_outliers(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Detect outliers based on regression residuals"""
        # Fit linear regression model to capture the trend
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
        residual_lower = residual_mean - self.config.residual_sigma_threshold * residual_std
        residual_upper = residual_mean + self.config.residual_sigma_threshold * residual_std
        
        # Identify outliers based on residual deviations
        target_outliers = (residuals < residual_lower) | (residuals > residual_upper)
        
        return target_outliers
    
    def _detect_feature_outliers(self, X: np.ndarray) -> np.ndarray:
        """Detect outliers based on individual feature values"""
        # Check for feature outliers (points with extreme feature values)
        X_mean = np.mean(X, axis=0)
        X_std = np.std(X, axis=0)
        X_lower = X_mean - self.config.feature_sigma_threshold * X_std
        X_upper = X_mean + self.config.feature_sigma_threshold * X_std
        feature_outliers = np.any((X < X_lower) | (X > X_upper), axis=1)
        
        return feature_outliers
    
    def _detect_domain_outliers(self, X: np.ndarray) -> np.ndarray:
        """Detect outliers based on domain isolation using K-Nearest Neighbors"""
        # Use k-nearest neighbors to find isolated points
        n_neighbors = self._get_n_neighbors()
        
        nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='auto').fit(X)
        distances, indices = nbrs.kneighbors(X)
        
        # Calculate average distance to k nearest neighbors for each point
        avg_distances = np.mean(distances, axis=1)
        
        # Find points with unusually large average distances (isolated points)
        distance_mean = np.mean(avg_distances)
        distance_std = np.std(avg_distances)
        
        # Set threshold based on user choice
        distance_threshold = self._get_distance_threshold(avg_distances)
        
        # Points with average distance > threshold are considered isolated
        range_outliers = avg_distances > distance_threshold
        
        return range_outliers
    
    def _get_n_neighbors(self) -> int:
        """Get number of neighbors based on aggressiveness setting"""
        choice = self.config.domain_outlier_choice
        if choice in [1, 2, 3]:  # Conservative, Moderate, Aggressive
            return min(self.config.n_neighbors, 5)
        else:  # Very Aggressive or Custom
            return min(self.config.k_neighbors_aggressive, 3)
    
    def _get_distance_threshold(self, avg_distances: np.ndarray) -> float:
        """Get distance threshold based on user choice"""
        choice = self.config.domain_outlier_choice
        distance_mean = np.mean(avg_distances)
        distance_std = np.std(avg_distances)
        
        if choice == 1:  # Conservative
            return distance_mean + 2 * distance_std
        elif choice == 2:  # Moderate
            return distance_mean + 1.5 * distance_std
        elif choice == 3:  # Aggressive
            return distance_mean + 1.0 * distance_std
        elif choice == 4:  # Very Aggressive
            return np.percentile(avg_distances, 85)
        else:  # Custom or fallback
            return distance_mean + 1.5 * distance_std
    
    def _get_threshold_type(self) -> str:
        """Get threshold type description"""
        choice = self.config.domain_outlier_choice
        if choice == 1:
            return "Conservative (2×std)"
        elif choice == 2:
            return "Moderate (1.5×std)"
        elif choice == 3:
            return "Aggressive (1×std)"
        elif choice == 4:
            return "Very Aggressive (85th percentile)"
        else:
            return "Custom"
