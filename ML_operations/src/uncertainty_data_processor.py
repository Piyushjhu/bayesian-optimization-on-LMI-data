"""
Uncertainty-Aware Data Processor Module

This module extends the data processor to handle uncertainty information
from error columns in the dataset.
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Dict, Optional, List
from .data_processor import DataProcessor

class UncertaintyDataProcessor(DataProcessor):
    """
    Uncertainty-aware data processor for spall strength analysis
    
    Extends the base DataProcessor to handle:
    - Input uncertainties (strain rate, shock stress errors)
    - Target uncertainties (spall strength errors)
    - Weighted data processing based on uncertainties
    - Uncertainty-aware outlier detection
    """
    
    def __init__(self, config: dict):
        super().__init__(config)
        self.uncertainty_columns = {}
        self.has_uncertainties = False
        
    def detect_uncertainty_columns(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Detect uncertainty/error columns in the dataset
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
            
        Returns:
        --------
        uncertainty_columns : dict
            Dictionary mapping feature/target names to their error columns
        """
        uncertainty_columns = {}
        all_columns = df.columns.tolist()
        
        # Check for target uncertainty
        target_col = self.config['analysis'].target_column
        target_err_col = f"{target_col}_err"
        if target_err_col in all_columns:
            uncertainty_columns['target'] = target_err_col
            logging.info(f"Found target uncertainty column: {target_err_col}")
        
        # Check for feature uncertainties
        feature_uncertainties = {}
        for feature in self.config['analysis'].feature_columns:
            # Try different naming conventions for error columns
            possible_err_cols = [
                f"{feature}_err",
                f"{feature}_error", 
                f"{feature}_std",
                f"{feature}_uncertainty",
                f"err_{feature}",
                f"error_{feature}"
            ]
            
            for err_col in possible_err_cols:
                if err_col in all_columns:
                    feature_uncertainties[feature] = err_col
                    logging.info(f"Found uncertainty column for {feature}: {err_col}")
                    break
        
        if feature_uncertainties:
            uncertainty_columns['features'] = feature_uncertainties
        
        self.uncertainty_columns = uncertainty_columns
        self.has_uncertainties = len(uncertainty_columns) > 0
        
        if self.has_uncertainties:
            logging.info("Uncertainty information detected in dataset")
        else:
            logging.warning("No uncertainty columns detected")
        
        return uncertainty_columns
    
    def validate_uncertainties(self, df: pd.DataFrame) -> bool:
        """
        Validate uncertainty data quality
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
            
        Returns:
        --------
        is_valid : bool
            Whether uncertainty data is valid
        """
        if not self.has_uncertainties:
            return True
        
        # Check target uncertainties
        if 'target' in self.uncertainty_columns:
            target_err_col = self.uncertainty_columns['target']
            target_err = df[target_err_col]
            
            # Check for negative uncertainties
            if (target_err < 0).any():
                logging.warning(f"Found negative uncertainties in {target_err_col}")
                return False
            
            # Check for zero uncertainties (might indicate missing data)
            zero_uncertainties = (target_err == 0).sum()
            if zero_uncertainties > 0:
                logging.warning(f"Found {zero_uncertainties} zero uncertainties in {target_err_col}")
        
        # Check feature uncertainties
        if 'features' in self.uncertainty_columns:
            for feature, err_col in self.uncertainty_columns['features'].items():
                feature_err = df[err_col]
                
                # Check for negative uncertainties
                if (feature_err < 0).any():
                    logging.warning(f"Found negative uncertainties in {err_col}")
                    return False
                
                # Check for zero uncertainties
                zero_uncertainties = (feature_err == 0).sum()
                if zero_uncertainties > 0:
                    logging.warning(f"Found {zero_uncertainties} zero uncertainties in {err_col}")
        
        return True
    
    def extract_uncertainties(self, df: pd.DataFrame) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Extract uncertainty arrays from dataframe
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
            
        Returns:
        --------
        input_uncertainties : np.ndarray, optional
            Input feature uncertainties (n_samples, n_features)
        target_uncertainties : np.ndarray, optional
            Target uncertainties (n_samples,)
        """
        input_uncertainties = None
        target_uncertainties = None
        
        # Extract target uncertainties
        if 'target' in self.uncertainty_columns:
            target_err_col = self.uncertainty_columns['target']
            target_uncertainties = df[target_err_col].values
            
            # Handle missing values
            target_uncertainties = np.where(
                np.isnan(target_uncertainties) | (target_uncertainties <= 0),
                np.median(target_uncertainties[~np.isnan(target_uncertainties) & (target_uncertainties > 0)]),
                target_uncertainties
            )
        
        # Extract input uncertainties
        if 'features' in self.uncertainty_columns:
            feature_uncertainties = []
            feature_names = self.config['analysis'].feature_columns
            
            for feature in feature_names:
                if feature in self.uncertainty_columns['features']:
                    err_col = self.uncertainty_columns['features'][feature]
                    feature_err = df[err_col].values
                    
                    # Handle missing values
                    feature_err = np.where(
                        np.isnan(feature_err) | (feature_err <= 0),
                        np.median(feature_err[~np.isnan(feature_err) & (feature_err > 0)]),
                        feature_err
                    )
                    
                    feature_uncertainties.append(feature_err)
                else:
                    # If no uncertainty column found, use default uncertainty
                    default_uncertainty = np.std(df[feature].values) * 0.1
                    feature_uncertainties.append(np.full(len(df), default_uncertainty))
            
            input_uncertainties = np.column_stack(feature_uncertainties)
        
        return input_uncertainties, target_uncertainties
    
    def calculate_uncertainty_weights(self, input_uncertainties: Optional[np.ndarray],
                                    target_uncertainties: Optional[np.ndarray]) -> np.ndarray:
        """
        Calculate weights based on uncertainties
        
        Parameters:
        -----------
        input_uncertainties : np.ndarray, optional
            Input feature uncertainties
        target_uncertainties : np.ndarray, optional
            Target uncertainties
            
        Returns:
        --------
        weights : np.ndarray
            Sample weights (higher weight for lower uncertainty)
        """
        # Determine the number of samples from uncertainties
        n_samples = 0
        if input_uncertainties is not None:
            n_samples = len(input_uncertainties)
        elif target_uncertainties is not None:
            n_samples = len(target_uncertainties)
        else:
            return np.array([])  # Return empty array if no uncertainties
        
        if input_uncertainties is None and target_uncertainties is None:
            return np.ones(n_samples)
        
        weights = np.ones(n_samples)
        
        # Input uncertainty contribution
        if input_uncertainties is not None:
            # Calculate average input uncertainty per sample
            avg_input_uncertainty = np.mean(input_uncertainties, axis=1)
            input_weights = 1.0 / (1.0 + avg_input_uncertainty / np.mean(avg_input_uncertainty))
            weights *= input_weights
        
        # Target uncertainty contribution
        if target_uncertainties is not None:
            target_weights = 1.0 / (1.0 + target_uncertainties / np.mean(target_uncertainties))
            weights *= target_weights
        
        # Normalize weights
        weights = weights / np.sum(weights) * len(weights)
        
        return weights
    
    def process_material_data_with_uncertainties(self, df: pd.DataFrame, material: str) -> dict:
        """
        Complete processing pipeline for a single material with uncertainties
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        material : str
            Material name
            
        Returns:
        --------
        processed_data : dict
            Dictionary containing processed data and uncertainties
        """
        # Filter material data
        material_df = df[df['Material'] == material].copy()
        
        if len(material_df) == 0:
            logging.warning(f"No data found for material: {material}")
            return None
        
        # Detect uncertainty columns
        self.detect_uncertainty_columns(material_df)
        
        # Validate uncertainties
        if not self.validate_uncertainties(material_df):
            logging.warning(f"Uncertainty validation failed for {material}, proceeding without uncertainties")
            self.has_uncertainties = False
        
        # Extract features and target
        X, y = self.extract_features_target(material_df)
        
        if len(X) < 5:
            logging.warning(f"Insufficient data for {material}: {len(X)} samples")
            return None
        
        # Extract uncertainties
        input_uncertainties, target_uncertainties = self.extract_uncertainties(material_df)
        
        # Remove outliers (uncertainty-aware if possible)
        X_clean, y_clean = self.remove_outliers(X, y, material)
        
        # Clean uncertainties accordingly
        if input_uncertainties is not None:
            input_uncertainties_clean = input_uncertainties[:len(X_clean)]
        else:
            input_uncertainties_clean = None
            
        if target_uncertainties is not None:
            target_uncertainties_clean = target_uncertainties[:len(y_clean)]
        else:
            target_uncertainties_clean = None
        
        if len(X_clean) < 5:
            logging.warning(f"Insufficient data for {material} after outlier removal: {len(X_clean)} samples")
            return None
        
        # Calculate uncertainty weights
        uncertainty_weights = self.calculate_uncertainty_weights(
            input_uncertainties_clean, target_uncertainties_clean
        )
        
        # Get ranges
        feature_ranges = self.get_feature_ranges(X_clean)
        target_range = self.get_target_range(y_clean)
        
        # Calculate uncertainty statistics
        uncertainty_stats = self.calculate_uncertainty_statistics(
            input_uncertainties_clean, target_uncertainties_clean
        )
        
        # Log results
        logging.info(f"{material} - Final dataset: {len(X_clean)} samples, {X_clean.shape[1]} features")
        logging.info(f"{material} - Has uncertainties: {self.has_uncertainties}")
        if self.has_uncertainties:
            logging.info(f"{material} - Uncertainty statistics: {uncertainty_stats}")
        logging.info(f"{material} - Feature ranges:")
        for feature, (min_val, max_val) in feature_ranges.items():
            logging.info(f"  {feature}: [{min_val:.3f}, {max_val:.3f}]")
        logging.info(f"{material} - Target range: [{target_range[0]:.3f}, {target_range[1]:.3f}] GPa")
        
        return {
            'X': X_clean,
            'y': y_clean,
            'input_uncertainties': input_uncertainties_clean,
            'target_uncertainties': target_uncertainties_clean,
            'uncertainty_weights': uncertainty_weights,
            'feature_ranges': feature_ranges,
            'target_range': target_range,
            'uncertainty_stats': uncertainty_stats,
            'has_uncertainties': self.has_uncertainties,
            'n_samples': len(X_clean)
        }
    
    def calculate_uncertainty_statistics(self, input_uncertainties: Optional[np.ndarray],
                                       target_uncertainties: Optional[np.ndarray]) -> dict:
        """
        Calculate statistics about uncertainties
        
        Parameters:
        -----------
        input_uncertainties : np.ndarray, optional
            Input feature uncertainties
        target_uncertainties : np.ndarray, optional
            Target uncertainties
            
        Returns:
        --------
        stats : dict
            Dictionary containing uncertainty statistics
        """
        stats = {}
        
        if input_uncertainties is not None:
            stats['input_uncertainty_mean'] = np.mean(input_uncertainties)
            stats['input_uncertainty_std'] = np.std(input_uncertainties)
            stats['input_uncertainty_range'] = [np.min(input_uncertainties), np.max(input_uncertainties)]
            
            # Per-feature statistics
            feature_names = self.config['analysis'].feature_columns
            for i, feature in enumerate(feature_names):
                if i < input_uncertainties.shape[1]:
                    stats[f'{feature}_uncertainty_mean'] = np.mean(input_uncertainties[:, i])
                    stats[f'{feature}_uncertainty_std'] = np.std(input_uncertainties[:, i])
        
        if target_uncertainties is not None:
            stats['target_uncertainty_mean'] = np.mean(target_uncertainties)
            stats['target_uncertainty_std'] = np.std(target_uncertainties)
            stats['target_uncertainty_range'] = [np.min(target_uncertainties), np.max(target_uncertainties)]
        
        return stats
    
    def get_uncertainty_summary(self) -> dict:
        """
        Get summary of uncertainty information
        
        Returns:
        --------
        summary : dict
            Dictionary containing uncertainty summary
        """
        return {
            'has_uncertainties': self.has_uncertainties,
            'uncertainty_columns': self.uncertainty_columns,
            'target_uncertainty_column': self.uncertainty_columns.get('target'),
            'feature_uncertainty_columns': self.uncertainty_columns.get('features', {})
        }
    
    def process_all_data(self, file_path: str) -> dict:
        """Complete processing pipeline for all data with uncertainty handling"""
        # Load data
        df = self.load_data(file_path)
        
        # Validate data
        if not self.validate_data(df):
            raise ValueError("Data validation failed")
        
        # Detect uncertainty columns
        self.detect_uncertainty_columns(df)
        
        # Preprocess features
        df_processed = self.preprocess_features(df)
        
        # Clean data
        df_clean = self.clean_data(df_processed)
        
        # Process each material with uncertainty information
        materials = self.config['analysis'].materials
        processed_data = {}
        
        for material in materials:
            material_data = self.process_material_data_with_uncertainties(df_clean, material)
            if material_data is not None:
                processed_data[material] = material_data
        
        # Process combined data with uncertainty information
        X_combined, y_combined = self.extract_features_target(df_clean)
        if len(X_combined) >= 10:  # Minimum for combined analysis
            X_clean_combined, y_clean_combined = self.remove_outliers(X_combined, y_combined, "Combined")
            if len(X_clean_combined) >= 10:
                # Extract uncertainties for combined data
                input_uncertainties_combined, target_uncertainties_combined = self.extract_uncertainties(df_clean)
                
                # Clean uncertainties accordingly
                if input_uncertainties_combined is not None:
                    input_uncertainties_combined = input_uncertainties_combined[:len(X_clean_combined)]
                if target_uncertainties_combined is not None:
                    target_uncertainties_combined = target_uncertainties_combined[:len(y_clean_combined)]
                
                feature_ranges_combined = self.get_feature_ranges(X_clean_combined)
                target_range_combined = self.get_target_range(y_clean_combined)
                
                # Calculate uncertainty weights for combined data
                uncertainty_weights_combined = self.calculate_uncertainty_weights(
                    input_uncertainties_combined, target_uncertainties_combined
                )
                
                processed_data['Combined'] = {
                    'X': X_clean_combined,
                    'y': y_clean_combined,
                    'input_uncertainties': input_uncertainties_combined,
                    'target_uncertainties': target_uncertainties_combined,
                    'uncertainty_weights': uncertainty_weights_combined,
                    'feature_ranges': feature_ranges_combined,
                    'target_range': target_range_combined,
                    'has_uncertainties': self.has_uncertainties,
                    'n_samples': len(X_clean_combined)
                }
        
        return processed_data
