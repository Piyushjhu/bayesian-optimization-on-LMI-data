"""
Data Processor Module

This module handles data loading, preprocessing, and cleaning for spall strength analysis.
"""
# %%
import pandas as pd
import numpy as np
import logging
from typing import Tuple, List, Optional
from sklearn.preprocessing import StandardScaler
from .outlier_detector import OutlierDetector

class DataProcessor:
    """
    Data processor for spall strength analysis
    
    Handles:
    - Data loading and validation
    - Feature preprocessing (log10 transformation for strain rate)
    - Data cleaning and outlier removal
    - Material-specific data splitting
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.outlier_detector = OutlierDetector(config['outlier'])
        self.scaler = StandardScaler()
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        """Load data from CSV file"""
        try:
            df = pd.read_csv(file_path)
            logging.info(f"Successfully loaded data file: {file_path}")
            logging.info(f"Columns in the dataset: {list(df.columns)}")
            return df
        except Exception as e:
            logging.error(f"Error loading data file: {e}")
            raise
    
    def validate_data(self, df: pd.DataFrame) -> bool:
        """Validate data structure and required columns"""
        required_columns = self.config['analysis'].feature_columns + [self.config['analysis'].target_column]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            logging.error(f"Missing required columns: {missing_columns}")
            return False
        
        # Check for material column
        if 'Material' not in df.columns:
            logging.error("Missing 'Material' column")
            return False
        
        # Check for valid materials
        materials = df['Material'].unique()
        logging.info(f"Unique materials in the dataset: {materials}")
        
        return True
    
    def preprocess_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess features (log10 transformation for strain rate)"""
        df_processed = df.copy()
        
        # Apply log10 transformation to strain rate
        strain_rate_col = "Strain Rate (s^-1)"
        if strain_rate_col in df_processed.columns:
            df_processed[f"log10_{strain_rate_col}"] = np.log10(df_processed[strain_rate_col])
            logging.info(f"Applied log10 transformation to {strain_rate_col}")
        
        return df_processed
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean data by removing invalid values"""
        df_clean = df.copy()
        
        # Remove rows with missing values in required columns
        required_columns = self.config['analysis'].feature_columns + [self.config['analysis'].target_column]
        df_clean = df_clean.dropna(subset=required_columns)
        
        # Remove rows with invalid spall strength values
        target_col = self.config['analysis'].target_column
        df_clean = df_clean[df_clean[target_col] >= 2.0]
        
        # Remove rows with invalid strain rate values
        strain_rate_col = "Strain Rate (s^-1)"
        if strain_rate_col in df_clean.columns:
            df_clean = df_clean[df_clean[strain_rate_col] > 0]
        
        logging.info(f"Data cleaning complete. Removed {len(df) - len(df_clean)} invalid rows")
        return df_clean
    
    def split_by_material(self, df: pd.DataFrame) -> dict:
        """Split data by material"""
        materials = self.config['analysis'].materials
        material_data = {}
        
        for material in materials:
            material_df = df[df['Material'] == material].copy()
            if len(material_df) > 0:
                material_data[material] = material_df
                logging.info(f"{material} material - Cleaned data: {len(material_df)} samples")
            else:
                logging.warning(f"No data found for material: {material}")
        
        return material_data
    
    def extract_features_target(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Extract features and target from dataframe"""
        feature_cols = self.config['analysis'].feature_columns
        target_col = self.config['analysis'].target_column
        
        X = df[feature_cols].values
        y = df[target_col].values
        
        # Apply log10 transformation to strain rate if not already done
        strain_rate_col = "Strain Rate (s^-1)"
        if strain_rate_col in feature_cols:
            strain_rate_idx = feature_cols.index(strain_rate_col)
            X[:, strain_rate_idx] = np.log10(X[:, strain_rate_idx])
        
        # Remove any remaining invalid values
        valid_mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X = X[valid_mask]
        y = y[valid_mask]
        
        return X, y
    
    def remove_outliers(self, X: np.ndarray, y: np.ndarray, material: str) -> Tuple[np.ndarray, np.ndarray]:
        """Remove outliers using the outlier detector"""
        X_clean, y_clean = self.outlier_detector.detect_and_remove_outliers(X, y, material)
        return X_clean, y_clean
    
    def scale_features(self, X: np.ndarray, fit: bool = True) -> np.ndarray:
        """Scale features using StandardScaler"""
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        return X_scaled
    
    def get_feature_ranges(self, X: np.ndarray) -> dict:
        """Get feature ranges for analysis"""
        feature_names = self.config['analysis'].feature_columns
        ranges = {}
        
        for i, feature in enumerate(feature_names):
            if "Strain Rate" in feature:
                # Convert back from log10 for display
                ranges[feature] = [10**X[:, i].min(), 10**X[:, i].max()]
            else:
                ranges[feature] = [X[:, i].min(), X[:, i].max()]
        
        return ranges
    
    def get_target_range(self, y: np.ndarray) -> Tuple[float, float]:
        """Get target range"""
        return y.min(), y.max()
    
    def process_material_data(self, df: pd.DataFrame, material: str) -> dict:
        """Complete processing pipeline for a single material"""
        # Filter material data
        material_df = df[df['Material'] == material].copy()
        
        if len(material_df) == 0:
            logging.warning(f"No data found for material: {material}")
            return None
        
        # Extract features and target
        X, y = self.extract_features_target(material_df)
        
        if len(X) < 5:
            logging.warning(f"Insufficient data for {material}: {len(X)} samples")
            return None
        
        # Remove outliers
        X_clean, y_clean = self.remove_outliers(X, y, material)
        
        if len(X_clean) < 5:
            logging.warning(f"Insufficient data for {material} after outlier removal: {len(X_clean)} samples")
            return None
        
        # Get ranges
        feature_ranges = self.get_feature_ranges(X_clean)
        target_range = self.get_target_range(y_clean)
        
        # Log results
        logging.info(f"{material} - Final dataset: {len(X_clean)} samples, {X_clean.shape[1]} features")
        logging.info(f"{material} - Feature ranges:")
        for feature, (min_val, max_val) in feature_ranges.items():
            logging.info(f"  {feature}: [{min_val:.3f}, {max_val:.3f}]")
        logging.info(f"{material} - Target range: [{target_range[0]:.3f}, {target_range[1]:.3f}] GPa")
        
        return {
            'X': X_clean,
            'y': y_clean,
            'feature_ranges': feature_ranges,
            'target_range': target_range,
            'n_samples': len(X_clean)
        }
    
    def process_all_data(self, file_path: str) -> dict:
        """Complete processing pipeline for all data"""
        # Load data
        df = self.load_data(file_path)
        
        # Validate data
        if not self.validate_data(df):
            raise ValueError("Data validation failed")
        
        # Preprocess features
        df_processed = self.preprocess_features(df)
        
        # Clean data
        df_clean = self.clean_data(df_processed)
        
        # Process each material
        materials = self.config['analysis'].materials
        processed_data = {}
        
        for material in materials:
            material_data = self.process_material_data(df_clean, material)
            if material_data is not None:
                processed_data[material] = material_data
        
        # Process combined data
        X_combined, y_combined = self.extract_features_target(df_clean)
        if len(X_combined) >= 10:  # Minimum for combined analysis
            X_clean_combined, y_clean_combined = self.remove_outliers(X_combined, y_combined, "Combined")
            if len(X_clean_combined) >= 10:
                feature_ranges_combined = self.get_feature_ranges(X_clean_combined)
                target_range_combined = self.get_target_range(y_clean_combined)
                
                processed_data['Combined'] = {
                    'X': X_clean_combined,
                    'y': y_clean_combined,
                    'feature_ranges': feature_ranges_combined,
                    'target_range': target_range_combined,
                    'n_samples': len(X_clean_combined)
                }
        
        return processed_data

# %%
