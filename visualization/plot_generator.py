"""
Main Plot Generator Module

This module coordinates all visualization tasks including 3D surfaces, 2D plots, and PNG plots.
"""

import os
import logging
from datetime import datetime
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd

from .surface_plotter import SurfacePlotter
from .png_plotter import PNGPlotter

class PlotGenerator:
    """
    Main plot generator that coordinates all visualization tasks
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.surface_plotter = SurfacePlotter(config['visualization'])
        self.png_plotter = PNGPlotter(config['visualization'])
        
    def generate_all_plots(self, processed_data: dict, enhanced_bo_models: dict, 
                          suggestions: dict, output_dir: str) -> None:
        """Generate all types of plots"""
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        plots_dir = os.path.join(output_dir, 'enhanced_bayesian_optimization')
        os.makedirs(plots_dir, exist_ok=True)
        
        print("📊 Generating Enhanced BO visualizations...")
        
        # Generate 3D surface plots
        if self.config['visualization'].generate_3d_surfaces:
            self.surface_plotter.generate_3d_surfaces(
                processed_data, enhanced_bo_models, suggestions, plots_dir, timestamp
            )
        
        # Generate 2D plots
        if self.config['visualization'].generate_2d_plots:
            self.surface_plotter.generate_2d_plots(
                processed_data, enhanced_bo_models, suggestions, plots_dir, timestamp
            )
        
        # Generate PNG plots
        if self.config['visualization'].generate_png_plots:
            self.png_plotter.generate_png_plots(
                processed_data, enhanced_bo_models, suggestions, plots_dir, timestamp
            )
        
        # Generate Linear Regression plots
        self.png_plotter.generate_linear_regression_plots(
            processed_data, plots_dir, timestamp
        )
        
        print("✅ All visualizations generated successfully!")
        print(f"📁 Results saved to: {plots_dir}")
    
    def generate_material_specific_plots(self, processed_data: dict, enhanced_bo_models: dict,
                                       suggestions: dict, output_dir: str) -> None:
        """Generate material-specific plots"""
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        plots_dir = os.path.join(output_dir, 'enhanced_bayesian_optimization')
        os.makedirs(plots_dir, exist_ok=True)
        
        print("🎯 Generating material-specific plots...")
        
        # Generate individual material surface plots
        self.surface_plotter.generate_individual_surfaces(
            processed_data, enhanced_bo_models, suggestions, plots_dir, timestamp
        )
        
        # Generate individual material PNG plots
        self.png_plotter.generate_individual_png_plots(
            processed_data, enhanced_bo_models, suggestions, plots_dir, timestamp
        )
        
        # Generate Linear Regression plots
        self.png_plotter.generate_linear_regression_plots(
            processed_data, plots_dir, timestamp
        )
        
        print("✅ Material-specific plots generated successfully!")
    
    def generate_combined_plots(self, processed_data: dict, enhanced_bo_models: dict,
                              suggestions: dict, output_dir: str) -> None:
        """Generate combined material plots"""
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        plots_dir = os.path.join(output_dir, 'enhanced_bayesian_optimization')
        os.makedirs(plots_dir, exist_ok=True)
        
        print("🔄 Generating combined material plots...")
        
        # Generate combined surface plot
        self.surface_plotter.generate_combined_surface(
            processed_data, enhanced_bo_models, suggestions, plots_dir, timestamp
        )
        
        print("✅ Combined plots generated successfully!")
    
    def save_results_summary(self, processed_data: dict, enhanced_bo_models: dict,
                           suggestions: dict, output_dir: str) -> None:
        """Save results summary"""
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        plots_dir = os.path.join(output_dir, 'enhanced_bayesian_optimization')
        os.makedirs(plots_dir, exist_ok=True)
        
        # Create results summary
        summary = self._create_results_summary(processed_data, enhanced_bo_models, suggestions)
        
        # Save summary to file
        summary_file = os.path.join(plots_dir, f'analysis_summary_{timestamp}.txt')
        with open(summary_file, 'w') as f:
            f.write(summary)
        
        print(f"📋 Results summary saved to: {summary_file}")
    
    def _create_results_summary(self, processed_data: dict, enhanced_bo_models: dict,
                              suggestions: dict) -> str:
        """Create a comprehensive results summary"""
        
        summary = "=" * 80 + "\n"
        summary += "ENHANCED BAYESIAN OPTIMIZATION ANALYSIS SUMMARY\n"
        summary += "=" * 80 + "\n\n"
        
        summary += f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        # Data summary
        summary += "DATA SUMMARY:\n"
        summary += "-" * 40 + "\n"
        for material, data in processed_data.items():
            summary += f"{material}:\n"
            summary += f"  • Samples: {data['n_samples']}\n"
            summary += f"  • Spall Strength Range: {data['target_range'][0]:.3f} - {data['target_range'][1]:.3f} GPa\n"
            
            for feature, (min_val, max_val) in data['feature_ranges'].items():
                if "Strain Rate" in feature:
                    summary += f"  • Strain Rate Range: {min_val:.2e} - {max_val:.2e} s⁻¹\n"
                else:
                    summary += f"  • {feature} Range: {min_val:.3f} - {max_val:.3f}\n"
            summary += "\n"
        
        # Model performance summary
        summary += "MODEL PERFORMANCE:\n"
        summary += "-" * 40 + "\n"
        for material, model in enhanced_bo_models.items():
            if hasattr(model, 'evaluate_ensemble'):
                r2_score = model.evaluate_ensemble()
                summary += f"{material}:\n"
                summary += f"  • R² Score: {r2_score:.4f}\n"
                summary += f"  • Best Observed: {model.best_y:.4f} GPa\n"
                summary += f"  • GP Ensemble Size: {len(model.gp_ensemble)}\n\n"
        
        # Experiment suggestions summary
        summary += "EXPERIMENT SUGGESTIONS:\n"
        summary += "-" * 40 + "\n"
        for material, material_suggestions in suggestions.items():
            summary += f"{material}:\n"
            for i, (suggestion, acq_val) in enumerate(zip(material_suggestions['suggestions'], 
                                                        material_suggestions['acq_values'])):
                strain_rate = 10**suggestion[0]
                shock_stress = suggestion[1]
                summary += f"  • Experiment {i+1}: Strain Rate = {strain_rate:.2e} s⁻¹, "
                summary += f"Shock Stress = {shock_stress:.1f} GPa, "
                summary += f"Acquisition = {acq_val:.4f}\n"
            summary += "\n"
        
        summary += "=" * 80 + "\n"
        summary += "END OF SUMMARY\n"
        summary += "=" * 80 + "\n"
        
        return summary
