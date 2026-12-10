"""
PNG Plotter Module

This module handles generation of static PNG plots for publications
using matplotlib for the Enhanced Bayesian Optimization results.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import rcParams
from typing import Dict, Any, List, Tuple
import logging

class PNGPlotter:
    """
    PNG plotter for Enhanced BO static visualizations
    """
    
    def __init__(self, config):
        self.config = config
        self.setup_matplotlib()
        
    def setup_matplotlib(self):
        """Setup matplotlib for publication-quality plots"""
        rcParams['font.size'] = 12
        rcParams['axes.titlesize'] = 14
        rcParams['axes.labelsize'] = 12
        rcParams['xtick.labelsize'] = 10
        rcParams['ytick.labelsize'] = 10
        rcParams['legend.fontsize'] = 10
        rcParams['figure.titlesize'] = 16
        rcParams['savefig.dpi'] = self.config.dpi
        rcParams['savefig.bbox'] = 'tight'
        
    def generate_png_plots(self, processed_data: dict, enhanced_bo_models: dict,
                          suggestions: dict, output_dir: str, timestamp: str):
        """Generate PNG plots for each material"""
        
        print("📊 Generating PNG plots...")
        
        for material, data in processed_data.items():
            if material in enhanced_bo_models:
                self._create_png_plots(
                    material, data, enhanced_bo_models[material],
                    suggestions.get(material, {}), output_dir, timestamp
                )
        
        print("✅ PNG plots generated successfully!")
    
    def generate_individual_png_plots(self, processed_data: dict, enhanced_bo_models: dict,
                                    suggestions: dict, output_dir: str, timestamp: str):
        """Generate individual material PNG plots"""
        
        print("🎯 Generating individual material PNG plots...")
        
        for material, data in processed_data.items():
            if material in enhanced_bo_models:
                self._create_png_plots(
                    material, data, enhanced_bo_models[material],
                    suggestions.get(material, {}), output_dir, timestamp
                )
        
        print("✅ Individual material PNG plots generated successfully!")
    
    def generate_linear_regression_plots(self, processed_data: dict, output_dir: str, timestamp: str):
        """Generate linear regression plots for each material"""
        
        print("📊 Generating Linear Regression plots...")
        
        for material, data in processed_data.items():
            self._create_linear_regression_plots(material, data, output_dir, timestamp)
        
        print("✅ Linear Regression plots generated successfully!")
    
    def _create_linear_regression_plots(self, material: str, data: dict, output_dir: str, timestamp: str):
        """Create linear regression plots for a single material"""
        
        X = data['X']
        y = data['y']
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=self.config.figure_size)
        fig.suptitle(f'{material} Material - Linear Regression Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Linear Regression - Spall Strength vs Strain Rate
        ax1 = axes[0, 0]
        self._plot_linear_regression_strain_rate(ax1, X, y, material)
        
        # Plot 2: Linear Regression - Spall Strength vs Shock Stress
        ax2 = axes[0, 1]
        self._plot_linear_regression_shock_stress(ax2, X, y, material)
        
        # Plot 3: Multiple Linear Regression
        ax3 = axes[1, 0]
        self._plot_multiple_linear_regression(ax3, X, y, material)
        
        # Plot 4: Residuals Analysis
        ax4 = axes[1, 1]
        self._plot_residuals_analysis(ax4, X, y, material)
        
        # Adjust layout
        plt.tight_layout()
        
        # Save plot
        plots_dir = os.path.join(output_dir, 'png_plots')
        os.makedirs(plots_dir, exist_ok=True)
        plot_file = os.path.join(plots_dir, f'{material.lower()}_linear_regression_{timestamp}.png')
        plt.savefig(plot_file, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"  ✅ {material} Linear Regression plots saved: {plot_file}")
    
    def _create_png_plots(self, material: str, data: dict, enhanced_bo,
                         material_suggestions: dict, output_dir: str, timestamp: str):
        """Create PNG plots for a single material"""
        
        X = data['X']
        y = data['y']
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=self.config.figure_size)
        fig.suptitle(f'{material} Material - Enhanced BO Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Spall Strength vs Strain Rate
        ax1 = axes[0, 0]
        self._plot_strain_rate_vs_spall_strength(ax1, X, y, enhanced_bo, material_suggestions, material)
        
        # Plot 2: Spall Strength vs Shock Stress
        ax2 = axes[0, 1]
        self._plot_shock_stress_vs_spall_strength(ax2, X, y, enhanced_bo, material_suggestions, material)
        
        # Plot 3: Strain Rate vs Shock Stress (scatter)
        ax3 = axes[1, 0]
        self._plot_strain_rate_vs_shock_stress(ax3, X, y, material_suggestions, material)
        
        # Plot 4: GP Performance and Uncertainty
        ax4 = axes[1, 1]
        self._plot_gp_performance(ax4, X, y, enhanced_bo, material)
        
        # Adjust layout
        plt.tight_layout()
        
        # Save plot
        plots_dir = os.path.join(output_dir, 'png_plots')
        os.makedirs(plots_dir, exist_ok=True)
        plot_file = os.path.join(plots_dir, f'{material.lower()}_gp_trends_{timestamp}.png')
        plt.savefig(plot_file, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"  ✅ {material} PNG plots saved: {plot_file}")
    
    def _plot_strain_rate_vs_spall_strength(self, ax, X, y, enhanced_bo, material_suggestions, material):
        """Plot spall strength vs strain rate with GP trend"""
        
        # Plot data points
        ax.scatter(10**X[:, 0], y, c='blue', alpha=0.7, s=50, label='Data Points')
        
        # Create trend line
        x1_sorted = np.sort(X[:, 0])
        x1_trend = np.column_stack([x1_sorted, np.mean(X[:, 1]) * np.ones_like(x1_sorted)])
        y_trend, y_std_trend, _, _ = enhanced_bo.predict_ensemble_with_uncertainty(x1_trend)
        
        # Plot GP trend
        ax.plot(10**x1_sorted, y_trend, 'r-', linewidth=3, label='GP Trend')
        
        # Plot uncertainty bands
        ax.fill_between(10**x1_sorted, 
                       y_trend - 2*y_std_trend, 
                       y_trend + 2*y_std_trend, 
                       alpha=0.3, color='red', label='±2σ Uncertainty')
        
        # Add suggested experiments if available
        if material_suggestions and 'suggestions' in material_suggestions:
            suggestions = material_suggestions['suggestions']
            acq_values = material_suggestions['acq_values']
            y_suggestions, _, _, _ = enhanced_bo.predict_ensemble_with_uncertainty(suggestions)
            
            ax.scatter(10**suggestions[:, 0], y_suggestions, 
                      c='red', marker='D', s=100, edgecolors='black', linewidth=2,
                      label='Suggested Experiments')
            
            # Add experiment labels
            for i, (s, y_pred, acq) in enumerate(zip(suggestions, y_suggestions, acq_values)):
                ax.annotate(f'Exp {i+1}\nAcq: {acq:.3f}', 
                           (10**s[0], y_pred), 
                           xytext=(10, 10), textcoords='offset points',
                           fontsize=8, ha='left', va='bottom')
        
        ax.set_xlabel('Strain Rate (s⁻¹)')
        ax.set_ylabel('Spall Strength (GPa)')
        ax.set_xscale('log')
        ax.set_title(f'{material} - Spall Strength vs Strain Rate')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_shock_stress_vs_spall_strength(self, ax, X, y, enhanced_bo, material_suggestions, material):
        """Plot spall strength vs shock stress with GP trend"""
        
        # Plot data points
        ax.scatter(X[:, 1], y, c='green', alpha=0.7, s=50, label='Data Points')
        
        # Create trend line
        x2_sorted = np.sort(X[:, 1])
        x2_trend = np.column_stack([np.mean(X[:, 0]) * np.ones_like(x2_sorted), x2_sorted])
        y_trend, y_std_trend, _, _ = enhanced_bo.predict_ensemble_with_uncertainty(x2_trend)
        
        # Plot GP trend
        ax.plot(x2_sorted, y_trend, 'orange', linewidth=3, label='GP Trend')
        
        # Plot uncertainty bands
        ax.fill_between(x2_sorted, 
                       y_trend - 2*y_std_trend, 
                       y_trend + 2*y_std_trend, 
                       alpha=0.3, color='orange', label='±2σ Uncertainty')
        
        # Add suggested experiments if available
        if material_suggestions and 'suggestions' in material_suggestions:
            suggestions = material_suggestions['suggestions']
            acq_values = material_suggestions['acq_values']
            y_suggestions, _, _, _ = enhanced_bo.predict_ensemble_with_uncertainty(suggestions)
            
            ax.scatter(suggestions[:, 1], y_suggestions, 
                      c='red', marker='D', s=100, edgecolors='black', linewidth=2,
                      label='Suggested Experiments')
            
            # Add experiment labels
            for i, (s, y_pred, acq) in enumerate(zip(suggestions, y_suggestions, acq_values)):
                ax.annotate(f'Exp {i+1}\nAcq: {acq:.3f}', 
                           (s[1], y_pred), 
                           xytext=(10, 10), textcoords='offset points',
                           fontsize=8, ha='left', va='bottom')
        
        ax.set_xlabel('Shock Stress (GPa)')
        ax.set_ylabel('Spall Strength (GPa)')
        ax.set_title(f'{material} - Spall Strength vs Shock Stress')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_strain_rate_vs_shock_stress(self, ax, X, y, material_suggestions, material):
        """Plot strain rate vs shock stress scatter plot"""
        
        # Create scatter plot colored by spall strength
        scatter = ax.scatter(10**X[:, 0], X[:, 1], c=y, cmap='viridis', 
                           s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
        
        # Add suggested experiments if available
        if material_suggestions and 'suggestions' in material_suggestions:
            suggestions = material_suggestions['suggestions']
            acq_values = material_suggestions['acq_values']
            
            ax.scatter(10**suggestions[:, 0], suggestions[:, 1], 
                      c='red', marker='D', s=100, edgecolors='black', linewidth=2,
                      label='Suggested Experiments')
            
            # Add experiment labels
            for i, (s, acq) in enumerate(zip(suggestions, acq_values)):
                ax.annotate(f'Exp {i+1}\nAcq: {acq:.3f}', 
                           (10**s[0], s[1]), 
                           xytext=(10, 10), textcoords='offset points',
                           fontsize=8, ha='left', va='bottom')
        
        ax.set_xlabel('Strain Rate (s⁻¹)')
        ax.set_ylabel('Shock Stress (GPa)')
        ax.set_xscale('log')
        ax.set_title(f'{material} - Strain Rate vs Shock Stress')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Spall Strength (GPa)')
        
        ax.grid(True, alpha=0.3)
    
    def _plot_gp_performance(self, ax, X, y, enhanced_bo, material):
        """Plot GP performance metrics"""
        
        # Get predictions
        y_pred, y_std, epistemic_unc, aleatoric_unc = enhanced_bo.predict_ensemble_with_uncertainty(X)
        
        # Calculate R² score
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2_score = 1 - (ss_res / ss_tot)
        
        # Calculate RMSE
        rmse = np.sqrt(np.mean((y - y_pred) ** 2))
        
        # Create performance summary
        performance_text = f"""GP Performance Metrics:
        
R² Score: {r2_score:.4f}
RMSE: {rmse:.4f} GPa
Training Samples: {len(y)}
Best Observed: {enhanced_bo.best_y:.4f} GPa
GP Ensemble Size: {len(enhanced_bo.gp_ensemble)}

Uncertainty Analysis:
Mean Total Uncertainty: {np.mean(y_std):.4f} GPa
Mean Epistemic Uncertainty: {np.mean(epistemic_unc):.4f} GPa
Mean Aleatoric Uncertainty: {np.mean(aleatoric_unc):.4f} GPa

Data Statistics:
Spall Strength Range: {y.min():.3f} - {y.max():.3f} GPa
Strain Rate Range: {10**X[:, 0].min():.2e} - {10**X[:, 0].max():.2e} s⁻¹
Shock Stress Range: {X[:, 1].min():.1f} - {X[:, 1].max():.1f} GPa"""
        
        ax.text(0.05, 0.95, performance_text, transform=ax.transAxes, 
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        ax.set_title(f'{material} - GP Performance Summary')
    
    def create_combined_performance_plot(self, processed_data: dict, enhanced_bo_models: dict,
                                       output_dir: str, timestamp: str):
        """Create combined performance comparison plot"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Enhanced BO Performance Comparison Across Materials', fontsize=16, fontweight='bold')
        
        materials = list(enhanced_bo_models.keys())
        colors = ['blue', 'red', 'green', 'orange']
        
        # Plot 1: R² Scores
        ax1 = axes[0, 0]
        r2_scores = [enhanced_bo_models[mat].evaluate_ensemble() for mat in materials]
        bars1 = ax1.bar(materials, r2_scores, color=colors[:len(materials)], alpha=0.7)
        ax1.set_ylabel('R² Score')
        ax1.set_title('Model Performance (R² Score)')
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, score in zip(bars1, r2_scores):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{score:.3f}', ha='center', va='bottom')
        
        # Plot 2: Best Observed Values
        ax2 = axes[0, 1]
        best_values = [enhanced_bo_models[mat].best_y for mat in materials]
        bars2 = ax2.bar(materials, best_values, color=colors[:len(materials)], alpha=0.7)
        ax2.set_ylabel('Spall Strength (GPa)')
        ax2.set_title('Best Observed Spall Strength')
        ax2.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars2, best_values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        # Plot 3: Sample Sizes
        ax3 = axes[1, 0]
        sample_sizes = [len(processed_data[mat]['y']) for mat in materials]
        bars3 = ax3.bar(materials, sample_sizes, color=colors[:len(materials)], alpha=0.7)
        ax3.set_ylabel('Number of Samples')
        ax3.set_title('Dataset Size')
        ax3.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, size in zip(bars3, sample_sizes):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{size}', ha='center', va='bottom')
        
        # Plot 4: Uncertainty Comparison
        ax4 = axes[1, 1]
        mean_uncertainties = []
        for mat in materials:
            X = processed_data[mat]['X']
            _, y_std, _, _ = enhanced_bo_models[mat].predict_ensemble_with_uncertainty(X)
            mean_uncertainties.append(np.mean(y_std))
        
        bars4 = ax4.bar(materials, mean_uncertainties, color=colors[:len(materials)], alpha=0.7)
        ax4.set_ylabel('Mean Uncertainty (GPa)')
        ax4.set_title('Model Uncertainty')
        ax4.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, unc in zip(bars4, mean_uncertainties):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                    f'{unc:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        # Save plot
        plots_dir = os.path.join(output_dir, 'png_plots')
        os.makedirs(plots_dir, exist_ok=True)
        plot_file = os.path.join(plots_dir, f'combined_performance_comparison_{timestamp}.png')
        plt.savefig(plot_file, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"  ✅ Combined performance plot saved: {plot_file}")
    
    def _plot_linear_regression_strain_rate(self, ax, X, y, material):
        """Plot linear regression for spall strength vs strain rate"""
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import r2_score
        
        # Prepare data for linear regression
        X_lr = X[:, 0].reshape(-1, 1)  # Use log10(strain_rate)
        lr = LinearRegression()
        lr.fit(X_lr, y)
        y_pred = lr.predict(X_lr)
        r2 = r2_score(y, y_pred)
        
        # Plot data points
        ax.scatter(10**X[:, 0], y, c='blue', alpha=0.7, s=50, label='Data Points')
        
        # Plot regression line
        x_sorted = np.sort(X[:, 0])
        y_line = lr.predict(x_sorted.reshape(-1, 1))
        ax.plot(10**x_sorted, y_line, 'r-', linewidth=3, 
               label=f'Linear Fit (R² = {r2:.3f})')
        
        # Add equation
        slope = lr.coef_[0]
        intercept = lr.intercept_
        equation = f'y = {slope:.3f}x + {intercept:.3f}'
        ax.text(0.05, 0.95, equation, transform=ax.transAxes, 
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))
        
        ax.set_xlabel('Strain Rate (s⁻¹)')
        ax.set_ylabel('Spall Strength (GPa)')
        ax.set_xscale('log')
        ax.set_title(f'{material} - Linear Regression: Spall Strength vs Strain Rate')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_linear_regression_shock_stress(self, ax, X, y, material):
        """Plot linear regression for spall strength vs shock stress"""
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import r2_score
        
        # Prepare data for linear regression
        X_lr = X[:, 1].reshape(-1, 1)  # Use shock stress
        lr = LinearRegression()
        lr.fit(X_lr, y)
        y_pred = lr.predict(X_lr)
        r2 = r2_score(y, y_pred)
        
        # Plot data points
        ax.scatter(X[:, 1], y, c='green', alpha=0.7, s=50, label='Data Points')
        
        # Plot regression line
        x_sorted = np.sort(X[:, 1])
        y_line = lr.predict(x_sorted.reshape(-1, 1))
        ax.plot(x_sorted, y_line, 'orange', linewidth=3, 
               label=f'Linear Fit (R² = {r2:.3f})')
        
        # Add equation
        slope = lr.coef_[0]
        intercept = lr.intercept_
        equation = f'y = {slope:.3f}x + {intercept:.3f}'
        ax.text(0.05, 0.95, equation, transform=ax.transAxes, 
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))
        
        ax.set_xlabel('Shock Stress (GPa)')
        ax.set_ylabel('Spall Strength (GPa)')
        ax.set_title(f'{material} - Linear Regression: Spall Strength vs Shock Stress')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_multiple_linear_regression(self, ax, X, y, material):
        """Plot multiple linear regression results"""
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import r2_score
        
        # Multiple linear regression
        lr = LinearRegression()
        lr.fit(X, y)
        y_pred = lr.predict(X)
        r2 = r2_score(y, y_pred)
        
        # Plot predicted vs actual
        ax.scatter(y, y_pred, c='purple', alpha=0.7, s=50, label='Data Points')
        
        # Plot perfect prediction line
        min_val = min(y.min(), y_pred.min())
        max_val = max(y.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, 
               label='Perfect Prediction')
        
        # Add R² score
        ax.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax.transAxes, 
               fontsize=12, verticalalignment='top', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.8))
        
        ax.set_xlabel('Actual Spall Strength (GPa)')
        ax.set_ylabel('Predicted Spall Strength (GPa)')
        ax.set_title(f'{material} - Multiple Linear Regression: Predicted vs Actual')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_residuals_analysis(self, ax, X, y, material):
        """Plot residuals analysis for linear regression"""
        from sklearn.linear_model import LinearRegression
        
        # Fit multiple linear regression
        lr = LinearRegression()
        lr.fit(X, y)
        y_pred = lr.predict(X)
        residuals = y - y_pred
        
        # Plot residuals
        ax.scatter(y_pred, residuals, c='brown', alpha=0.7, s=50, label='Residuals')
        
        # Add horizontal line at zero
        ax.axhline(y=0, color='r', linestyle='--', linewidth=2, label='Zero Line')
        
        # Add statistics
        mean_residual = np.mean(residuals)
        std_residual = np.std(residuals)
        stats_text = f'Mean: {mean_residual:.4f}\nStd: {std_residual:.4f}'
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', alpha=0.8))
        
        ax.set_xlabel('Predicted Spall Strength (GPa)')
        ax.set_ylabel('Residuals (GPa)')
        ax.set_title(f'{material} - Residuals Analysis')
        ax.legend()
        ax.grid(True, alpha=0.3)
