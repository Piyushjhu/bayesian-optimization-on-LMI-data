"""
Surface Plotter Module

This module handles generation of 3D surface plots and 2D interactive plots
using Plotly for the Enhanced Bayesian Optimization results.
"""

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, Any, List, Tuple
import logging

class SurfacePlotter:
    """
    Surface plotter for Enhanced BO visualization
    """
    
    def __init__(self, config):
        self.config = config
        
    def generate_3d_surfaces(self, processed_data: dict, enhanced_bo_models: dict,
                           suggestions: dict, output_dir: str, timestamp: str):
        """Generate 3D surface plots for each material"""
        
        print("🎨 Generating 3D surface plots...")
        
        for material, data in processed_data.items():
            if material in enhanced_bo_models:
                self._create_3d_surface_plot(
                    material, data, enhanced_bo_models[material], 
                    suggestions.get(material, {}), output_dir, timestamp
                )
        
        print("✅ 3D surface plots generated successfully!")
    
    def generate_2d_plots(self, processed_data: dict, enhanced_bo_models: dict,
                         suggestions: dict, output_dir: str, timestamp: str):
        """Generate 2D interactive plots for each material"""
        
        print("📊 Generating 2D interactive plots...")
        
        for material, data in processed_data.items():
            if material in enhanced_bo_models:
                self._create_2d_plots(
                    material, data, enhanced_bo_models[material],
                    suggestions.get(material, {}), output_dir, timestamp
                )
        
        print("✅ 2D interactive plots generated successfully!")
    
    def generate_individual_surfaces(self, processed_data: dict, enhanced_bo_models: dict,
                                   suggestions: dict, output_dir: str, timestamp: str):
        """Generate individual material surface plots"""
        
        print("🎯 Generating individual material surface plots...")
        
        for material, data in processed_data.items():
            if material in enhanced_bo_models:
                self._create_3d_surface_plot(
                    material, data, enhanced_bo_models[material],
                    suggestions.get(material, {}), output_dir, timestamp
                )
                self._create_2d_plots(
                    material, data, enhanced_bo_models[material],
                    suggestions.get(material, {}), output_dir, timestamp
                )
        
        print("✅ Individual material surface plots generated successfully!")
    
    def generate_combined_surface(self, processed_data: dict, enhanced_bo_models: dict,
                                suggestions: dict, output_dir: str, timestamp: str):
        """Generate combined material surface plot"""
        
        print("🔄 Generating combined material surface plot...")
        
        # Create combined 3D surface plot
        self._create_combined_3d_surface(
            processed_data, enhanced_bo_models, suggestions, output_dir, timestamp
        )
        
        print("✅ Combined material surface plot generated successfully!")
    
    def _create_3d_surface_plot(self, material: str, data: dict, enhanced_bo, 
                               material_suggestions: dict, output_dir: str, timestamp: str):
        """Create 3D surface plot for a single material"""
        
        X = data['X']
        y = data['y']
        
        # Create meshgrid for surface plotting
        x1_min, x1_max = X[:, 0].min(), X[:, 0].max()
        x2_min, x2_max = X[:, 1].min(), X[:, 1].max()
        
        # Extend bounds slightly for better visualization
        x1_range = x1_max - x1_min
        x2_range = x2_max - x2_min
        x1_min -= 0.1 * x1_range
        x1_max += 0.1 * x1_range
        x2_min -= 0.1 * x2_range
        x2_max += 0.1 * x2_range
        
        # Create meshgrid
        x1_mesh, x2_mesh = np.meshgrid(
            np.linspace(x1_min, x1_max, 50),
            np.linspace(x2_min, x2_max, 50)
        )
        
        # Flatten for prediction
        X_mesh = np.column_stack([x1_mesh.ravel(), x2_mesh.ravel()])
        
        # Get predictions
        y_pred, y_std, _, _ = enhanced_bo.predict_ensemble_with_uncertainty(X_mesh)
        y_pred = y_pred.reshape(x1_mesh.shape)
        y_std = y_std.reshape(x1_mesh.shape)
        
        # Create 3D surface plot
        fig = go.Figure()
        
        # Add surface
        fig.add_trace(go.Surface(
            x=10**x1_mesh,  # Convert back to linear scale for strain rate
            y=x2_mesh,
            z=y_pred,
            colorscale='viridis',
            opacity=0.8,
            name=f'{material} GP Surface',
            showscale=True,
            colorbar=dict(title="Spall Strength (GPa)")
        ))
        
        # Add data points
        fig.add_trace(go.Scatter3d(
            x=10**X[:, 0],  # Convert back to linear scale
            y=X[:, 1],
            z=y,
            mode='markers',
            marker=dict(
                size=8,
                color=y,
                colorscale='viridis',
                colorbar=dict(title="Spall Strength (GPa)")
            ),
            name=f'{material} Data Points',
            text=[f'Strain Rate: {10**x[0]:.2e} s⁻¹<br>Shock Stress: {x[1]:.1f} GPa<br>Spall Strength: {y_val:.3f} GPa' 
                  for x, y_val in zip(X, y)],
            hovertemplate='%{text}<extra></extra>'
        ))
        
        # Add suggested experiments if available
        if material_suggestions and 'suggestions' in material_suggestions:
            suggestions = material_suggestions['suggestions']
            acq_values = material_suggestions['acq_values']
            
            # Get predictions for suggestions
            y_suggestions, _, _, _ = enhanced_bo.predict_ensemble_with_uncertainty(suggestions)
            
            fig.add_trace(go.Scatter3d(
                x=10**suggestions[:, 0],  # Convert back to linear scale
                y=suggestions[:, 1],
                z=y_suggestions,
                mode='markers',
                marker=dict(
                    size=12,
                    symbol='diamond',
                    color='red',
                    line=dict(color='black', width=2)
                ),
                name=f'{material} Suggested Experiments',
                text=[f'Experiment {i+1}<br>Strain Rate: {10**s[0]:.2e} s⁻¹<br>Shock Stress: {s[1]:.1f} GPa<br>Predicted: {y_pred:.3f} GPa<br>Acquisition: {acq:.4f}' 
                      for i, (s, y_pred, acq) in enumerate(zip(suggestions, y_suggestions, acq_values))],
                hovertemplate='%{text}<extra></extra>'
            ))
        
        # Update layout
        fig.update_layout(
            title=f'{material} Material - Enhanced BO 3D Surface Plot<br><sub>Gaussian Process (GP) Surface with Data Points and Experiment Suggestions</sub>',
            scene=dict(
                xaxis_title='Strain Rate (s⁻¹)',
                yaxis_title='Shock Stress (GPa)',
                zaxis_title='Spall Strength (GPa)',
                xaxis=dict(type='log'),
                aspectmode='cube'
            ),
            width=1000,
            height=800,
            showlegend=True
        )
        
        # Save plot
        plots_dir = os.path.join(output_dir, '3d_surfaces')
        os.makedirs(plots_dir, exist_ok=True)
        plot_file = os.path.join(plots_dir, f'{material.lower()}_3d_surface_{timestamp}.html')
        fig.write_html(plot_file)
        
        print(f"  ✅ {material} 3D surface plot saved: {plot_file}")
    
    def _create_2d_plots(self, material: str, data: dict, enhanced_bo,
                        material_suggestions: dict, output_dir: str, timestamp: str):
        """Create 2D interactive plots for a single material"""
        
        X = data['X']
        y = data['y']
        
        # Create subplots
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Spall Strength vs Strain Rate', 'Spall Strength vs Shock Stress'),
            specs=[[{"type": "scatter"}, {"type": "scatter"}]]
        )
        
        # Plot 1: Spall Strength vs Strain Rate
        fig.add_trace(
            go.Scatter(
                x=10**X[:, 0],  # Convert back to linear scale
                y=y,
                mode='markers',
                marker=dict(size=8, color='blue'),
                name=f'{material} Data Points',
                text=[f'Strain Rate: {10**x[0]:.2e} s⁻¹<br>Spall Strength: {y_val:.3f} GPa' 
                      for x, y_val in zip(X, y)],
                hovertemplate='%{text}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Add GP trend line for strain rate
        x1_sorted = np.sort(X[:, 0])
        x1_trend = np.column_stack([x1_sorted, np.mean(X[:, 1]) * np.ones_like(x1_sorted)])
        y_trend, y_std_trend, _, _ = enhanced_bo.predict_ensemble_with_uncertainty(x1_trend)
        
        fig.add_trace(
            go.Scatter(
                x=10**x1_sorted,
                y=y_trend,
                mode='lines',
                line=dict(color='red', width=3),
                name=f'{material} GP Trend',
                showlegend=False
            ),
            row=1, col=1
        )
        
        # Add uncertainty bands
        fig.add_trace(
            go.Scatter(
                x=10**x1_sorted,
                y=y_trend + 2*y_std_trend,
                mode='lines',
                line=dict(width=0),
                showlegend=False,
                fillcolor='rgba(255,0,0,0.2)',
                fill='tonexty'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=10**x1_sorted,
                y=y_trend - 2*y_std_trend,
                mode='lines',
                line=dict(width=0),
                fillcolor='rgba(255,0,0,0.2)',
                fill='tonexty',
                name=f'{material} ±2σ Uncertainty'
            ),
            row=1, col=1
        )
        
        # Plot 2: Spall Strength vs Shock Stress
        fig.add_trace(
            go.Scatter(
                x=X[:, 1],
                y=y,
                mode='markers',
                marker=dict(size=8, color='green'),
                name=f'{material} Data Points',
                text=[f'Shock Stress: {x[1]:.1f} GPa<br>Spall Strength: {y_val:.3f} GPa' 
                      for x, y_val in zip(X, y)],
                hovertemplate='%{text}<extra></extra>',
                showlegend=False
            ),
            row=1, col=2
        )
        
        # Add GP trend line for shock stress
        x2_sorted = np.sort(X[:, 1])
        x2_trend = np.column_stack([np.mean(X[:, 0]) * np.ones_like(x2_sorted), x2_sorted])
        y_trend2, y_std_trend2, _, _ = enhanced_bo.predict_ensemble_with_uncertainty(x2_trend)
        
        fig.add_trace(
            go.Scatter(
                x=x2_sorted,
                y=y_trend2,
                mode='lines',
                line=dict(color='orange', width=3),
                name=f'{material} GP Trend',
                showlegend=False
            ),
            row=1, col=2
        )
        
        # Add uncertainty bands
        fig.add_trace(
            go.Scatter(
                x=x2_sorted,
                y=y_trend2 + 2*y_std_trend2,
                mode='lines',
                line=dict(width=0),
                showlegend=False,
                fillcolor='rgba(255,165,0,0.2)',
                fill='tonexty'
            ),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(
                x=x2_sorted,
                y=y_trend2 - 2*y_std_trend2,
                mode='lines',
                line=dict(width=0),
                fillcolor='rgba(255,165,0,0.2)',
                fill='tonexty',
                name=f'{material} ±2σ Uncertainty'
            ),
            row=1, col=2
        )
        
        # Add suggested experiments if available
        if material_suggestions and 'suggestions' in material_suggestions:
            suggestions = material_suggestions['suggestions']
            acq_values = material_suggestions['acq_values']
            y_suggestions, _, _, _ = enhanced_bo.predict_ensemble_with_uncertainty(suggestions)
            
            # Add to strain rate plot
            fig.add_trace(
                go.Scatter(
                    x=10**suggestions[:, 0],
                    y=y_suggestions,
                    mode='markers',
                    marker=dict(size=12, symbol='diamond', color='red', line=dict(color='black', width=2)),
                    name=f'{material} Suggested Experiments',
                    text=[f'Experiment {i+1}<br>Strain Rate: {10**s[0]:.2e} s⁻¹<br>Predicted: {y_pred:.3f} GPa<br>Acquisition: {acq:.4f}' 
                          for i, (s, y_pred, acq) in enumerate(zip(suggestions, y_suggestions, acq_values))],
                    hovertemplate='%{text}<extra></extra>',
                    showlegend=False
                ),
                row=1, col=1
            )
            
            # Add to shock stress plot
            fig.add_trace(
                go.Scatter(
                    x=suggestions[:, 1],
                    y=y_suggestions,
                    mode='markers',
                    marker=dict(size=12, symbol='diamond', color='red', line=dict(color='black', width=2)),
                    name=f'{material} Suggested Experiments',
                    text=[f'Experiment {i+1}<br>Shock Stress: {s[1]:.1f} GPa<br>Predicted: {y_pred:.3f} GPa<br>Acquisition: {acq:.4f}' 
                          for i, (s, y_pred, acq) in enumerate(zip(suggestions, y_suggestions, acq_values))],
                    hovertemplate='%{text}<extra></extra>',
                    showlegend=False
                ),
                row=1, col=2
            )
        
        # Update layout
        fig.update_layout(
            title=f'{material} Material - Enhanced BO 2D Trend Plots<br><sub>Spall Strength vs Strain Rate and Shock Stress with GP Trends and Uncertainty</sub>',
            width=1200,
            height=500,
            showlegend=True
        )
        
        # Update axes
        fig.update_xaxes(title_text="Strain Rate (s⁻¹)", type="log", row=1, col=1)
        fig.update_yaxes(title_text="Spall Strength (GPa)", row=1, col=1)
        fig.update_xaxes(title_text="Shock Stress (GPa)", row=1, col=2)
        fig.update_yaxes(title_text="Spall Strength (GPa)", row=1, col=2)
        
        # Save plot
        plots_dir = os.path.join(output_dir, '2d_plots')
        os.makedirs(plots_dir, exist_ok=True)
        plot_file = os.path.join(plots_dir, f'{material.lower()}_2d_plots_{timestamp}.html')
        fig.write_html(plot_file)
        
        print(f"  ✅ {material} 2D plots saved: {plot_file}")
    
    def _create_combined_3d_surface(self, processed_data: dict, enhanced_bo_models: dict,
                                   suggestions: dict, output_dir: str, timestamp: str):
        """Create combined 3D surface plot for all materials"""
        
        fig = go.Figure()
        
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        # Map basic colors to valid Plotly colorscales
        color_to_colorscale = {
            'blue': 'Blues',
            'red': 'Reds', 
            'green': 'Greens',
            'orange': 'Oranges',
            'purple': 'Purples'
        }
        
        for i, (material, data) in enumerate(processed_data.items()):
            if material not in enhanced_bo_models or material == 'Combined':
                continue
                
            color = colors[i % len(colors)]
            X = data['X']
            y = data['y']
            enhanced_bo = enhanced_bo_models[material]
            
            # Create meshgrid for surface plotting
            x1_min, x1_max = X[:, 0].min(), X[:, 0].max()
            x2_min, x2_max = X[:, 1].min(), X[:, 1].max()
            
            # Extend bounds slightly
            x1_range = x1_max - x1_min
            x2_range = x2_max - x2_min
            x1_min -= 0.1 * x1_range
            x1_max += 0.1 * x1_range
            x2_min -= 0.1 * x2_range
            x2_max += 0.1 * x2_range
            
            # Create meshgrid
            x1_mesh, x2_mesh = np.meshgrid(
                np.linspace(x1_min, x1_max, 30),
                np.linspace(x2_min, x2_max, 30)
            )
            
            # Flatten for prediction
            X_mesh = np.column_stack([x1_mesh.ravel(), x2_mesh.ravel()])
            
            # Get predictions
            y_pred, _, _, _ = enhanced_bo.predict_ensemble_with_uncertainty(X_mesh)
            y_pred = y_pred.reshape(x1_mesh.shape)
            
            # Add surface
            fig.add_trace(go.Surface(
                x=10**x1_mesh,
                y=x2_mesh,
                z=y_pred,
                colorscale=color_to_colorscale.get(color, 'Viridis'),
                opacity=0.6,
                name=f'{material} GP Surface',
                showscale=True,
                colorbar=dict(title=f"{material} Spall Strength (GPa)")
            ))
            
            # Add data points
            fig.add_trace(go.Scatter3d(
                x=10**X[:, 0],
                y=X[:, 1],
                z=y,
                mode='markers',
                marker=dict(size=6, color=color),
                name=f'{material} Data Points',
                text=[f'{material}<br>Strain Rate: {10**x[0]:.2e} s⁻¹<br>Shock Stress: {x[1]:.1f} GPa<br>Spall Strength: {y_val:.3f} GPa' 
                      for x, y_val in zip(X, y)],
                hovertemplate='%{text}<extra></extra>'
            ))
            
            # Add suggested experiments if available
            if material in suggestions and 'suggestions' in suggestions[material]:
                material_suggestions = suggestions[material]['suggestions']
                acq_values = suggestions[material]['acq_values']
                y_suggestions, _, _, _ = enhanced_bo.predict_ensemble_with_uncertainty(material_suggestions)
                
                fig.add_trace(go.Scatter3d(
                    x=10**material_suggestions[:, 0],
                    y=material_suggestions[:, 1],
                    z=y_suggestions,
                    mode='markers',
                    marker=dict(
                        size=10,
                        symbol='diamond',
                        color=color,
                        line=dict(color='black', width=2)
                    ),
                    name=f'{material} Suggested Experiments',
                    text=[f'{material} Exp {i+1}<br>Strain Rate: {10**s[0]:.2e} s⁻¹<br>Shock Stress: {s[1]:.1f} GPa<br>Predicted: {y_pred:.3f} GPa<br>Acquisition: {acq:.4f}' 
                          for i, (s, y_pred, acq) in enumerate(zip(material_suggestions, y_suggestions, acq_values))],
                    hovertemplate='%{text}<extra></extra>'
                ))
        
        # Update layout
        fig.update_layout(
            title='Combined Materials - Enhanced BO 3D Surface Plot<br><sub>Gaussian Process (GP) Surfaces for All Materials with Data Points and Experiment Suggestions</sub>',
            scene=dict(
                xaxis_title='Strain Rate (s⁻¹)',
                yaxis_title='Shock Stress (GPa)',
                zaxis_title='Spall Strength (GPa)',
                xaxis=dict(type='log'),
                aspectmode='cube'
            ),
            width=1200,
            height=800,
            showlegend=True
        )
        
        # Save plot
        plots_dir = os.path.join(output_dir, '3d_surfaces')
        os.makedirs(plots_dir, exist_ok=True)
        plot_file = os.path.join(plots_dir, f'combined_3d_surface_{timestamp}.html')
        fig.write_html(plot_file)
        
        print(f"  ✅ Combined 3D surface plot saved: {plot_file}")
