"""
Main Module for ML Operations Package

This module contains the main run function that orchestrates the entire
spall strength analysis pipeline.
"""

import os
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Optional

from .enhanced_bayesian_optimization import EnhancedBayesianOptimization
from .uncertainty_enhanced_bayesian_optimization import UncertaintyEnhancedBayesianOptimization
from .data_processor import DataProcessor
from .uncertainty_data_processor import UncertaintyDataProcessor
from .visualization_wrapper import VisualizationWrapper
from ..visualization.plot_generator import PlotGenerator
from ..config.config import get_config, update_config

def run_ml_analysis(
    data_file: str = "spall_data.csv",
    output_dir: str = "plots_representation_v_1",
    domain_outlier_choice: int = 3,
    batch_size: int = 5,
    generate_visualizations: bool = True,
    save_results: bool = True,
    **kwargs
) -> Dict[str, Any]:
    """
    Main function to run the complete ML analysis pipeline
    
    Parameters:
    -----------
    data_file : str
        Path to the CSV data file
    output_dir : str
        Directory to save results and plots
    domain_outlier_choice : int
        Domain outlier detection aggressiveness:
        1 = Conservative (2×std)
        2 = Moderate (1.5×std) 
        3 = Aggressive (1×std)
        4 = Very Aggressive (85th percentile)
        5 = Custom
    batch_size : int
        Number of experiment suggestions to generate
    generate_visualizations : bool
        Whether to generate plots and visualizations
    save_results : bool
        Whether to save results to files
    **kwargs
        Additional configuration parameters
    
    Returns:
    --------
    dict
        Dictionary containing all analysis results
    """
    
    # Setup logging
    setup_logging(os.path.join(output_dir, "logs"))
    
    # Get configuration
    config = get_config()
    
    # Update configuration with user parameters
    config = update_config(config, **kwargs)
    config['outlier'].domain_outlier_choice = domain_outlier_choice
    config['bo'].batch_size = batch_size
    config['analysis'].data_file = data_file
    config['analysis'].output_dir = output_dir
    config['analysis'].run_visualization = generate_visualizations
    config['analysis'].save_results = save_results
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("🚀 Starting Enhanced Bayesian Optimization Analysis")
    print("=" * 60)
    print(f"📁 Data file: {data_file}")
    print(f"📁 Output directory: {output_dir}")
    print(f"🔍 Domain outlier detection: {get_outlier_choice_name(domain_outlier_choice)}")
    print(f"🎯 Batch size: {batch_size}")
    print("=" * 60)
    
    try:
        # Initialize components
        plot_generator = PlotGenerator(config)
        
        # First, check if uncertainty data exists
        print("\n📊 Checking for uncertainty information...")
        temp_processor = UncertaintyDataProcessor(config)
        temp_processed_data = temp_processor.process_all_data(data_file)
        uncertainty_summary = temp_processor.get_uncertainty_summary()
        
        # Choose appropriate processor and BO model based on uncertainty availability
        if uncertainty_summary['has_uncertainties']:
            print(f"✅ Uncertainty information detected:")
            if uncertainty_summary['target_uncertainty_column']:
                print(f"   • Target uncertainty: {uncertainty_summary['target_uncertainty_column']}")
            if uncertainty_summary['feature_uncertainty_columns']:
                print(f"   • Feature uncertainties: {list(uncertainty_summary['feature_uncertainty_columns'].values())}")
            
            # Use uncertainty-aware components
            data_processor = UncertaintyDataProcessor(config)
            processed_data = data_processor.process_all_data(data_file)
            print("\n🔬 Running Uncertainty-Enhanced Bayesian Optimization...")
        else:
            print("⚠️  No uncertainty information detected - proceeding with standard analysis")
            
            # Use standard components
            data_processor = DataProcessor(config)
            processed_data = data_processor.process_all_data(data_file)
            print("\n🔬 Running Standard Bayesian Optimization...")
        
        if not processed_data:
            raise ValueError("No valid data found after processing")
        enhanced_bo_models = {}
        suggestions = {}
        
        for material, data in processed_data.items():
            if material == 'Combined':
                continue  # Skip combined data for now
                
            print(f"\n{'='*20} {material.upper()} MATERIAL {'='*20}")
            
            # Choose appropriate BO model based on uncertainty availability
            if uncertainty_summary['has_uncertainties']:
                # Initialize Uncertainty-Enhanced BO
                enhanced_bo = UncertaintyEnhancedBayesianOptimization(
                    acquisition_functions=config['bo'].acquisition_functions,
                    batch_size=config['bo'].batch_size,
                    constraint_handling=config['bo'].constraint_handling,
                    physics_informed=config['bo'].use_physics_constraints,
                    adaptive_exploration=config['bo'].adaptive_exploration,
                    uncertainty_weighting=True,
                    random_state=42
                )
                
                # Fit the model with uncertainty information
                enhanced_bo.fit(
                    data['X'], 
                    data['y'],
                    input_uncertainties=data.get('input_uncertainties'),
                    target_uncertainties=data.get('target_uncertainties'),
                    feature_names=config['analysis'].feature_columns,
                    target_name=config['analysis'].target_column,
                    kernel_types=getattr(config['bo'], 'kernel_types', None)
                )
            else:
                # Initialize Standard BO
                enhanced_bo = EnhancedBayesianOptimization(
                    acquisition_functions=config['bo'].acquisition_functions,
                    batch_size=config['bo'].batch_size,
                    constraint_handling=config['bo'].constraint_handling,
                    physics_informed=config['bo'].use_physics_constraints,
                    adaptive_exploration=config['bo'].adaptive_exploration,
                    random_state=42
                )
                
                # Fit the model without uncertainty information
                enhanced_bo.fit(
                    data['X'], 
                    data['y'],
                    feature_names=config['analysis'].feature_columns,
                    target_name=config['analysis'].target_column,
                    kernel_types=getattr(config['bo'], 'kernel_types', None)
                )
            
            # Generate experiment suggestions
            bounds = get_material_bounds(data['feature_ranges'])
            material_suggestions, acq_values = enhanced_bo.suggest_batch_experiments(bounds)
            
            # Store results
            enhanced_bo_models[material] = enhanced_bo
            suggestions[material] = {
                'suggestions': material_suggestions,
                'acq_values': acq_values
            }
            
            # Save results if requested
            if save_results:
                save_material_results(material, enhanced_bo, material_suggestions, 
                                   acq_values, output_dir)
        
        # Generate visualizations if requested
        if generate_visualizations:
            print("\n📊 Generating visualizations...")
            
            # Use appropriate models for visualization
            if uncertainty_summary['has_uncertainties']:
                # Wrap uncertainty-aware models for visualization compatibility
                wrapped_bo_models = {}
                for material, bo_model in enhanced_bo_models.items():
                    wrapped_bo_models[material] = VisualizationWrapper(bo_model)
                
                plot_generator.generate_all_plots(
                    processed_data, wrapped_bo_models, suggestions, output_dir
                )
            else:
                # Use standard models directly
                plot_generator.generate_all_plots(
                    processed_data, enhanced_bo_models, suggestions, output_dir
                )
            
            plot_generator.generate_material_specific_plots(
                processed_data, enhanced_bo_models, suggestions, output_dir
            )
            
            plot_generator.generate_combined_plots(
                processed_data, enhanced_bo_models, suggestions, output_dir
            )
        
        # Save results summary
        if save_results:
            plot_generator.save_results_summary(
                processed_data, enhanced_bo_models, suggestions, output_dir
            )
        
        # Print final summary
        print_final_summary(processed_data, enhanced_bo_models, suggestions, output_dir, save_results)
        
        # Return results
        results = {
            'processed_data': processed_data,
            'enhanced_bo_models': enhanced_bo_models,
            'suggestions': suggestions,
            'config': config,
            'timestamp': datetime.now().isoformat()
        }
        
        print("\n✅ Analysis completed successfully!")
        return results
        
    except Exception as e:
        logging.error(f"Error in analysis: {e}")
        print(f"\n❌ Analysis failed: {e}")
        raise

def setup_logging(log_dir="logs"):
    """Setup logging configuration"""
    os.makedirs(log_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'analysis_log_{timestamp}.txt')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

def get_material_bounds(feature_ranges: dict) -> list:
    """Get material bounds for BO"""
    bounds = []
    for feature, (min_val, max_val) in feature_ranges.items():
        if "Strain Rate" in feature:
            # Convert to log10 scale
            bounds.append([np.log10(min_val), np.log10(max_val)])
        else:
            bounds.append([min_val, max_val])
    return bounds

def get_outlier_choice_name(choice: int) -> str:
    """Get human-readable name for outlier choice"""
    choices = {
        1: "Conservative (2×std)",
        2: "Moderate (1.5×std)",
        3: "Aggressive (1×std)",
        4: "Very Aggressive (85th percentile)",
        5: "Custom"
    }
    return choices.get(choice, "Unknown")

def save_material_results(material: str, enhanced_bo, suggestions: np.ndarray, 
                         acq_values: np.ndarray, output_dir: str):
    """Save material-specific results"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    bo_dir = os.path.join(output_dir, 'enhanced_bayesian_optimization')
    os.makedirs(bo_dir, exist_ok=True)
    
    # Save experiment suggestions
    suggestions_df = pd.DataFrame({
        'Material': [material] * len(suggestions),
        'Experiment_ID': [f'{material}_EXP_{i+1:03d}' for i in range(len(suggestions))],
        'log10_Strain_Rate': suggestions[:, 0],
        'Strain_Rate_s-1': [10**x for x in suggestions[:, 0]],
        'Shock_Stress_GPa': suggestions[:, 1],
        'Ensemble_Acquisition': acq_values
    })
    
    # Add uncertainty-aware predictions if available
    if hasattr(enhanced_bo, 'predict'):
        try:
            y_pred, y_std = enhanced_bo.predict(suggestions, return_std=True)
            suggestions_df['Predicted_Spall_Strength_GPa'] = y_pred
            suggestions_df['Prediction_Uncertainty_GPa'] = y_std
            
            # Add uncertainty decomposition if available
            if hasattr(enhanced_bo, 'get_uncertainty_analysis'):
                uncertainty_analysis = enhanced_bo.get_uncertainty_analysis()
                if 'uncertainty_decomposition' in uncertainty_analysis:
                    decomp = uncertainty_analysis['uncertainty_decomposition']
                    suggestions_df['Epistemic_Uncertainty_GPa'] = decomp['epistemic']
                    suggestions_df['Aleatoric_Uncertainty_GPa'] = decomp['aleatoric']
        except Exception as e:
            logging.warning(f"Could not add uncertainty predictions for {material}: {e}")
    
    suggestions_file = os.path.join(bo_dir, f'{material.lower()}_enhanced_bo_suggestions_{timestamp}.csv')
    suggestions_df.to_csv(suggestions_file, index=False)
    
    # Save performance summary
    performance_data = {
        'Material': [material],
        'Best_Observed_GPa': [enhanced_bo.best_y],
        'Training_Samples': [len(enhanced_bo.y_train)],
        'GP_Ensemble_Size': [len(enhanced_bo.gp_ensemble)],
        'Timestamp': [timestamp]
    }
    
    # Add uncertainty-aware metrics if available
    if hasattr(enhanced_bo, 'get_uncertainty_analysis'):
        try:
            uncertainty_analysis = enhanced_bo.get_uncertainty_analysis()
            performance_data.update({
                'RMSE_GPa': [uncertainty_analysis['model_metrics']['rmse']],
                'MAE_GPa': [uncertainty_analysis['model_metrics']['mae']],
                'Mean_Prediction_Uncertainty_GPa': [uncertainty_analysis['uncertainty_statistics']['mean_prediction_uncertainty']],
                'Uncertainty_CV': [uncertainty_analysis['uncertainty_statistics']['uncertainty_cv']],
                'Has_Input_Uncertainties': [uncertainty_analysis['has_input_uncertainties']],
                'Has_Target_Uncertainties': [uncertainty_analysis['has_target_uncertainties']]
            })
        except Exception as e:
            logging.warning(f"Could not add uncertainty metrics for {material}: {e}")
    
    # Add R² score if available
    if hasattr(enhanced_bo, 'evaluate_ensemble'):
        try:
            performance_data['R2_Score'] = [enhanced_bo.evaluate_ensemble()]
        except:
            performance_data['R2_Score'] = [None]
    
    performance_df = pd.DataFrame(performance_data)
    
    performance_file = os.path.join(bo_dir, f'{material.lower()}_enhanced_bo_performance_{timestamp}.csv')
    performance_df.to_csv(performance_file, index=False)

def print_final_summary(processed_data: dict, enhanced_bo_models: dict, suggestions: dict,
                        output_dir: str, save_results: bool):
    """Print final analysis summary"""
    print("\n" + "="*60)
    print("🎉 ANALYSIS COMPLETE - FINAL SUMMARY")
    print("="*60)
    
    for material, data in processed_data.items():
        if material in enhanced_bo_models:
            model = enhanced_bo_models[material]
            r2_score = model.evaluate_ensemble()
            
            print(f"\n📊 {material.upper()} RESULTS:")
            print(f"  • Samples: {data['n_samples']}")
            print(f"  • R² Score: {r2_score:.4f}")
            print(f"  • Best Observed: {model.best_y:.4f} GPa")
            print(f"  • Experiment Suggestions: {len(suggestions[material]['suggestions'])}")
            
            # Show top suggestion
            if len(suggestions[material]['suggestions']) > 0:
                top_suggestion = suggestions[material]['suggestions'][0]
                strain_rate = 10**top_suggestion[0]
                shock_stress = top_suggestion[1]
                print(f"  • Top Suggestion: Strain Rate = {strain_rate:.2e} s⁻¹, Shock Stress = {shock_stress:.1f} GPa")
    
    if save_results:
        print(f"\n📁 Results saved to: {os.path.join(output_dir, 'enhanced_bayesian_optimization')}")
    print("="*60)
