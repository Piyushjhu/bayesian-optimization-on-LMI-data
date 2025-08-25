#!/usr/bin/env python3
"""
Example Usage Script for ML Operations Package

This script demonstrates how to use the new modular ML Operations package
for spall strength analysis with Enhanced Bayesian Optimization.
"""
# %%
import sys
import os

# Add the parent directory to the path to import the package
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ML_operations import run_ml_analysis

def main():
    """Main function demonstrating package usage"""
    
    print("🚀 ML Operations Package - Example Usage")
    print("=" * 50)
    
    # Example 1: Basic usage with default settings
    print("\n📊 Example 1: Basic Analysis with Default Settings")
    print("-" * 40)
    
    try:
        results = run_ml_analysis(
            data_file="/Users/piyushwanchoo/Documents/Post_Doc/Papers_at_JHU/Cu_HT_spall/Data_compiler_code/your_combined_filename.csv",
            output_dir="example_results",
            domain_outlier_choice=3,  # Aggressive outlier removal
            batch_size=5,             # 5 experiment suggestions
            generate_visualizations=True,
            save_results=True
        )
        
        print("✅ Basic analysis completed successfully!")
        print(f"📁 Results saved to: example_results/")
        
    except Exception as e:
        print(f"❌ Basic analysis failed: {e}")
    
    # Example 2: Conservative outlier detection
    print("\n📊 Example 2: Conservative Outlier Detection")
    print("-" * 40)
    
    try:
        results = run_ml_analysis(
            data_file="/Users/piyushwanchoo/Documents/Post_Doc/Papers_at_JHU/Cu_HT_spall/Data_compiler_code/your_combined_filename.csv",
            output_dir="example_results_conservative",
            domain_outlier_choice=1,  # Conservative outlier removal
            batch_size=3,             # 3 experiment suggestions
            generate_visualizations=True,
            save_results=True
        )
        
        print("✅ Conservative analysis completed successfully!")
        print(f"📁 Results saved to: example_results_conservative/")
        
    except Exception as e:
        print(f"❌ Conservative analysis failed: {e}")
    
    # Example 3: Custom configuration
    print("\n📊 Example 3: Custom Configuration")
    print("-" * 40)
    
    try:
        results = run_ml_analysis(
            data_file="/Users/piyushwanchoo/Documents/Post_Doc/Papers_at_JHU/Cu_HT_spall/Data_compiler_code/your_combined_filename.csv",
            output_dir="example_results_custom",
            domain_outlier_choice=2,  # Moderate outlier removal
            batch_size=4,             # 4 experiment suggestions
            generate_visualizations=True,
            save_results=True,
            # Custom outlier settings
            outlier={
                'use_regression_outliers': True,
                'use_feature_outliers': True,
                'use_domain_outliers': True,
                'feature_sigma_threshold': 2.5,
                'residual_sigma_threshold': 2.5
            },
            # Custom BO settings
            bo={
                'acquisition_functions': ['ei', 'ucb'],
                'n_candidates': 1500,
                'use_physics_constraints': True
            },
            # Custom visualization settings
            visualization={
                'generate_3d_surfaces': True,
                'generate_2d_plots': True,
                'generate_png_plots': True,
                'figure_size': (20, 8),
                'dpi': 300
            }
        )
        
        print("✅ Custom analysis completed successfully!")
        print(f"📁 Results saved to: example_results_custom/")
        
    except Exception as e:
        print(f"❌ Custom analysis failed: {e}")
    
    print("\n🎉 Example usage completed!")
    print("=" * 50)
    print("📋 Generated Results:")
    print("  • example_results/ - Basic analysis with aggressive outlier removal")
    print("  • example_results_conservative/ - Conservative outlier removal")
    print("  • example_results_custom/ - Custom configuration")
    print("\n📊 Each directory contains:")
    print("  • Enhanced BO experiment suggestions (CSV)")
    print("  • Model performance metrics (CSV)")
    print("  • Interactive 3D surface plots (HTML)")
    print("  • Interactive 2D trend plots (HTML)")
    print("  • Static PNG plots for publications")
    print("  • Analysis summary and logs")

if __name__ == "__main__":
    main()

# %%
