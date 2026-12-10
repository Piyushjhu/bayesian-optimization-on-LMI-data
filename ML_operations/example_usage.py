#!/usr/bin/env python3
"""
Example Usage Script for ML Operations Package

This script demonstrates how to use the new modular ML Operations package
for spall strength analysis with Enhanced Bayesian Optimization.
"""
# %%
from pathlib import Path

from ML_operations import run_ml_analysis

def get_user_kernel_selection():
    """Interactive kernel selection for users"""
    
    print("\n🔧 GP Kernel Selection")
    print("=" * 40)
    print("Available kernel types:")
    print("1. linear_matern      - Matern_3/2 with Linear Regression Mean (default)")
    print("2. rbf_linear         - RBF with Linear Regression Mean")
    print("3. matern52_linear    - Matern_5/2 with Linear Regression Mean")
    print("4. rq_linear          - RationalQuadratic with Linear Regression Mean")
    print("5. rbf_matern         - RBF + Matern_3/2 with Linear Regression Mean")
    print("6. pure_rbf           - Pure RBF with Linear Regression Mean")
    print("7. pure_matern        - Pure Matern_3/2 with Linear Regression Mean")
    print("8. custom             - Custom combinations (4 different custom kernels)")
    print("9. all                - Try all kernels (automatic selection)")
    print("0. default            - Use default selection")
    
    while True:
        try:
            choice = input("\nEnter your choice (0-9, or comma-separated numbers like '1,3,5'): ").strip()
            
            if choice == '0' or choice.lower() == 'default':
                return None  # Use default
            
            if choice == '9' or choice.lower() == 'all':
                return ['linear_matern', 'rbf_linear', 'matern52_linear', 'rq_linear', 
                       'rbf_matern', 'pure_rbf', 'pure_matern', 'custom']
            
            # Parse comma-separated choices
            if ',' in choice:
                numbers = [int(x.strip()) for x in choice.split(',')]
            else:
                numbers = [int(choice)]
            
            # Map numbers to kernel types
            kernel_map = {
                1: 'linear_matern',
                2: 'rbf_linear', 
                3: 'matern52_linear',
                4: 'rq_linear',
                5: 'rbf_matern',
                6: 'pure_rbf',
                7: 'pure_matern',
                8: 'custom'
            }
            
            selected_kernels = []
            for num in numbers:
                if num in kernel_map:
                    selected_kernels.append(kernel_map[num])
                else:
                    print(f"⚠️  Invalid choice: {num}")
            
            if selected_kernels:
                print(f"✅ Selected kernels: {selected_kernels}")
                return selected_kernels
            else:
                print("❌ No valid kernels selected. Please try again.")
                
        except ValueError:
            print("❌ Invalid input. Please enter numbers only.")
        except KeyboardInterrupt:
            print("\n\n⚠️  Using default kernel selection.")
            return None

def main():
    """Main function demonstrating package usage"""
    
    print("🚀 ML Operations Package - Example Usage")
    print("=" * 50)
    
    project_dir = Path(__file__).resolve().parents[1]
    data_file = str(project_dir / 'data/copper_spall_aug2025.csv')
    runs_dir = project_dir / 'runs/modular'

    # Get user kernel selection
    selected_kernels = get_user_kernel_selection()
    
    # Example 1: Basic usage with default settings
    print("\n📊 Example 1: Basic Analysis with Default Settings")
    print("-" * 40)
    
    try:
        results = run_ml_analysis(
            data_file=data_file,
            output_dir=str(runs_dir / "example_results"),
            domain_outlier_choice=3,  # Aggressive outlier removal
            batch_size=5,             # 5 experiment suggestions
            generate_visualizations=True,
            save_results=True,
            # Add kernel selection to BO settings
            bo={
                'kernel_types': selected_kernels
            } if selected_kernels else {}
        )
        
        print("✅ Basic analysis completed successfully!")
        print(f"📁 Results saved to: {runs_dir / 'example_results'}")
        
    except Exception as e:
        print(f"❌ Basic analysis failed: {e}")
    
    # Example 2: Conservative outlier detection
    print("\n📊 Example 2: Conservative Outlier Detection")
    print("-" * 40)
    
    try:
        results = run_ml_analysis(
            data_file=data_file,
            output_dir=str(runs_dir / "example_results_conservative"),
            domain_outlier_choice=1,  # Conservative outlier removal
            batch_size=3,             # 3 experiment suggestions
            generate_visualizations=True,
            save_results=True
        )
        
        print("✅ Conservative analysis completed successfully!")
        print(f"📁 Results saved to: {runs_dir / 'example_results_conservative'}")
        
    except Exception as e:
        print(f"❌ Conservative analysis failed: {e}")
    
    # Example 3: Custom configuration
    print("\n📊 Example 3: Custom Configuration")
    print("-" * 40)
    
    try:
        results = run_ml_analysis(
            data_file=data_file,
            output_dir=str(runs_dir / "example_results_custom"),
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
        print(f"📁 Results saved to: {runs_dir / 'example_results_custom'}")
        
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
