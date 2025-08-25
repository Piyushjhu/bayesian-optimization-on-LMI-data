# ML Operations Package

A comprehensive machine learning package for spall strength data analysis with Enhanced Bayesian Optimization, Gaussian Processes, and advanced visualization capabilities.

## 🚀 Features

### 🔬 Enhanced Bayesian Optimization
- **GP Ensemble**: Multiple Gaussian Processes with different noise levels
- **Automatic Kernel Selection**: Cross-validation based kernel optimization
- **Ensemble Acquisition Functions**: EI + UCB + PI + Entropy Search
- **Batch Experiment Suggestions**: Generate 3-5 experiments simultaneously
- **Physics-Informed Constraints**: Domain knowledge integration
- **Adaptive Exploration**: Dynamic parameter adjustment
- **Enhanced Uncertainty Quantification**: Epistemic + Aleatoric uncertainty

### 📊 Advanced Outlier Detection
- **Regression-Based**: Captures data trends before outlier removal
- **Feature-Based**: 2-sigma rule for individual features
- **Domain-Based**: K-Nearest Neighbors for isolated points
- **User-Configurable Aggressiveness**: 5 levels from Conservative to Very Aggressive

### 🎨 Comprehensive Visualization
- **3D Surface Plots**: Interactive GP surfaces with Plotly
- **2D Trend Plots**: Spall strength vs strain rate/shock stress
- **PNG Static Plots**: Publication-ready figures
- **Combined Material Plots**: Multi-material comparison
- **GIF Animations**: Cycling through different views

### ⚙️ Modular Architecture
- **Clean Separation**: Each function in separate modules
- **Configuration-Driven**: Easy parameter customization
- **Extensible Design**: Easy to add new features
- **Comprehensive Logging**: Detailed analysis tracking

## 📁 Package Structure

```
ML_operations/
├── __init__.py                 # Main package initialization
├── requirements.txt            # Dependencies
├── README.md                   # This file
├── config/
│   └── config.py              # Configuration management
├── src/
│   ├── __init__.py            # Source module initialization
│   ├── main.py                # Main run function
│   ├── enhanced_bayesian_optimization.py  # Enhanced BO implementation
│   ├── data_processor.py      # Data loading and preprocessing
│   └── outlier_detector.py    # Outlier detection methods
├── visualization/
│   ├── __init__.py            # Visualization module initialization
│   ├── plot_generator.py      # Main plot coordinator
│   ├── surface_plotter.py     # 3D surface plotting
│   └── png_plotter.py         # Static PNG plotting
└── utils/
    └── (utility functions)
```

## 🛠️ Installation

1. **Clone or download the package**
2. **Install dependencies**:
   ```bash
   pip install -r ML_operations/requirements.txt
   ```

## 📖 Usage

### Basic Usage

```python
from ML_operations import run_ml_analysis

# Run analysis with default settings
results = run_ml_analysis(
    data_file="spall_data.csv",
    output_dir="results",
    domain_outlier_choice=3,  # Aggressive outlier removal
    batch_size=5,             # 5 experiment suggestions
    generate_visualizations=True,
    save_results=True
)
```

### Advanced Usage

```python
from ML_operations import run_ml_analysis

# Custom configuration
results = run_ml_analysis(
    data_file="my_data.csv",
    output_dir="custom_results",
    domain_outlier_choice=2,  # Moderate outlier removal
    batch_size=3,             # 3 experiment suggestions
    generate_visualizations=True,
    save_results=True,
    # Additional parameters
    outlier={
        'use_regression_outliers': True,
        'use_feature_outliers': True,
        'use_domain_outliers': True,
        'feature_sigma_threshold': 2.5,
        'residual_sigma_threshold': 2.5
    },
    bo={
        'acquisition_functions': ['ei', 'ucb'],
        'n_candidates': 3000,
        'use_physics_constraints': True
    },
    visualization={
        'generate_3d_surfaces': True,
        'generate_2d_plots': True,
        'generate_png_plots': True,
        'figure_size': (20, 8),
        'dpi': 300
    }
)
```

### Outlier Detection Options

```python
# Domain outlier detection aggressiveness:
domain_outlier_choice = 1  # Conservative (2×std)
domain_outlier_choice = 2  # Moderate (1.5×std)
domain_outlier_choice = 3  # Aggressive (1×std) - DEFAULT
domain_outlier_choice = 4  # Very Aggressive (85th percentile)
domain_outlier_choice = 5  # Custom
```

## 📊 Output Files

### Generated Files Structure
```
results/
├── enhanced_bayesian_optimization/
│   ├── poly_enhanced_bo_suggestions_YYYYMMDD_HHMMSS.csv
│   ├── nano_enhanced_bo_suggestions_YYYYMMDD_HHMMSS.csv
│   ├── poly_enhanced_bo_performance_YYYYMMDD_HHMMSS.csv
│   ├── nano_enhanced_bo_performance_YYYYMMDD_HHMMSS.csv
│   ├── analysis_summary_YYYYMMDD_HHMMSS.txt
│   ├── 3d_surfaces/
│   │   ├── poly_3d_surface.html
│   │   ├── nano_3d_surface.html
│   │   └── combined_3d_surface.html
│   ├── 2d_plots/
│   │   ├── poly_2d_plots.html
│   │   ├── nano_2d_plots.html
│   │   └── combined_2d_plots.html
│   └── png_plots/
│       ├── poly_gp_trends.png
│       ├── nano_gp_trends.png
│       └── combined_gp_trends.png
└── logs/
    └── analysis_log_YYYYMMDD_HHMMSS.txt
```

### File Descriptions

#### CSV Files
- **`*_suggestions_*.csv`**: Experiment suggestions with predictions and uncertainties
- **`*_performance_*.csv`**: Model performance metrics and statistics

#### HTML Files
- **`*_3d_surface.html`**: Interactive 3D surface plots with GP predictions
- **`*_2d_plots.html`**: Interactive 2D plots showing trends and uncertainties

#### PNG Files
- **`*_gp_trends.png`**: Static plots for publications with GP trends and data points

#### Text Files
- **`analysis_summary_*.txt`**: Comprehensive analysis summary
- **`analysis_log_*.txt`**: Detailed execution log

## 🔧 Configuration

### Analysis Configuration
```python
analysis = {
    'data_file': 'spall_data.csv',
    'feature_columns': ['Strain Rate (s^-1)', 'Hugoniot Stress (GPa)'],
    'target_column': 'Spall Strength (GPa)',
    'materials': ['Poly', 'Nano'],
    'run_bayesian_optimization': True,
    'run_traditional_ml': False,
    'run_visualization': True,
    'output_dir': 'plots_representation_v_1',
    'save_results': True,
    'generate_gif': False
}
```

### Outlier Detection Configuration
```python
outlier = {
    'use_regression_outliers': True,
    'use_feature_outliers': True,
    'use_domain_outliers': True,
    'domain_outlier_choice': 3,  # Aggressive
    'feature_sigma_threshold': 2.0,
    'residual_sigma_threshold': 2.0,
    'n_neighbors': 5,
    'k_neighbors_aggressive': 3
}
```

### Bayesian Optimization Configuration
```python
bo = {
    'n_gps': 3,
    'noise_levels': [1e-6, 1e-4, 1e-2],
    'use_automatic_kernel_selection': True,
    'default_kernel': 'Matern_5/2',
    'acquisition_functions': ['ei', 'ucb', 'pi'],
    'acquisition_weights': {'ei': 0.4, 'ucb': 0.3, 'pi': 0.2, 'entropy': 0.1},
    'batch_size': 5,
    'n_candidates': 2000,
    'xi': 0.01,
    'kappa': 2.576,
    'adaptive_exploration': True,
    'use_physics_constraints': True,
    'strain_rate_bounds': (5.5, 6.8),
    'shock_stress_bounds': (5.0, 60.0)
}
```

### Visualization Configuration
```python
visualization = {
    'generate_3d_surfaces': True,
    'generate_2d_plots': True,
    'generate_png_plots': True,
    'generate_html_plots': True,
    'figure_size': (16, 6),
    'dpi': 300,
    'color_scheme': 'viridis',
    'surface_opacity': 0.8,
    'aspect_ratio': '1:1:1',
    'gif_duration': 2.0,
    'gif_fps': 10
}
```

## 🔬 Technical Details

### Gaussian Process Kernels
The system automatically selects from:
- **Matern_3/2** (ν = 1.5): Once differentiable
- **Matern_5/2** (ν = 2.5): Twice differentiable
- **RBF**: Infinitely differentiable
- **RationalQuadratic**: Multi-scale patterns
- **Matern_1/2** (ν = 0.5): Non-differentiable

### Acquisition Functions
- **Expected Improvement (EI)**: Balances exploration and exploitation
- **Upper Confidence Bound (UCB)**: Optimistic exploration
- **Probability of Improvement (PI)**: Conservative improvement
- **Entropy Search (ES)**: Information gain maximization

### Outlier Detection Methods
1. **Regression-Based**: Fits linear trend, removes points with large residuals
2. **Feature-Based**: Removes points beyond 2-sigma in individual features
3. **Domain-Based**: Uses K-NN to identify isolated points in feature space

## 📈 Performance Metrics

### Model Evaluation
- **R² Score**: Coefficient of determination
- **Ensemble Performance**: Average across multiple GPs
- **Uncertainty Quantification**: Epistemic + Aleatoric uncertainty

### Experiment Suggestions
- **Acquisition Values**: Combined acquisition function scores
- **Predicted Performance**: GP ensemble predictions
- **Uncertainty Estimates**: Total, epistemic, and aleatoric uncertainty

## 🐛 Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed
   ```bash
   pip install -r requirements.txt
   ```

2. **Data Format Issues**: Ensure CSV has required columns:
   - `Material`
   - `Strain Rate (s^-1)`
   - `Hugoniot Stress (GPa)`
   - `Spall Strength (GPa)`

3. **Memory Issues**: Reduce `n_candidates` in BO configuration

4. **Poor Model Performance**: Try different outlier detection settings

### Debug Mode
Enable detailed logging by modifying the logging level in `main.py`:
```python
logging.basicConfig(level=logging.DEBUG)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **scikit-learn**: Machine learning algorithms
- **plotly**: Interactive visualizations
- **scipy**: Scientific computing
- **numpy**: Numerical computing

## 📞 Support

For questions or issues:
1. Check the troubleshooting section
2. Review the configuration options
3. Examine the log files for detailed error messages
4. Create an issue with detailed information

---

**Version**: 1.0.0  
**Last Updated**: August 2024  
**Author**: ML Operations Team
