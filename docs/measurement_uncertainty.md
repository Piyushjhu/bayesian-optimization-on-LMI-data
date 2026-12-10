# Uncertainty-Aware ML Operations Package

## Overview

The Uncertainty-Aware ML Operations Package extends the original spall strength analysis framework to incorporate measurement uncertainties in strain rate, shock stress, and spall strength data. This enables more principled decision-making by providing stochastic predictions and uncertainty quantification.

## Key Features

### 🔬 Uncertainty Quantification
- **Input Uncertainties**: Incorporates measurement errors in strain rate and shock stress
- **Target Uncertainties**: Incorporates measurement errors in spall strength
- **Heteroscedastic Noise**: Models different noise levels for different data points
- **Uncertainty Decomposition**: Separates epistemic (model) and aleatoric (data) uncertainties

### 🎯 Weighted Learning
- **Uncertainty-Based Weights**: Points with lower uncertainty receive higher weight in training
- **Adaptive Acquisition Functions**: Acquisition functions are weighted by uncertainty levels
- **Diverse Batch Selection**: Batch selection considers both acquisition value and uncertainty diversity

### 📊 Stochastic Predictions
- **Ensemble Predictions**: Multiple Gaussian Processes provide robust predictions
- **Uncertainty Bands**: Predictions include confidence intervals
- **Sampling Capabilities**: Can sample from posterior distributions

## Data Format

The package automatically detects uncertainty columns in your dataset. Supported naming conventions:

### Target Uncertainty
- `Spall Strength (GPa)_err`
- `Spall Strength (GPa)_error`
- `Spall Strength (GPa)_std`
- `Spall Strength (GPa)_uncertainty`

### Feature Uncertainties
- `Strain Rate (s^-1)_err`
- `Hugoniot Stress (GPa)_err`
- `Strain Rate (s^-1)_error`
- `Hugoniot Stress (GPa)_error`
- `err_Strain Rate (s^-1)`
- `error_Hugoniot Stress (GPa)`

### Example Data Structure
```csv
Material,Strain Rate (s^-1),Strain Rate (s^-1)_err,Hugoniot Stress (GPa),Hugoniot Stress (GPa)_err,Spall Strength (GPa),Spall Strength (GPa)_err
Poly,316227.77,15811.39,25.5,1.2,3.2,0.15
Nano,1000000.0,50000.0,45.0,2.1,4.1,0.18
```

## Usage

### Basic Uncertainty-Aware Analysis

```python
from ML_operations import run_ml_analysis

# Run uncertainty-aware analysis
results = run_ml_analysis(
    data_file="your_data_with_uncertainties.csv",
    output_dir="uncertainty_results",
    domain_outlier_choice=2,
    batch_size=5,
    generate_visualizations=True,
    save_results=True
)
```

### Advanced Uncertainty Configuration

```python
results = run_ml_analysis(
    data_file="your_data_with_uncertainties.csv",
    output_dir="advanced_uncertainty_results",
    domain_outlier_choice=2,
    batch_size=4,
    generate_visualizations=True,
    save_results=True,
    # Uncertainty-aware BO settings
    bo={
        'acquisition_functions': ['ei', 'ucb', 'pi', 'entropy'],
        'n_candidates': 1500,
        'use_physics_constraints': True,
        'adaptive_exploration': True,
        'uncertainty_weighting': True
    }
)
```

### Direct API Usage

```python
from ML_operations import UncertaintyEnhancedBayesianOptimization, UncertaintyDataProcessor

# Initialize uncertainty-aware components
data_processor = UncertaintyDataProcessor(config)
enhanced_bo = UncertaintyEnhancedBayesianOptimization(
    acquisition_functions=['ei', 'ucb'],
    batch_size=5,
    uncertainty_weighting=True
)

# Process data with uncertainties
processed_data = data_processor.process_all_data("your_data.csv")

# Fit model with uncertainty information
for material, data in processed_data.items():
    enhanced_bo.fit(
        data['X'], 
        data['y'],
        input_uncertainties=data.get('input_uncertainties'),
        target_uncertainties=data.get('target_uncertainties'),
        feature_names=['Strain Rate (s^-1)', 'Hugoniot Stress (GPa)'],
        target_name='Spall Strength (GPa)'
    )
    
    # Get uncertainty analysis
    uncertainty_analysis = enhanced_bo.get_uncertainty_analysis()
    print(f"Model RMSE: {uncertainty_analysis['model_metrics']['rmse']:.3f}")
    print(f"Mean prediction uncertainty: {uncertainty_analysis['uncertainty_statistics']['mean_prediction_uncertainty']:.3f}")
```

## Uncertainty Analysis Results

The package provides comprehensive uncertainty analysis:

### Model Metrics
- **RMSE**: Root mean square error
- **MAE**: Mean absolute error
- **Uncertainty Calibration**: Correlation between predicted and actual uncertainties

### Uncertainty Statistics
- **Mean Prediction Uncertainty**: Average uncertainty across predictions
- **Uncertainty Coefficient of Variation**: Relative uncertainty spread
- **Uncertainty Range**: Min/max prediction uncertainties

### Uncertainty Decomposition
- **Epistemic Uncertainty**: Model uncertainty (reducible with more data)
- **Aleatoric Uncertainty**: Data uncertainty (irreducible)
- **Total Uncertainty**: Combined uncertainty

### Feature Importance
- **Uncertainty-Aware Importance**: Feature importance considering uncertainties
- **Length Scale Analysis**: Kernel length scales for each feature

## Example Results

### Uncertainty Detection
```
✅ Uncertainty information detected:
   • Target uncertainty: Spall Strength (GPa)_err
   • Feature uncertainties: ['Strain Rate (s^-1)_err', 'Hugoniot Stress (GPa)_err']
```

### Uncertainty Analysis Output
```
🔬 Poly Material Analysis:
   Model Performance:
     • RMSE: 0.234 GPa
     • MAE: 0.187 GPa
     • R²: 0.892
   
   Uncertainty Quantification:
     • Mean prediction uncertainty: 0.156 GPa
     • Uncertainty coefficient of variation: 0.423
     • Uncertainty range: [0.089, 0.234] GPa
     • Uncertainty calibration: 0.756
   
   Feature Importance:
     • Strain Rate (s^-1): 0.623
     • Hugoniot Stress (GPa): 0.377
```

## Benefits of Uncertainty-Aware Analysis

### 1. **Principled Decision Making**
- Decisions are made with full awareness of uncertainties
- Risk assessment is built into the optimization process
- Confidence intervals guide experimental planning

### 2. **Improved Model Performance**
- Weighted learning reduces impact of noisy data points
- Heteroscedastic noise modeling captures data quality variations
- Ensemble predictions provide robust estimates

### 3. **Better Resource Allocation**
- High-uncertainty regions receive more exploration
- Experimental suggestions consider both value and uncertainty
- Batch selection optimizes for both diversity and uncertainty reduction

### 4. **Scientific Rigor**
- Proper uncertainty propagation through the analysis pipeline
- Transparent reporting of prediction uncertainties
- Reproducible uncertainty quantification

## Technical Details

### Uncertainty-Aware Gaussian Process
- **Kernel Types**: Matern, RBF, Rational Quadratic
- **Heteroscedastic Noise**: Individual noise levels per data point
- **Ensemble Approach**: Multiple GPs with different kernels
- **Uncertainty Propagation**: Proper uncertainty quantification in predictions

### Weighted Acquisition Functions
- **Expected Improvement**: Weighted by input and target uncertainties
- **Upper Confidence Bound**: Uncertainty-aware exploration
- **Probability of Improvement**: Uncertainty-weighted exploitation
- **Entropy Search**: Information gain considering uncertainties

### Batch Selection Strategy
- **Diversity-Based**: Ensures spatial coverage of the design space
- **Uncertainty-Aware**: Prioritizes high-uncertainty regions
- **Acquisition-Weighted**: Balances exploration and exploitation
- **Physics-Constrained**: Respects physical constraints

## Running the Examples

### 1. Basic Example
```bash
python example_usage_uncertainty.py
```

### 2. With Your Data
```bash
python -c "
from ML_operations import run_ml_analysis
results = run_ml_analysis('your_data.csv', 'results')
"
```

## Output Files

### Uncertainty-Aware Results
- `uncertainty_analysis_summary.csv`: Comprehensive uncertainty metrics
- `uncertainty_decomposition.csv`: Epistemic vs aleatoric uncertainty breakdown
- `feature_importance_uncertainty.csv`: Uncertainty-aware feature importance
- `prediction_uncertainties.csv`: Prediction uncertainties for all points

### Visualizations
- `uncertainty_surface_3d.html`: 3D surface plots with uncertainty bands
- `uncertainty_trends_2d.html`: 2D plots showing uncertainty trends
- `uncertainty_decomposition.png`: Uncertainty decomposition visualization

## Troubleshooting

### No Uncertainty Columns Detected
- Check column naming conventions
- Ensure error columns contain valid numerical values
- Verify error values are positive

### High Prediction Uncertainties
- Consider adding more data points
- Check for data quality issues
- Review feature scaling and preprocessing

### Poor Uncertainty Calibration
- Verify error column accuracy
- Consider adjusting kernel parameters
- Check for systematic errors in uncertainty estimates

## References

1. **Gaussian Processes for Machine Learning** - Rasmussen & Williams
2. **Bayesian Optimization with Unknown Constraints** - Gelbart et al.
3. **Heteroscedastic Gaussian Processes** - Goldberg et al.
4. **Uncertainty Quantification in Machine Learning** - Gal & Ghahramani

## Version History

- **v1.1.0**: Added uncertainty-aware functionality
  - Uncertainty-aware Gaussian Processes
  - Weighted learning based on uncertainties
  - Uncertainty decomposition
  - Stochastic predictions
  - Enhanced acquisition functions

- **v1.0.0**: Initial release with basic Bayesian optimization
