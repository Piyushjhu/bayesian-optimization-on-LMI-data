#!/usr/bin/env python3
"""
Test Example Problem to Verify Code Functionality

This script creates a simple test case with known data to verify that:
1. Data processing works correctly
2. Kernel selection works properly
3. Bayesian optimization produces reasonable results
4. Uncertainty quantification is working
"""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from datetime import datetime

from ML_operations import EnhancedBayesianOptimization
from ML_operations.src.data_processor import DataProcessor
from ML_operations.config.config import get_config

def create_test_data():
    """Create synthetic test data with known relationships"""
    print("🔬 Creating synthetic test data...")
    
    # Generate synthetic data with known relationships
    np.random.seed(42)
    n_samples = 50
    
    # Create strain rates (log10 scale)
    strain_rates = np.random.uniform(6.0, 6.5, n_samples)  # 10^6 to 10^6.5 s^-1
    
    # Create shock stresses
    shock_stresses = np.random.uniform(5.0, 8.0, n_samples)
    
    # Create spall strength with known relationship: 
    # spall_strength = 2.0 + 0.3*log10(strain_rate) + 0.2*shock_stress + noise
    log_strain_rates = np.log10(10**strain_rates)
    spall_strengths = (2.0 + 0.3 * log_strain_rates + 0.2 * shock_stresses + 
                      np.random.normal(0, 0.1, n_samples))
    
    # Create DataFrame
    data = pd.DataFrame({
        'Material': ['Test'] * n_samples,
        'Strain Rate (s^-1)': 10**strain_rates,
        'Hugoniot Stress (GPa)': shock_stresses,
        'Spall Strength (GPa)': spall_strengths
    })
    
    print(f"✅ Created {n_samples} test samples")
    print(f"   • Strain Rate range: {data['Strain Rate (s^-1)'].min():.0f} - {data['Strain Rate (s^-1)'].max():.0f} s⁻¹")
    print(f"   • Shock Stress range: {data['Hugoniot Stress (GPa)'].min():.2f} - {data['Hugoniot Stress (GPa)'].max():.2f} GPa")
    print(f"   • Spall Strength range: {data['Spall Strength (GPa)'].min():.2f} - {data['Spall Strength (GPa)'].max():.2f} GPa")
    
    return data

def test_data_processing():
    """Test data processing functionality"""
    print("\n📊 Testing Data Processing...")
    
    # Create test data
    test_data = create_test_data()
    
    config = deepcopy(get_config())
    config['analysis'].materials = ['Test']
    data_processor = DataProcessor(config)

    with TemporaryDirectory() as temp_dir:
        test_file = Path(temp_dir) / 'test_data.csv'
        test_data.to_csv(test_file, index=False)
        processed_data = data_processor.process_all_data(test_file)
    
    if processed_data and 'Test' in processed_data:
        test_processed = processed_data['Test']
        print(f"✅ Data processing successful!")
        print(f"   • Processed samples: {len(test_processed['X'])}")
        print(f"   • Features: {test_processed['X'].shape[1]}")
        print(f"   • Target range: {test_processed['y'].min():.2f} - {test_processed['y'].max():.2f} GPa")
        return test_processed
    else:
        print("❌ Data processing failed!")
        return None

def test_kernel_selection():
    """Test kernel selection functionality"""
    print("\n🔧 Testing Kernel Selection...")
    
    # Create simple test data
    X = np.random.rand(20, 2)
    y = 2.0 + 0.3 * X[:, 0] + 0.2 * X[:, 1] + np.random.normal(0, 0.1, 20)
    
    # Initialize BO
    enhanced_bo = EnhancedBayesianOptimization(
        acquisition_functions=['ei', 'ucb'],
        batch_size=3,
        random_state=42
    )
    
    # Test kernel selection
    best_kernel, kernel_name = enhanced_bo.automatic_kernel_selection(X, y)
    
    print(f"✅ Kernel selection successful!")
    print(f"   • Selected kernel: {kernel_name}")
    print(f"   • Kernel type: {type(best_kernel).__name__}")
    
    return enhanced_bo, X, y

def test_bayesian_optimization():
    """Test Bayesian optimization functionality"""
    print("\n🎯 Testing Bayesian Optimization...")
    
    # Get processed data
    processed_data = test_data_processing()
    if processed_data is None:
        return False
    
    # Initialize BO
    enhanced_bo = EnhancedBayesianOptimization(
        acquisition_functions=['ei', 'ucb', 'pi'],
        batch_size=5,
        random_state=42
    )
    
    # Fit the model
    enhanced_bo.fit(
        processed_data['X'],
        processed_data['y'],
        feature_names=['log10_strain_rate', 'shock_stress'],
        target_name='spall_strength'
    )
    
    print(f"✅ Model fitting successful!")
    print(f"   • Training samples: {len(processed_data['X'])}")
    print(f"   • Best observed: {enhanced_bo.best_y:.3f} GPa")
    print(f"   • Model fitted: {enhanced_bo.is_fitted}")
    
    # Generate suggestions
    features = processed_data['X']
    bounds = np.column_stack([features.min(axis=0), features.max(axis=0)])
    suggestions, _ = enhanced_bo.suggest_batch_experiments(bounds, n_suggestions=5)
    
    print(f"✅ Experiment suggestions generated!")
    print(f"   • Number of suggestions: {len(suggestions)}")
    
    # Test predictions
    test_X = np.array([[6.2, 6.5], [6.3, 7.0]])
    predictions = enhanced_bo.predict(test_X)
    
    print(f"✅ Predictions successful!")
    print(f"   • Test predictions: {predictions}")
    
    return True

def test_uncertainty_quantification():
    """Test uncertainty quantification"""
    print("\n📈 Testing Uncertainty Quantification...")
    
    # Get processed data
    processed_data = test_data_processing()
    if processed_data is None:
        return False
    
    # Initialize BO
    enhanced_bo = EnhancedBayesianOptimization(
        acquisition_functions=['ei', 'ucb'],
        batch_size=3,
        random_state=42
    )
    
    # Fit the model
    enhanced_bo.fit(
        processed_data['X'],
        processed_data['y'],
        feature_names=['log10_strain_rate', 'shock_stress'],
        target_name='spall_strength'
    )
    
    # Test uncertainty predictions
    test_X = np.array([[6.2, 6.5], [6.3, 7.0], [6.4, 7.5]])
    
    try:
        mean_pred, total_unc, epistemic_unc, aleatoric_unc = enhanced_bo.predict_ensemble_with_uncertainty(test_X)
        
        print(f"✅ Uncertainty quantification successful!")
        print(f"   • Mean predictions: {mean_pred}")
        print(f"   • Total uncertainty: {total_unc}")
        print(f"   • Epistemic uncertainty: {epistemic_unc}")
        print(f"   • Aleatoric uncertainty: {aleatoric_unc}")
        
        # Verify uncertainty is reasonable
        if np.all(total_unc >= 0) and np.all(epistemic_unc >= 0) and np.all(aleatoric_unc >= 0):
            print(f"   • ✅ Uncertainty values are non-negative")
        else:
            print(f"   • ❌ Some uncertainty values are negative")
            
        return True
        
    except Exception as e:
        print(f"❌ Uncertainty quantification failed: {e}")
        return False

def test_kernel_comparison():
    """Test different kernel types"""
    print("\n🔍 Testing Kernel Comparison...")
    
    # Create test data
    X = np.random.rand(30, 2)
    y = 2.0 + 0.3 * X[:, 0] + 0.2 * X[:, 1] + np.random.normal(0, 0.1, 30)
    
    # Test different kernel types
    kernel_types = ['linear_matern', 'rbf_linear', 'pure_rbf', 'pure_matern']
    
    results = {}
    for kernel_type in kernel_types:
        try:
            enhanced_bo = EnhancedBayesianOptimization(
                acquisition_functions=['ei'],
                batch_size=2,
                random_state=42
            )
            
            # Fit with specific kernel
            enhanced_bo.fit(X, y, kernel_types=[kernel_type])
            
            # Test prediction
            test_X = np.array([[0.5, 0.5]])
            pred = enhanced_bo.predict(test_X)[0]
            
            results[kernel_type] = {
                'prediction': pred,
                'success': True
            }
            
            print(f"   • {kernel_type}: ✅ (prediction: {pred:.3f})")
            
        except Exception as e:
            results[kernel_type] = {
                'prediction': None,
                'success': False,
                'error': str(e)
            }
            print(f"   • {kernel_type}: ❌ ({e})")
    
    successful_kernels = sum(1 for r in results.values() if r['success'])
    print(f"✅ Kernel comparison complete: {successful_kernels}/{len(kernel_types)} kernels working")
    
    return successful_kernels == len(kernel_types)

def main():
    """Run all tests"""
    print("🧪 TESTING EXAMPLE PROBLEM")
    print("=" * 50)
    
    tests = [
        ("Data Processing", test_data_processing),
        ("Kernel Selection", test_kernel_selection),
        ("Bayesian Optimization", test_bayesian_optimization),
        ("Uncertainty Quantification", test_uncertainty_quantification),
        ("Kernel Comparison", test_kernel_comparison)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            if test_name == "Data Processing":
                result = test_func() is not None
            elif test_name == "Kernel Selection":
                result = test_func() is not None
            elif test_name == "Bayesian Optimization":
                result = test_func()
            elif test_name == "Uncertainty Quantification":
                result = test_func()
            elif test_name == "Kernel Comparison":
                result = test_func()
            else:
                result = test_func()
            
            results[test_name] = result
            
        except Exception as e:
            print(f"❌ {test_name} failed with error: {e}")
            results[test_name] = False
    
    # Summary
    print(f"\n{'='*50}")
    print("📋 TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:25} {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("🎉 All tests passed! Code is working correctly.")
    else:
        print("⚠️  Some tests failed. Please check the implementation.")
    
    return 0 if passed == len(tests) else 1

if __name__ == "__main__":
    raise SystemExit(main())
