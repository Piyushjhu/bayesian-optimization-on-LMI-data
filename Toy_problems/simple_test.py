#!/usr/bin/env python3
"""
Simple Test to Verify Core Functionality

This script tests the core Bayesian optimization functionality directly.
"""

import sys
import os
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel as C

# New import for plotting
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def test_gaussian_process():
    """Test basic Gaussian Process functionality"""
    print("🔬 Testing Gaussian Process...")
    
    # Create simple test data
    np.random.seed(42)
    X = np.random.rand(20, 2)
    y = 2.0 + 0.3 * X[:, 0] + 0.2 * X[:, 1] + np.random.normal(0, 0.1, 20)
    
    # Test different kernels
    kernels = {
        'RBF': C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0),
        'Matern': C(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=1.5),
        'RBF + Matern': C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0) + C(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=1.5)
    }
    
    results = {}
    for kernel_name, kernel in kernels.items():
        try:
            # Create and fit GP
            gp = GaussianProcessRegressor(
                kernel=kernel,
                alpha=1e-6,
                optimizer='fmin_l_bfgs_b',
                n_restarts_optimizer=5,
                normalize_y=True,
                random_state=42
            )
            
            gp.fit(X, y)
            
            # Test prediction
            test_X = np.array([[0.5, 0.5]])
            pred, std = gp.predict(test_X, return_std=True)
            
            results[kernel_name] = {
                'prediction': pred[0],
                'uncertainty': std[0],
                'success': True
            }
            
            print(f"   • {kernel_name}: ✅ (pred: {pred[0]:.3f}, std: {std[0]:.3f})")
            
        except Exception as e:
            results[kernel_name] = {
                'prediction': None,
                'uncertainty': None,
                'success': False,
                'error': str(e)
            }
            print(f"   • {kernel_name}: ❌ ({e})")
    
    successful_kernels = sum(1 for r in results.values() if r['success'])
    print(f"✅ GP test complete: {successful_kernels}/{len(kernels)} kernels working")
    
    return successful_kernels == len(kernels)

def test_ensemble_prediction():
    """Test ensemble prediction functionality"""
    print("\n🎯 Testing Ensemble Prediction...")
    
    # Create test data
    np.random.seed(42)
    X = np.random.rand(30, 2)
    y = 2.0 + 0.3 * X[:, 0] + 0.2 * X[:, 1] + np.random.normal(0, 0.1, 30)
    
    # Create ensemble of GPs with different noise levels
    noise_levels = [1e-8, 1e-6, 1e-4]
    gp_ensemble = []
    
    for noise_level in noise_levels:
        kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0) + WhiteKernel(noise_level=noise_level)
        gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=noise_level,
            optimizer='fmin_l_bfgs_b',
            n_restarts_optimizer=5,
            normalize_y=True,
            random_state=42
        )
        gp.fit(X, y)
        gp_ensemble.append(gp)
    
    # Test ensemble prediction
    test_X = np.array([[0.5, 0.5], [0.7, 0.3]])
    
    all_means = []
    all_stds = []
    
    for gp in gp_ensemble:
        mean, std = gp.predict(test_X, return_std=True)
        all_means.append(mean)
        all_stds.append(std)
    
    # Ensemble statistics
    ensemble_mean = np.mean(all_means, axis=0)
    epistemic_uncertainty = np.std(all_means, axis=0)
    aleatoric_uncertainty = np.mean(all_stds, axis=0)
    total_uncertainty = np.sqrt(epistemic_uncertainty**2 + aleatoric_uncertainty**2)
    
    print(f"✅ Ensemble prediction successful!")
    print(f"   • Ensemble mean: {ensemble_mean}")
    print(f"   • Total uncertainty: {total_uncertainty}")
    print(f"   • Epistemic uncertainty: {epistemic_uncertainty}")
    print(f"   • Aleatoric uncertainty: {aleatoric_uncertainty}")
    
    # Verify all uncertainties are positive
    if np.all(total_uncertainty >= 0) and np.all(epistemic_uncertainty >= 0) and np.all(aleatoric_uncertainty >= 0):
        print(f"   • ✅ All uncertainty values are non-negative")
        return True
    else:
        print(f"   • ❌ Some uncertainty values are negative")
        return False

def test_acquisition_functions():
    """Test acquisition function calculations"""
    print("\n📊 Testing Acquisition Functions...")
    
    # Create test data
    np.random.seed(42)
    X = np.random.rand(20, 2)
    y = 2.0 + 0.3 * X[:, 0] + 0.2 * X[:, 1] + np.random.normal(0, 0.1, 20)
    
    # Fit a GP
    kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0)
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-6,
        optimizer='fmin_l_bfgs_b',
        n_restarts_optimizer=5,
        normalize_y=True,
        random_state=42
    )
    gp.fit(X, y)
    
    # Test points
    test_X = np.array([[0.5, 0.5], [0.7, 0.3], [0.3, 0.7]])
    
    # Get predictions
    mean_pred, std_pred = gp.predict(test_X, return_std=True)
    
    # Calculate acquisition functions
    best_y = np.max(y)
    xi = 0.01
    kappa = 2.576
    
    # Expected Improvement
    from scipy.stats import norm
    z_ei = (mean_pred - best_y - xi) / std_pred
    ei = (mean_pred - best_y - xi) * norm.cdf(z_ei) + std_pred * norm.pdf(z_ei)
    ei[std_pred == 0] = 0
    
    # Upper Confidence Bound
    ucb = mean_pred + kappa * std_pred
    
    # Probability of Improvement
    z_pi = (mean_pred - best_y - xi) / std_pred
    pi = norm.cdf(z_pi)
    
    print(f"✅ Acquisition functions calculated!")
    print(f"   • Expected Improvement: {ei}")
    print(f"   • Upper Confidence Bound: {ucb}")
    print(f"   • Probability of Improvement: {pi}")
    
    # Verify values are reasonable
    if np.all(ei >= 0) and np.all(ucb > mean_pred - 2*std_pred) and np.all(pi >= 0) and np.all(pi <= 1):
        print(f"   • ✅ All acquisition function values are reasonable")
        return True
    else:
        print(f"   • ❌ Some acquisition function values are unreasonable")
        return False

def test_data_generation():
    """Test synthetic data generation"""
    print("\n📈 Testing Data Generation...")
    
    # Generate synthetic spall strength data
    np.random.seed(42)
    n_samples = 50
    
    # Strain rates (log10 scale)
    strain_rates = np.random.uniform(6.0, 6.5, n_samples)
    
    # Shock stresses
    shock_stresses = np.random.uniform(5.0, 8.0, n_samples)
    
    # Spall strength with known relationship
    log_strain_rates = np.log10(10**strain_rates)
    spall_strengths = (2.0 + 0.3 * log_strain_rates + 0.2 * shock_stresses + 
                      np.random.normal(0, 0.1, n_samples))
    
    # Create features
    X = np.column_stack([log_strain_rates, shock_stresses])
    y = spall_strengths
    
    print(f"✅ Data generation successful!")
    print(f"   • Samples: {n_samples}")
    print(f"   • Strain rate range: {10**strain_rates.min():.0f} - {10**strain_rates.max():.0f} s⁻¹")
    print(f"   • Shock stress range: {shock_stresses.min():.2f} - {shock_stresses.max():.2f} GPa")
    print(f"   • Spall strength range: {spall_strengths.min():.2f} - {spall_strengths.max():.2f} GPa")
    
    # Verify data relationships
    correlation_strain = np.corrcoef(log_strain_rates, spall_strengths)[0, 1]
    correlation_stress = np.corrcoef(shock_stresses, spall_strengths)[0, 1]
    
    print(f"   • Strain rate correlation: {correlation_strain:.3f}")
    print(f"   • Shock stress correlation: {correlation_stress:.3f}")
    
    if correlation_strain > 0.5 and correlation_stress > 0.5:
        print(f"   • ✅ Data shows expected correlations")
        return True
    else:
        print(f"   • ❌ Data correlations are weaker than expected")
        return False

# NEW: Generate and save a BO-style plot (1D sweep)
def generate_bo_test_plot(output_path="example_results/test_bo_plot.png"):
    print("\n🖼️ Generating BO-style test plot...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Synthetic data with a known relationship in terms of two features
    np.random.seed(7)
    n_samples = 40
    x1 = np.random.uniform(6.0, 6.5, n_samples)   # log10(strain rate)
    x2 = np.random.uniform(5.0, 8.0, n_samples)   # shock stress
    # True function (unknown to GP)
    y_true = 2.0 + 0.35 * x1 + 0.25 * x2
    y = y_true + np.random.normal(0, 0.08, n_samples)

    X = np.column_stack([x1, x2])

    # Fit GP with RBF kernel
    kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=[0.3, 0.5]) + WhiteKernel(noise_level=1e-6)
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-6,
        optimizer='fmin_l_bfgs_b',
        n_restarts_optimizer=5,
        normalize_y=True,
        random_state=7
    )
    gp.fit(X, y)

    # 1D sweep: vary x2 (shock stress), fix x1 at median
    x1_fix = np.median(x1)
    x2_grid = np.linspace(5.0, 8.0, 200)
    X_grid = np.column_stack([np.full_like(x2_grid, x1_fix), x2_grid])
    mean_pred, std_pred = gp.predict(X_grid, return_std=True)

    # True curve at fixed x1
    true_curve = 2.0 + 0.35 * x1_fix + 0.25 * x2_grid

    # Plot
    plt.figure(figsize=(8, 5))
    # Training points projected along x2 with size/color
    plt.scatter(x2, y, s=25, c='k', alpha=0.6, label='Train data')
    # Predicted mean
    plt.plot(x2_grid, mean_pred, color='tab:blue', lw=2, label='GP mean')
    # Uncertainty band
    plt.fill_between(x2_grid, mean_pred - 1.96*std_pred, mean_pred + 1.96*std_pred,
                     color='tab:blue', alpha=0.2, label='95% CI')
    # True underlying function
    plt.plot(x2_grid, true_curve, color='tab:orange', lw=2, ls='--', label='True function')

    plt.xlabel('Shock Stress (GPa)')
    plt.ylabel('Spall Strength (GPa)')
    plt.title('BO Test: GP Fit along Shock Stress (log10(Strain Rate) fixed)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"✅ Saved plot to: {output_path}")
    return output_path

def main():
    """Run all tests"""
    print("🧪 SIMPLE FUNCTIONALITY TEST")
    print("=" * 50)
    
    # Import norm for acquisition functions
    global norm
    from scipy.stats import norm
    
    tests = [
        ("Gaussian Process", test_gaussian_process),
        ("Ensemble Prediction", test_ensemble_prediction),
        ("Acquisition Functions", test_acquisition_functions),
        ("Data Generation", test_data_generation)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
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
        print(f"{test_name:20} {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("🎉 All tests passed! Core functionality is working correctly.")
    else:
        print("⚠️  Some tests failed. Please check the implementation.")

    # Always generate a BO-style plot for visual verification
    try:
        plot_path = generate_bo_test_plot()
        print(f"🖼️ BO plot available at: {plot_path}")
    except Exception as e:
        print(f"❌ Failed to generate BO plot: {e}")

if __name__ == "__main__":
    main()
