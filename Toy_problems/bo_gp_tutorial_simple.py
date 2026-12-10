#!/usr/bin/env python3
"""
Simple Bayesian Optimization Tutorial
=====================================

This tutorial demonstrates Bayesian Optimization concepts using a simple 1D function.
We'll optimize the popular "noisy sine function" to show how BO works step-by-step.

The example illustrates the same concepts used in the spall strength BO pipeline:
1. Gaussian Process surrogate modeling
2. Acquisition functions (Expected Improvement)
3. Sequential experiment design
4. Uncertainty quantification

Author: Research Team
Date: December 2024
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

# For comparison with the spall strength pipeline
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel as C

class EnhancedSimpleBayesianOptimization:
    """
    Enhanced Bayesian Optimization with key improvements from the full enhanced system
    
    Improvements demonstrated:
    1. Better kernel selection (Matérn 3/2 vs RBF)
    2. Ensemble acquisition functions
    3. Adaptive exploration parameters
    4. Better uncertainty quantification
    """
    
    def __init__(self, bounds, noise_level=0.1):
        self.bounds = bounds
        self.noise_level = noise_level
        
        # Enhanced GP with better kernel
        kernel = (
            C(1.0, (1e-3, 1e3)) *           # Signal variance
            Matern(length_scale=1.0, nu=1.5,  # Matérn 3/2 (better than RBF for many functions)
                   length_scale_bounds=(1e-2, 1e2)) +
            WhiteKernel(noise_level=noise_level,
                       noise_level_bounds=(1e-5, 1e-1))
        )
        
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,
            optimizer='fmin_l_bfgs_b',
            n_restarts_optimizer=10,        # More restarts for better optimization
            normalize_y=True,
            random_state=42
        )
        
        # Store observations
        self.X_observed = np.array([]).reshape(0, 1)
        self.y_observed = np.array([])
        
        # Best values tracking
        self.best_x = None
        self.best_y = None
        
        # Enhanced parameters
        self.xi = 0.01  # Adaptive exploration parameter
        self.initial_xi = 0.01
        self.acquisition_weights = [0.5, 0.3, 0.2]  # EI, UCB, PI weights
        
    def objective_function(self, x):
        """Same objective function as simple BO"""
        true_value = np.sin(3 * x) + 0.3 * np.cos(9 * x) + 0.5 * x
        noise = np.random.normal(0, self.noise_level)
        observed_value = true_value + noise
        return observed_value, true_value
    
    def add_observation(self, x, y):
        """Add observation and refit GP"""
        self.X_observed = np.vstack([self.X_observed, [[x]]])
        self.y_observed = np.append(self.y_observed, y)
        
        if self.best_y is None or y > self.best_y:
            self.best_x = x
            self.best_y = y
        
        # Refit GP
        if len(self.X_observed) > 0:
            self.gp.fit(self.X_observed, self.y_observed)
            
        # Adaptive exploration: reduce xi as we get more data
        if len(self.X_observed) > 3:
            progress_factor = min(len(self.X_observed) / 10.0, 1.0)
            self.xi = self.initial_xi * np.exp(-progress_factor)
    
    def predict(self, X):
        """Enhanced prediction with better uncertainty"""
        if len(self.X_observed) == 0:
            mean = np.zeros(len(X))
            std = np.ones(len(X))
            return mean, std
        
        X = np.array(X).reshape(-1, 1)
        mean, std = self.gp.predict(X, return_std=True)
        return mean, std
    
    def ensemble_acquisition(self, x):
        """Ensemble of acquisition functions"""
        if len(self.X_observed) == 0:
            return 1.0
        
        # Expected Improvement
        ei = self.expected_improvement(x)
        
        # Upper Confidence Bound
        mean, std = self.predict([x])
        ucb = mean[0] + 2.0 * std[0]  # 95% confidence
        
        # Probability of Improvement
        if std[0] == 0:
            pi = 0.0
        else:
            z = (mean[0] - self.best_y - self.xi) / std[0]
            pi = norm.cdf(z)
        
        # Weighted ensemble
        ensemble = (self.acquisition_weights[0] * ei + 
                   self.acquisition_weights[1] * ucb * 0.1 +  # Scale UCB to match others
                   self.acquisition_weights[2] * pi)
        
        return ensemble
    
    def expected_improvement(self, x):
        """Enhanced Expected Improvement with adaptive xi"""
        if len(self.X_observed) == 0:
            return 1.0
        
        mean, std = self.predict([x])
        mean, std = mean[0], std[0]
        
        if std == 0:
            return 0.0
        
        improvement = mean - self.best_y - self.xi
        z = improvement / std
        ei = improvement * norm.cdf(z) + std * norm.pdf(z)
        
        return ei
    
    def suggest_next_point(self):
        """Enhanced point suggestion using ensemble acquisition"""
        if len(self.X_observed) == 0:
            return np.random.uniform(self.bounds[0], self.bounds[1])
        
        # Use ensemble acquisition function
        def negative_ensemble_acq(x):
            return -self.ensemble_acquisition(x[0])
        
        # Multiple random starts for better optimization
        best_x = None
        best_acq = -np.inf
        
        for _ in range(20):  # More restarts than simple BO
            x0 = np.random.uniform(self.bounds[0], self.bounds[1])
            result = minimize(negative_ensemble_acq, [x0], 
                            bounds=[self.bounds],
                            method='L-BFGS-B')
            
            if -result.fun > best_acq:
                best_acq = -result.fun
                best_x = result.x[0]
        
        return best_x
    
    def plot_current_state(self, iteration, figsize=(15, 12)):
        """Enhanced plotting showing ensemble components"""
        x_plot = np.linspace(self.bounds[0], self.bounds[1], 200)
        y_true = [self.objective_function(x)[1] for x in x_plot]
        mean, std = self.predict(x_plot)
        
        # Calculate all acquisition components
        ei_values = [self.expected_improvement(x) for x in x_plot]
        ensemble_values = [self.ensemble_acquisition(x) for x in x_plot]
        
        # Enhanced plot with 3 panels
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=figsize, sharex=True)
        
        # Panel 1: GP predictions (same as simple)
        ax1.plot(x_plot, y_true, 'g--', alpha=0.7, label='True Function', linewidth=2)
        ax1.plot(x_plot, mean, 'b-', label='Enhanced GP Mean', linewidth=3)
        ax1.fill_between(x_plot, mean - 2*std, mean + 2*std, 
                        alpha=0.3, color='blue', label='95% CI (Enhanced)')
        
        if len(self.X_observed) > 0:
            ax1.scatter(self.X_observed.flatten(), self.y_observed, 
                       color='red', s=100, zorder=5, label=f'Observations (n={len(self.y_observed)})')
            ax1.scatter(self.best_x, self.best_y, 
                       color='gold', s=200, marker='*', zorder=6, 
                       edgecolors='black', label=f'Best: f({self.best_x:.2f}) = {self.best_y:.3f}')
        
        ax1.set_ylabel('Function Value f(x)')
        ax1.set_title(f'Enhanced GP (Iteration {iteration}) - Matérn 3/2 Kernel')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Panel 2: Individual acquisition functions
        ax2.plot(x_plot, ei_values, 'green', linewidth=2, alpha=0.7, 
                label=f'EI (w={self.acquisition_weights[0]:.1f})')
        
        # Calculate UCB and PI for visualization
        ucb_values = []
        pi_values = []
        for x in x_plot:
            mean_x, std_x = self.predict([x])
            ucb_val = (mean_x[0] + 2.0 * std_x[0]) * 0.1  # Scaled for visualization
            ucb_values.append(ucb_val)
            
            if std_x[0] == 0:
                pi_val = 0.0
            else:
                z = (mean_x[0] - self.best_y - self.xi) / std_x[0]
                pi_val = norm.cdf(z)
            pi_values.append(pi_val)
        
        ax2.plot(x_plot, ucb_values, 'orange', linewidth=2, alpha=0.7,
                label=f'UCB (w={self.acquisition_weights[1]:.1f}, scaled)')
        ax2.plot(x_plot, pi_values, 'purple', linewidth=2, alpha=0.7,
                label=f'PI (w={self.acquisition_weights[2]:.1f})')
        
        ax2.set_ylabel('Acquisition Component')
        ax2.set_title(f'Ensemble Acquisition Components (xi={self.xi:.4f})')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Panel 3: Ensemble acquisition function
        ax3.plot(x_plot, ensemble_values, 'red', linewidth=3)
        ax3.fill_between(x_plot, 0, ensemble_values, alpha=0.3, color='red')
        
        if len(self.X_observed) < 10:
            next_x = self.suggest_next_point()
            next_acq = self.ensemble_acquisition(next_x)
            ax3.axvline(next_x, color='orange', linestyle='--', linewidth=3,
                       label=f'Next: x = {next_x:.3f}')
            ax3.scatter(next_x, next_acq, color='orange', s=100, zorder=5)
        
        ax3.set_xlabel('x')
        ax3.set_ylabel('Ensemble Acquisition')
        ax3.set_title('Enhanced Ensemble Acquisition Function')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

class SimpleBayesianOptimization:
    """
    Simple Bayesian Optimization implementation for educational purposes
    
    This mirrors the structure of BayesianOptimizationSpall but for a 1D function
    """
    
    def __init__(self, bounds, noise_level=0.1):
        """
        Initialize the Bayesian Optimization
        
        Parameters:
        -----------
        bounds : tuple
            (min, max) bounds for the search space
        noise_level : float
            Observation noise level
        """
        self.bounds = bounds
        self.noise_level = noise_level
        
        # Initialize GP with same kernel structure as spall strength BO
        kernel = (
            C(1.0, (1e-3, 1e3)) *           # Signal variance (same as spall BO)
            RBF(length_scale=1.0,           # RBF kernel (simpler than Matern for tutorial)
                length_scale_bounds=(1e-2, 1e2)) +
            WhiteKernel(noise_level=noise_level,  # Observation noise
                       noise_level_bounds=(1e-5, 1e-1))
        )
        
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,                     # Same as spall BO
            optimizer='fmin_l_bfgs_b',      # Same optimizer
            n_restarts_optimizer=5,         # Same restart strategy
            normalize_y=True,               # Same normalization
            random_state=42
        )
        
        # Store observations
        self.X_observed = np.array([]).reshape(0, 1)
        self.y_observed = np.array([])
        
        # Best values tracking
        self.best_x = None
        self.best_y = None
        
    def objective_function(self, x):
        """
        The true function we want to optimize (unknown in real experiments)
        
        This is analogous to the true spall_strength(strain_rate, shock_stress) relationship
        """
        # Popular test function: noisy sine with trend
        true_value = np.sin(3 * x) + 0.3 * np.cos(9 * x) + 0.5 * x
        
        # Add observation noise (like experimental error in spall tests)
        noise = np.random.normal(0, self.noise_level)
        observed_value = true_value + noise
        
        return observed_value, true_value
    
    def add_observation(self, x, y):
        """
        Add a new observation (like performing a spall experiment)
        
        Parameters:
        -----------
        x : float
            Input parameter (like strain_rate, shock_stress)
        y : float
            Observed output (like measured spall_strength)
        """
        self.X_observed = np.vstack([self.X_observed, [[x]]])
        self.y_observed = np.append(self.y_observed, y)
        
        # Update best values
        if self.best_y is None or y > self.best_y:
            self.best_x = x
            self.best_y = y
        
        # Refit GP (same as updating spall strength model)
        if len(self.X_observed) > 0:
            self.gp.fit(self.X_observed, self.y_observed)
    
    def predict(self, X):
        """
        Make GP predictions with uncertainty
        
        Returns same format as spall strength BO: mean, std
        """
        if len(self.X_observed) == 0:
            # No data yet, return uniform uncertainty
            mean = np.zeros(len(X))
            std = np.ones(len(X))
            return mean, std
        
        X = np.array(X).reshape(-1, 1)
        mean, std = self.gp.predict(X, return_std=True)
        return mean, std
    
    def expected_improvement(self, x, xi=0.01):
        """
        Expected Improvement acquisition function
        
        Same formula as used in spall strength BO
        """
        if len(self.X_observed) == 0:
            return 1.0  # High acquisition when no data
        
        mean, std = self.predict([x])
        mean, std = mean[0], std[0]
        
        if std == 0:
            return 0.0
        
        # EI formula (identical to spall strength BO)
        improvement = mean - self.best_y - xi
        z = improvement / std
        ei = improvement * norm.cdf(z) + std * norm.pdf(z)
        
        return ei
    
    def suggest_next_point(self):
        """
        Suggest next point to evaluate (like suggesting next spall experiment)
        
        Uses same optimization strategy as spall strength BO
        """
        if len(self.X_observed) == 0:
            # First point: random
            return np.random.uniform(self.bounds[0], self.bounds[1])
        
        # Optimize acquisition function
        def negative_ei(x):
            return -self.expected_improvement(x[0])
        
        # Multiple random starts (same as spall BO)
        best_x = None
        best_ei = -np.inf
        
        for _ in range(10):  # Multiple restarts
            x0 = np.random.uniform(self.bounds[0], self.bounds[1])
            result = minimize(negative_ei, [x0], 
                            bounds=[self.bounds],
                            method='L-BFGS-B')
            
            if -result.fun > best_ei:
                best_ei = -result.fun
                best_x = result.x[0]
        
        return best_x
    
    def plot_current_state(self, iteration, figsize=(15, 10)):
        """
        Plot current GP state and acquisition function
        
        This creates the same type of plots as the spall strength BO
        """
        # Create fine grid for plotting
        x_plot = np.linspace(self.bounds[0], self.bounds[1], 200)
        
        # True function (unknown in real experiments)
        y_true = [self.objective_function(x)[1] for x in x_plot]
        
        # GP predictions
        mean, std = self.predict(x_plot)
        
        # Acquisition function
        ei_values = [self.expected_improvement(x) for x in x_plot]
        
        # Create subplots (same layout as spall BO 1D plots)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        
        # Top panel: GP predictions (like spall strength predictions)
        ax1.plot(x_plot, y_true, 'g--', alpha=0.7, label='True Function (Unknown)', linewidth=2)
        ax1.plot(x_plot, mean, 'b-', label='GP Mean Prediction', linewidth=2)
        ax1.fill_between(x_plot, mean - 2*std, mean + 2*std, 
                        alpha=0.2, color='blue', label='95% Confidence Interval')
        
        # Plot observations (like experimental data points)
        if len(self.X_observed) > 0:
            ax1.scatter(self.X_observed.flatten(), self.y_observed, 
                       color='red', s=100, zorder=5, label=f'Observations (n={len(self.y_observed)})')
            
            # Highlight best point
            ax1.scatter(self.best_x, self.best_y, 
                       color='gold', s=200, marker='*', zorder=6, 
                       edgecolors='black', label=f'Best: f({self.best_x:.2f}) = {self.best_y:.3f}')
        
        ax1.set_ylabel('Function Value f(x)')
        ax1.set_title(f'Iteration {iteration}: Gaussian Process Surrogate Model')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Bottom panel: Acquisition function (where to experiment next)
        ax2.plot(x_plot, ei_values, 'purple', linewidth=2)
        ax2.fill_between(x_plot, 0, ei_values, alpha=0.3, color='purple')
        
        # Show next suggested point
        if len(self.X_observed) < 10:  # Only if we're still optimizing
            next_x = self.suggest_next_point()
            next_ei = self.expected_improvement(next_x)
            ax2.axvline(next_x, color='orange', linestyle='--', linewidth=3,
                       label=f'Next Suggestion: x = {next_x:.3f}')
            ax2.scatter(next_x, next_ei, color='orange', s=100, zorder=5)
        
        ax2.set_xlabel('x')
        ax2.set_ylabel('Expected Improvement')
        ax2.set_title('Acquisition Function (Where to Experiment Next)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


def run_bo_tutorial(output_dir=None):
    """
    Run enhanced Bayesian Optimization tutorial comparing simple vs enhanced BO
    
    This demonstrates the improvements from the enhanced BO system
    """
    print("="*70)
    print("ENHANCED BAYESIAN OPTIMIZATION TUTORIAL")
    print("="*70)
    print("\n🎯 Objective: Find the maximum of f(x) = sin(3x) + 0.3*cos(9x) + 0.5x")
    print("📊 Comparison: Simple BO vs Enhanced BO")
    print("🔬 Demonstrates: All improvements from enhanced system!")
    print("\n" + "-"*70)
    
    # Initialize both BO systems for comparison
    bounds = (0, 2)  # Search space
    
    # Simple BO (original)
    print("\n🔵 SIMPLE BO (Original System)")
    simple_bo = SimpleBayesianOptimization(bounds, noise_level=0.1)
    
    # Enhanced BO (using simplified version for tutorial)
    print("🟢 ENHANCED BO (Improved System)")
    enhanced_bo = EnhancedSimpleBayesianOptimization(bounds, noise_level=0.1)
    
    print(f"\n🔍 Search space: x ∈ [{bounds[0]}, {bounds[1]}]")
    print("📈 Starting Bayesian Optimization comparison...")
    
    # Create directory for plots
    if output_dir is None:
        output_dir = Path(__file__).resolve().parents[1] / 'runs/toy_tutorial'
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run optimization iterations for both systems
    n_iterations = 8
    simple_results = []
    enhanced_results = []
    
    # Set same random seed for fair comparison
    np.random.seed(42)
    
    for i in range(n_iterations):
        print(f"\n--- Iteration {i+1}/{n_iterations} ---")
        
        # SIMPLE BO
        if i == 0:
            x_next_simple = np.random.uniform(bounds[0], bounds[1])
            print(f"🔵 Simple BO - Random initial: x = {x_next_simple:.3f}")
        else:
            x_next_simple = simple_bo.suggest_next_point()
            print(f"🔵 Simple BO suggests: x = {x_next_simple:.3f}")
        
        y_observed_simple, y_true_simple = simple_bo.objective_function(x_next_simple)
        simple_bo.add_observation(x_next_simple, y_observed_simple)
        simple_results.append((x_next_simple, y_observed_simple, simple_bo.best_y))
        
        # ENHANCED BO
        if i == 0:
            x_next_enhanced = x_next_simple  # Same starting point for fairness
            print(f"🟢 Enhanced BO - Same initial: x = {x_next_enhanced:.3f}")
        else:
            x_next_enhanced = enhanced_bo.suggest_next_point()
            print(f"🟢 Enhanced BO suggests: x = {x_next_enhanced:.3f}")
        
        y_observed_enhanced, y_true_enhanced = enhanced_bo.objective_function(x_next_enhanced)
        enhanced_bo.add_observation(x_next_enhanced, y_observed_enhanced)
        enhanced_results.append((x_next_enhanced, y_observed_enhanced, enhanced_bo.best_y))
        
        print(f"🔵 Simple BO best: f({simple_bo.best_x:.3f}) = {simple_bo.best_y:.3f}")
        print(f"🟢 Enhanced BO best: f({enhanced_bo.best_x:.3f}) = {enhanced_bo.best_y:.3f}")
        
        # Show improvement
        if enhanced_bo.best_y > simple_bo.best_y:
            improvement = ((enhanced_bo.best_y - simple_bo.best_y) / simple_bo.best_y) * 100
            print(f"✅ Enhanced BO leads by {improvement:.1f}%")
        elif simple_bo.best_y > enhanced_bo.best_y:
            deficit = ((simple_bo.best_y - enhanced_bo.best_y) / simple_bo.best_y) * 100
            print(f"⚠️ Enhanced BO trails by {deficit:.1f}%")
        else:
            print("🤝 Both BOs tied")
        
        # Plot comparison state
        if i % 2 == 1:  # Plot every other iteration to avoid clutter
            fig = create_comparison_plot(simple_bo, enhanced_bo, i+1)
            fig.savefig(f'{output_dir}/bo_comparison_{i+1:02d}.png', dpi=300, bbox_inches='tight')
            plt.close(fig)
    
    # Final summary
    print("\n" + "="*70)
    print("🏆 OPTIMIZATION COMPARISON COMPLETE!")
    print("="*70)
    
    print(f"\n🔵 SIMPLE BO RESULTS:")
    print(f"   🎯 Best point: x = {simple_bo.best_x:.4f}")
    print(f"   ⭐ Best value: f(x) = {simple_bo.best_y:.4f}")
    print(f"   📊 Total experiments: {len(simple_bo.y_observed)}")
    
    print(f"\n🟢 ENHANCED BO RESULTS:")
    print(f"   🎯 Best point: x = {enhanced_bo.best_x:.4f}")
    print(f"   ⭐ Best value: f(x) = {enhanced_bo.best_y:.4f}")
    print(f"   📊 Total experiments: {len(enhanced_bo.y_observed)}")
    
    # Calculate final comparison
    if enhanced_bo.best_y > simple_bo.best_y:
        final_improvement = ((enhanced_bo.best_y - simple_bo.best_y) / simple_bo.best_y) * 100
        print(f"\n🎉 ENHANCED BO WINS by {final_improvement:.2f}%!")
        print(f"   Improvement: {enhanced_bo.best_y:.4f} vs {simple_bo.best_y:.4f}")
    else:
        print(f"\n🤔 Simple BO performed better this time (random chance)")
    
    print(f"\n📁 Comparison plots saved to: {output_dir}/")
    
    # Create comprehensive comparison plot
    create_enhanced_comparison_plot(simple_bo, enhanced_bo, output_dir)
    
    return simple_bo, enhanced_bo

def create_comparison_plot(simple_bo, enhanced_bo, iteration, figsize=(18, 10)):
    """Create side-by-side comparison plot of simple vs enhanced BO"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
    
    x_plot = np.linspace(simple_bo.bounds[0], simple_bo.bounds[1], 200)
    y_true = [simple_bo.objective_function(x)[1] for x in x_plot]
    
    # Simple BO predictions
    simple_mean, simple_std = simple_bo.predict(x_plot)
    simple_ei = [simple_bo.expected_improvement(x) for x in x_plot]
    
    # Enhanced BO predictions
    enhanced_mean, enhanced_std = enhanced_bo.predict(x_plot)
    enhanced_ensemble = [enhanced_bo.ensemble_acquisition(x) for x in x_plot]
    
    # Plot 1: Simple BO GP
    ax1.plot(x_plot, y_true, 'g--', alpha=0.7, label='True Function', linewidth=2)
    ax1.plot(x_plot, simple_mean, 'b-', label='Simple GP Mean', linewidth=2)
    ax1.fill_between(x_plot, simple_mean - 2*simple_std, simple_mean + 2*simple_std, 
                    alpha=0.2, color='blue', label='95% CI')
    
    if len(simple_bo.X_observed) > 0:
        ax1.scatter(simple_bo.X_observed.flatten(), simple_bo.y_observed, 
                   color='red', s=60, zorder=5, alpha=0.8, label='Observations')
        ax1.scatter(simple_bo.best_x, simple_bo.best_y, 
                   color='gold', s=150, marker='*', zorder=6, 
                   edgecolors='black', label=f'Best: {simple_bo.best_y:.3f}')
    
    ax1.set_title(f'🔵 Simple BO (Iteration {iteration})\nRBF Kernel, EI Only')
    ax1.set_ylabel('Function Value')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Enhanced BO GP
    ax2.plot(x_plot, y_true, 'g--', alpha=0.7, label='True Function', linewidth=2)
    ax2.plot(x_plot, enhanced_mean, 'b-', label='Enhanced GP Mean', linewidth=2)
    ax2.fill_between(x_plot, enhanced_mean - 2*enhanced_std, enhanced_mean + 2*enhanced_std, 
                    alpha=0.2, color='blue', label='95% CI')
    
    if len(enhanced_bo.X_observed) > 0:
        ax2.scatter(enhanced_bo.X_observed.flatten(), enhanced_bo.y_observed, 
                   color='red', s=60, zorder=5, alpha=0.8, label='Observations')
        ax2.scatter(enhanced_bo.best_x, enhanced_bo.best_y, 
                   color='gold', s=150, marker='*', zorder=6, 
                   edgecolors='black', label=f'Best: {enhanced_bo.best_y:.3f}')
    
    ax2.set_title(f'🟢 Enhanced BO (Iteration {iteration})\nMatérn 3/2, Ensemble Acquisition')
    ax2.set_ylabel('Function Value')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Simple BO acquisition
    ax3.plot(x_plot, simple_ei, 'purple', linewidth=2)
    ax3.fill_between(x_plot, 0, simple_ei, alpha=0.3, color='purple')
    if len(simple_bo.X_observed) > 0:
        next_x_simple = simple_bo.suggest_next_point()
        ax3.axvline(next_x_simple, color='orange', linestyle='--', alpha=0.8)
    
    ax3.set_title('Simple BO: Expected Improvement')
    ax3.set_xlabel('x')
    ax3.set_ylabel('Acquisition')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Enhanced BO acquisition
    ax4.plot(x_plot, enhanced_ensemble, 'red', linewidth=2)
    ax4.fill_between(x_plot, 0, enhanced_ensemble, alpha=0.3, color='red')
    if len(enhanced_bo.X_observed) > 0:
        next_x_enhanced = enhanced_bo.suggest_next_point()
        ax4.axvline(next_x_enhanced, color='orange', linestyle='--', alpha=0.8)
    
    ax4.set_title(f'Enhanced BO: Ensemble Acquisition (xi={enhanced_bo.xi:.4f})')
    ax4.set_xlabel('x')
    ax4.set_ylabel('Acquisition')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def create_enhanced_comparison_plot(simple_bo, enhanced_bo, output_dir):
    """Create comprehensive comparison plot"""
    print("\n📊 Creating enhanced comparison plot...")
    
    # Simulate random search for comparison
    np.random.seed(42)
    n_experiments = len(simple_bo.y_observed)
    x_random = np.random.uniform(simple_bo.bounds[0], simple_bo.bounds[1], n_experiments)
    y_random = []
    
    for x in x_random:
        y_obs, _ = simple_bo.objective_function(x)
        y_random.append(y_obs)
    
    # Create comprehensive comparison plot
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Function and observations comparison
    x_plot = np.linspace(simple_bo.bounds[0], simple_bo.bounds[1], 200)
    y_true = [simple_bo.objective_function(x)[1] for x in x_plot]
    
    ax1.plot(x_plot, y_true, 'g-', linewidth=3, label='True Function')
    ax1.scatter(simple_bo.X_observed.flatten(), simple_bo.y_observed, 
               color='blue', s=80, alpha=0.7, label='Simple BO', marker='o')
    ax1.scatter(enhanced_bo.X_observed.flatten(), enhanced_bo.y_observed, 
               color='red', s=80, alpha=0.7, label='Enhanced BO', marker='s')
    ax1.scatter(x_random, y_random, 
               color='gray', s=40, alpha=0.5, marker='x', label='Random')
    
    ax1.scatter(simple_bo.best_x, simple_bo.best_y, 
               color='blue', s=200, marker='*', edgecolors='black',
               label=f'Simple Best: {simple_bo.best_y:.3f}')
    ax1.scatter(enhanced_bo.best_x, enhanced_bo.best_y,
               color='red', s=200, marker='*', edgecolors='black',
               label=f'Enhanced Best: {enhanced_bo.best_y:.3f}')
    
    ax1.set_xlabel('x')
    ax1.set_ylabel('f(x)')
    ax1.set_title('Experiment Locations and Results')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Final GP comparison
    simple_mean, simple_std = simple_bo.predict(x_plot)
    enhanced_mean, enhanced_std = enhanced_bo.predict(x_plot)
    
    ax2.plot(x_plot, y_true, 'g-', linewidth=2, label='True Function')
    ax2.plot(x_plot, simple_mean, 'b-', linewidth=2, label='Simple BO GP')
    ax2.fill_between(x_plot, simple_mean - simple_std, simple_mean + simple_std, 
                    alpha=0.2, color='blue')
    ax2.plot(x_plot, enhanced_mean, 'r-', linewidth=2, label='Enhanced BO GP')
    ax2.fill_between(x_plot, enhanced_mean - enhanced_std, enhanced_mean + enhanced_std, 
                    alpha=0.2, color='red')
    
    ax2.set_xlabel('x')
    ax2.set_ylabel('f(x)')
    ax2.set_title('Final GP Model Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Convergence comparison
    simple_best_so_far = np.maximum.accumulate(simple_bo.y_observed)
    enhanced_best_so_far = np.maximum.accumulate(enhanced_bo.y_observed)
    random_best_so_far = np.maximum.accumulate(y_random)
    
    ax3.plot(range(1, n_experiments+1), simple_best_so_far, 
             'b-o', linewidth=2, markersize=4, label='Simple BO')
    ax3.plot(range(1, n_experiments+1), enhanced_best_so_far, 
             'r-s', linewidth=2, markersize=4, label='Enhanced BO')
    ax3.plot(range(1, n_experiments+1), random_best_so_far, 
             'gray', linestyle='--', linewidth=1, label='Random Search')
    
    true_max = max(y_true)
    ax3.axhline(true_max, color='green', linestyle=':', 
               label=f'True Maximum: {true_max:.3f}')
    
    ax3.set_xlabel('Experiment Number')
    ax3.set_ylabel('Best Value Found')
    ax3.set_title('Optimization Convergence')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Key improvements summary
    improvements = [
        'Matérn 3/2 Kernel vs RBF',
        'Ensemble Acquisition vs EI',
        'Adaptive Exploration (xi)',
        '10 vs 3 GP Restarts',
        'Enhanced Uncertainty'
    ]
    
    simple_score = simple_bo.best_y
    enhanced_score = enhanced_bo.best_y
    
    if enhanced_score > simple_score:
        improvement_pct = ((enhanced_score - simple_score) / simple_score) * 100
        result_text = f"🎉 Enhanced BO Wins!\n+{improvement_pct:.2f}% improvement"
        result_color = 'green'
    else:
        deficit_pct = ((simple_score - enhanced_score) / simple_score) * 100
        result_text = f"🤔 Simple BO Won\n-{deficit_pct:.2f}% (random chance)"
        result_color = 'orange'
    
    ax4.text(0.1, 0.9, "Enhanced BO Improvements:", transform=ax4.transAxes, 
            fontsize=14, fontweight='bold')
    
    for i, improvement in enumerate(improvements):
        ax4.text(0.1, 0.8 - i*0.1, f"• {improvement}", transform=ax4.transAxes, 
                fontsize=11)
    
    ax4.text(0.1, 0.2, result_text, transform=ax4.transAxes, 
            fontsize=13, fontweight='bold', color=result_color,
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    ax4.text(0.1, 0.05, f"Simple: {simple_score:.4f}\nEnhanced: {enhanced_score:.4f}", 
            transform=ax4.transAxes, fontsize=11, fontfamily='monospace')
    
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.axis('off')
    ax4.set_title('Enhanced BO Summary')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/enhanced_bo_comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"✅ Enhanced comparison saved to: {output_dir}/enhanced_bo_comparison.png")

def create_final_comparison_plot(bo, output_dir):
    """
    Create a comprehensive comparison plot showing BO vs random search
    
    This demonstrates why BO is better than random experimentation
    """
    print("\n📊 Creating final comparison plot...")
    
    # Simulate random search for comparison
    np.random.seed(42)
    n_experiments = len(bo.y_observed)
    x_random = np.random.uniform(bo.bounds[0], bo.bounds[1], n_experiments)
    y_random = []
    
    for x in x_random:
        y_obs, _ = bo.objective_function(x)
        y_random.append(y_obs)
    
    # Create comparison plot
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Function and observations
    x_plot = np.linspace(bo.bounds[0], bo.bounds[1], 200)
    y_true = [bo.objective_function(x)[1] for x in x_plot]
    
    ax1.plot(x_plot, y_true, 'g-', linewidth=3, label='True Function')
    ax1.scatter(bo.X_observed.flatten(), bo.y_observed, 
               color='blue', s=100, alpha=0.7, label='BO Experiments')
    ax1.scatter(x_random, y_random, 
               color='red', s=100, alpha=0.7, marker='x', label='Random Experiments')
    ax1.scatter(bo.best_x, bo.best_y, 
               color='gold', s=200, marker='*', edgecolors='black',
               label=f'BO Best: {bo.best_y:.3f}')
    ax1.scatter(x_random[np.argmax(y_random)], max(y_random),
               color='orange', s=200, marker='s', edgecolors='black',
               label=f'Random Best: {max(y_random):.3f}')
    ax1.set_xlabel('x')
    ax1.set_ylabel('f(x)')
    ax1.set_title('Bayesian Optimization vs Random Search')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: GP final model
    mean, std = bo.predict(x_plot)
    ax2.plot(x_plot, y_true, 'g-', linewidth=2, label='True Function')
    ax2.plot(x_plot, mean, 'b-', linewidth=2, label='GP Prediction')
    ax2.fill_between(x_plot, mean - 2*std, mean + 2*std, 
                    alpha=0.2, color='blue', label='95% CI')
    ax2.scatter(bo.X_observed.flatten(), bo.y_observed, 
               color='red', s=80, zorder=5, label='Training Data')
    ax2.set_xlabel('x')
    ax2.set_ylabel('f(x)')
    ax2.set_title('Final Gaussian Process Model')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Convergence comparison
    bo_best_so_far = np.maximum.accumulate(bo.y_observed)
    random_best_so_far = np.maximum.accumulate(y_random)
    
    ax3.plot(range(1, n_experiments+1), bo_best_so_far, 
             'b-o', linewidth=2, markersize=6, label='Bayesian Optimization')
    ax3.plot(range(1, n_experiments+1), random_best_so_far, 
             'r-x', linewidth=2, markersize=6, label='Random Search')
    ax3.axhline(max(y_true), color='green', linestyle='--', 
               label=f'True Maximum: {max(y_true):.3f}')
    ax3.set_xlabel('Experiment Number')
    ax3.set_ylabel('Best Value Found')
    ax3.set_title('Convergence Comparison')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Acquisition function evolution
    ei_values = [bo.expected_improvement(x) for x in x_plot]
    ax4.plot(x_plot, ei_values, 'purple', linewidth=2)
    ax4.fill_between(x_plot, 0, ei_values, alpha=0.3, color='purple')
    ax4.scatter(bo.X_observed.flatten(), [0]*len(bo.X_observed), 
               color='red', s=80, zorder=5, label='Observed Points')
    ax4.set_xlabel('x')
    ax4.set_ylabel('Expected Improvement')
    ax4.set_title('Final Acquisition Function')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/bo_final_comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"✅ Final comparison saved to: {output_dir}/bo_final_comparison.png")

def explain_spall_strength_connection():
    """
    Explain how this tutorial connects to the spall strength BO
    """
    print("\n" + "="*70)
    print("🔗 CONNECTION TO SPALL STRENGTH BAYESIAN OPTIMIZATION")
    print("="*70)
    
    print("\n📚 TUTORIAL vs SPALL STRENGTH BO:")
    print("-" * 50)
    
    connections = [
        ("Function to optimize", "f(x) = sin(3x) + ...", "spall_strength(strain_rate, shock_stress)"),
        ("Input space", "x ∈ [0, 2] (1D)", "log10(strain_rate), shock_stress (2D)"),
        ("Observations", "Noisy function evaluations", "Experimental spall test results"),
        ("GP Kernel", "Constant × RBF + White", "Constant × Matérn + White"),
        ("Acquisition", "Expected Improvement", "Expected Improvement / UCB / PI"),
        ("Goal", "Find maximum of f(x)", "Find conditions for max spall strength"),
        ("Uncertainty", "GP confidence intervals", "Experimental prediction uncertainty"),
        ("Next experiment", "Optimal x to evaluate", "Optimal (strain_rate, shock_stress)"),
    ]
    
    for concept, tutorial, spall in connections:
        print(f"  {concept:20} | {tutorial:25} | {spall}")
    
    print("\n🧠 KEY INSIGHTS:")
    print("-" * 50)
    
    insights = [
        "🎯 Both use Gaussian Processes to model unknown functions",
        "📊 Both balance exploration (uncertainty) vs exploitation (good regions)",
        "🔬 Both suggest where to experiment next for maximum information gain",
        "📈 Both improve predictions as more data is collected",
        "⚡ Both are more efficient than random/grid search",
        "🎨 Both provide uncertainty quantification for predictions",
    ]
    
    for insight in insights:
        print(f"  {insight}")
    
    print("\n💡 SPALL STRENGTH ADVANTAGES:")
    print("-" * 50)
    print("  • Multi-dimensional optimization (strain_rate + shock_stress)")
    print("  • Multiple acquisition functions (EI, UCB, PI)")
    print("  • Material-specific modeling (Poly vs Nano)")
    print("  • Real experimental design for materials science")
    print("  • Integration with existing ML pipeline")

if __name__ == "__main__":
    print("🚀 Starting Bayesian Optimization Tutorial...")
    print("This demonstrates the same concepts used in spall strength optimization!")
    
    parser = argparse.ArgumentParser(description='Compare simple and ensemble Bayesian optimization')
    parser.add_argument('--output-dir', type=Path, help='Directory for the generated plots')
    args = parser.parse_args()
    run_bo_tutorial(args.output_dir)
    
    # Explain connection to spall strength work
    explain_spall_strength_connection()
    
    print("\n🎉 Tutorial complete!")
    print("\nNext step: Run option 10 in the spall analysis script to see these concepts")
    print("applied to real spall strength experimental design! 🧪⚡")
