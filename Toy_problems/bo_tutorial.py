#!/usr/bin/env python3
"""
Enhanced BO Tutorial Benchmark

- Compares Simple BO (RBF + EI) vs Enhanced BO (ensemble acquisitions)
- Supports composable kernel options for Enhanced BO
- Generates plots and a summary CSV in example_results/bo_tutorial
"""

import os
from pathlib import Path
import math
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Tuple, Dict

from ML_operations import EnhancedBayesianOptimization

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
from scipy.stats import norm

# ----------------------- Problem definition -----------------------

def tutorial_function(x: np.ndarray) -> np.ndarray:
    """1D test function: smooth, multi-modal-ish but benign for BO.
    Domain: x in [0, 1].
    """
    x = np.asarray(x).reshape(-1)
    # Smooth function with a small bump and global slope
    return 0.6 * np.sin(6 * x) + 1.2 * x + 1.0

@dataclass
class BOResult:
    xs: List[float]
    ys: List[float]
    best_xs: List[float]
    best_ys: List[float]
    kernel: str

# ----------------------- Simple BO (baseline) -----------------------

class SimpleBO:
    def __init__(self, xi: float = 0.01, n_restarts: int = 10, random_state: int = 42):
        self.xi = xi
        self.n_restarts = n_restarts
        self.random_state = np.random.RandomState(random_state)
        self.gp = GaussianProcessRegressor(
            kernel=C(1.0, (1e-3, 1e3)) * RBF(length_scale=0.2, length_scale_bounds=(1e-2, 10.0)) +
                   WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-8, 1e-3)),
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=5,
            random_state=random_state
        )
        self.X = None
        self.y = None

    def expected_improvement(self, X: np.ndarray, best_y: float) -> np.ndarray:
        mu, sigma = self.gp.predict(X, return_std=True)
        sigma = np.maximum(sigma, 1e-12)
        z = (mu - best_y - self.xi) / sigma
        return (mu - best_y - self.xi) * norm.cdf(z) + sigma * norm.pdf(z)

    def suggest(self, bounds: Tuple[float, float], n_grid: int = 2000) -> float:
        grid = np.linspace(bounds[0], bounds[1], n_grid).reshape(-1, 1)
        acq = self.expected_improvement(grid, np.max(self.y))
        return float(grid[np.argmax(acq), 0])

    def run(self, f, bounds=(0.0, 1.0), n_init=3, n_iter=8) -> BOResult:
        # Initialize
        X = self.random_state.uniform(bounds[0], bounds[1], size=n_init).reshape(-1, 1)
        y = f(X).reshape(-1, 1)
        self.X, self.y = X, y
        best_xs, best_ys = [float(X[np.argmax(y), 0])], [float(np.max(y))]

        # Optimize
        for _ in range(n_iter):
            self.gp.fit(self.X, self.y.ravel())
            x_next = self.suggest(bounds)
            y_next = float(f([[x_next]])[0])
            self.X = np.vstack([self.X, [[x_next]]])
            self.y = np.vstack([self.y, [[y_next]]])
            best_ys.append(float(np.max(self.y)))
            best_xs.append(float(self.X[np.argmax(self.y), 0]) )

        return BOResult(
            xs=self.X.ravel().tolist(),
            ys=self.y.ravel().tolist(),
            best_xs=best_xs,
            best_ys=best_ys,
            kernel='RBF'
        )

# ----------------------- Enhanced BO wrapper -----------------------

def run_enhanced_bo(kernel_types: List[str], bounds=(0.0, 1.0), n_init=3, n_iter=8, random_state=42) -> BOResult:
    rng = np.random.RandomState(random_state)

    # Collect initial data
    X = rng.uniform(bounds[0], bounds[1], size=n_init).reshape(-1, 1)
    y = tutorial_function(X)

    # Enhanced BO expects 2D features. We'll pass a single feature.
    ebo = EnhancedBayesianOptimization(
        acquisition_functions=['ei', 'ucb', 'pi'],
        batch_size=1,
        constraint_handling=False,
        physics_informed=False,
        adaptive_exploration=True,
        random_state=random_state
    )

    # Fit initially with selected kernels
    ebo.fit(X, y, feature_names=['x'], target_name='f(x)', kernel_types=kernel_types)

    best_xs = [float(X[np.argmax(y), 0])]
    best_ys = [float(np.max(y))]

    for _ in range(n_iter):
        # Suggest one candidate in bounds
        # Build a dense candidate set in [0,1]
        candidates = np.linspace(bounds[0], bounds[1], 2000).reshape(-1, 1)
        mean_pred, total_unc, _, _ = ebo.predict_ensemble_with_uncertainty(candidates)

        # Build ensemble acquisition similar to internal logic (approximate):
        # Use EI + UCB + PI with fixed weights matching the class defaults
        xi = ebo.xi if hasattr(ebo, 'xi') else 0.01
        kappa = ebo.kappa if hasattr(ebo, 'kappa') else 2.576
        best_y = np.max(y)
        sigma = np.maximum(total_unc, 1e-12)
        z = (mean_pred - best_y - xi) / sigma
        ei = (mean_pred - best_y - xi) * norm.cdf(z) + sigma * norm.pdf(z)
        ucb = mean_pred + kappa * sigma
        pi = norm.cdf(z)
        acq = 0.5 * ei + 0.3 * ucb + 0.2 * pi

        x_next = float(candidates[np.argmax(acq), 0])
        y_next = float(tutorial_function([[x_next]])[0])

        # Update model
        X = np.vstack([X, [[x_next]]])
        y = np.hstack([y, [y_next]])
        ebo.fit(X, y, feature_names=['x'], target_name='f(x)', kernel_types=kernel_types)

        best_ys.append(float(np.max(y)))
        best_xs.append(float(X[np.argmax(y), 0]) )

    return BOResult(
        xs=X.ravel().tolist(),
        ys=y.ravel().tolist(),
        best_xs=best_xs,
        best_ys=best_ys,
        kernel='+'.join(kernel_types) if kernel_types else 'auto'
    )

# ----------------------- Plotting -----------------------

def plot_final_comparison(out_dir: str, simple: BOResult, enhanced: BOResult, bounds=(0.0, 1.0)) -> str:
    os.makedirs(out_dir, exist_ok=True)

    xs = np.linspace(bounds[0], bounds[1], 400)
    f_true = tutorial_function(xs)

    plt.figure(figsize=(10, 6))
    # True function
    plt.plot(xs, f_true, 'k--', lw=2, label='True f(x)')
    # Observations
    plt.scatter(simple.xs, simple.ys, c='tab:blue', s=25, alpha=0.7, label='Simple BO samples')
    plt.scatter(enhanced.xs, enhanced.ys, c='tab:green', s=25, alpha=0.7, label='Enhanced BO samples')
    # Best points
    plt.axvline(simple.best_xs[-1], color='tab:blue', ls=':', lw=2, label=f'Simple best x={simple.best_xs[-1]:.4f}')
    plt.axvline(enhanced.best_xs[-1], color='tab:green', ls='-.', lw=2, label=f'Enhanced best x={enhanced.best_xs[-1]:.4f}')

    # Titles and labels
    improv = (enhanced.best_ys[-1] - simple.best_ys[-1]) / max(1e-9, simple.best_ys[-1]) * 100
    plt.title(f'Enhanced vs Simple BO on Tutorial Function (Improvement: {improv:.2f}%)')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(out_dir, 'enhanced_bo_comparison.png')
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path

# ----------------------- Main -----------------------

def main():
    parser = argparse.ArgumentParser(description='Enhanced BO Tutorial Benchmark')
    parser.add_argument('--out_dir', default=str(Path(__file__).resolve().parents[1] / 'runs/toy_modular'), help='Output directory')
    parser.add_argument('--iters', type=int, default=8, help='BO iterations (beyond initialization)')
    parser.add_argument('--init', type=int, default=3, help='Initial random points')
    parser.add_argument('--kernels', type=str, default='matern52_linear',
                        help='Comma-separated kernel types for Enhanced BO (e.g., linear_matern,rbf_linear,pure_rbf)')
    args = parser.parse_args()

    out_dir = args.out_dir
    n_iter = args.iters
    n_init = args.init
    kernel_types = [k.strip() for k in args.kernels.split(',') if k.strip()]

    print('🚀 Running BO Tutorial Benchmark')
    print(f' - Output dir: {out_dir}')
    print(f' - Iterations: {n_iter}, Init: {n_init}')
    print(f' - Enhanced kernels: {kernel_types}')

    # Run baseline
    simple_bo = SimpleBO(xi=0.01, n_restarts=10, random_state=42)
    simple_res = simple_bo.run(tutorial_function, bounds=(0.0, 1.0), n_init=n_init, n_iter=n_iter)

    # Run enhanced
    enhanced_res = run_enhanced_bo(kernel_types=kernel_types, bounds=(0.0, 1.0), n_init=n_init, n_iter=n_iter, random_state=42)

    # Summary
    best_simple_x, best_simple_y = simple_res.best_xs[-1], simple_res.best_ys[-1]
    best_enhanced_x, best_enhanced_y = enhanced_res.best_xs[-1], enhanced_res.best_ys[-1]
    improvement = (best_enhanced_y - best_simple_y) / max(1e-9, best_simple_y) * 100

    print('\n📊 Final Comparison:')
    print(f' - Simple BO:    x = {best_simple_x:.4f}, f(x) = {best_simple_y:.4f}')
    print(f' - Enhanced BO:  x = {best_enhanced_x:.4f}, f(x) = {best_enhanced_y:.4f}')
    print(f' - Improvement:  {improvement:.2f}%')

    # Save CSV summary
    os.makedirs(out_dir, exist_ok=True)
    np.savetxt(os.path.join(out_dir, 'simple_best_curve.csv'), np.c_[np.arange(len(simple_res.best_ys)), simple_res.best_ys], delimiter=',', header='iter,best_y', comments='')
    np.savetxt(os.path.join(out_dir, 'enhanced_best_curve.csv'), np.c_[np.arange(len(enhanced_res.best_ys)), enhanced_res.best_ys], delimiter=',', header='iter,best_y', comments='')

    # Plot
    plot_path = plot_final_comparison(out_dir, simple_res, enhanced_res)
    print(f'🖼️ Saved comparison plot: {plot_path}')

    # Print kernel info
    print(f'🔧 Simple kernel: {simple_res.kernel}, Enhanced kernels: {enhanced_res.kernel}')

if __name__ == '__main__':
    main()
