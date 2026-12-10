# Kernel Types in Enhanced Bayesian Optimization

## Overview
The enhanced Bayesian optimization uses 4 main kernel types, each with a **Linear Regression Mean Function**. The key insight is that these kernels work on the **residuals** after subtracting the linear regression prediction, not on the raw data.

## How It Works

### 1. **linear_matern** - Matern_3/2 with Linear Regression Mean
```python
kernels['Linear + Matern_3/2'] = (
    C(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=1.5)
)
```

**Mathematical Formulation:**
- **Mean Function**: f(x) = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
- **Kernel**: k(xᵢ, xⱼ) = σ² × Matern_3/2(d(xᵢ, xⱼ))
- **Matern_3/2**: k(r) = (1 + √3r/l) × exp(-√3r/l), where r = ||xᵢ - xⱼ|| and l = length_scale

**Process:**
1. Fit linear regression: y = β₀ + β₁x₁ + β₂x₂ + ε
2. Calculate residuals: r = y - (β₀ + β₁x₁ + β₂x₂)
3. GP learns: r ~ GP(0, Matern_3/2 kernel)
4. Final prediction: ŷ = (β₀ + β₁x₁ + β₂x₂) + GP_prediction

### 2. **rbf_linear** - RBF with Linear Regression Mean
```python
kernels['RBF + Linear'] = (
    C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0)
)
```

**Mathematical Formulation:**
- **Mean Function**: f(x) = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
- **Kernel**: k(xᵢ, xⱼ) = σ² × exp(-||xᵢ - xⱼ||²/(2l²))
- **RBF**: k(r) = exp(-r²/(2l²)), where r = ||xᵢ - xⱼ|| and l = length_scale

**Process:**
1. Fit linear regression: y = β₀ + β₁x₁ + β₂x₂ + ε
2. Calculate residuals: r = y - (β₀ + β₁x₁ + β₂x₂)
3. GP learns: r ~ GP(0, RBF kernel)
4. Final prediction: ŷ = (β₀ + β₁x₁ + β₂x₂) + GP_prediction

### 3. **matern52_linear** - Matern_5/2 with Linear Regression Mean
```python
kernels['Matern_5/2 + Linear'] = (
    C(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5)
)
```

**Mathematical Formulation:**
- **Mean Function**: f(x) = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
- **Kernel**: k(xᵢ, xⱼ) = σ² × Matern_5/2(d(xᵢ, xⱼ))
- **Matern_5/2**: k(r) = (1 + √5r/l + 5r²/(3l²)) × exp(-√5r/l)

**Process:**
1. Fit linear regression: y = β₀ + β₁x₁ + β₂x₂ + ε
2. Calculate residuals: r = y - (β₀ + β₁x₁ + β₂x₂)
3. GP learns: r ~ GP(0, Matern_5/2 kernel)
4. Final prediction: ŷ = (β₀ + β₁x₁ + β₂x₂) + GP_prediction

### 4. **rq_linear** - RationalQuadratic with Linear Regression Mean
```python
kernels['RationalQuadratic + Linear'] = (
    C(1.0, (1e-3, 1e3)) * RationalQuadratic(length_scale=1.0, alpha=1.0)
)
```

**Mathematical Formulation:**
- **Mean Function**: f(x) = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
- **Kernel**: k(xᵢ, xⱼ) = σ² × (1 + ||xᵢ - xⱼ||²/(2αl²))^(-α)
- **RationalQuadratic**: k(r) = (1 + r²/(2αl²))^(-α), where α controls the smoothness

**Process:**
1. Fit linear regression: y = β₀ + β₁x₁ + β₂x₂ + ε
2. Calculate residuals: r = y - (β₀ + β₁x₁ + β₂x₂)
3. GP learns: r ~ GP(0, RationalQuadratic kernel)
4. Final prediction: ŷ = (β₀ + β₁x₁ + β₂x₂) + GP_prediction

## Key Components

### ConstantKernel (C)
```python
C(1.0, (1e-3, 1e3))
```
- **Purpose**: Multiplicative constant that scales the kernel
- **Range**: [0.001, 1000] - allows the kernel to be optimized
- **Effect**: Controls the overall magnitude of the kernel function

### WhiteKernel
```python
WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-8, 1e-3))
```
- **Purpose**: Adds noise to the kernel for numerical stability
- **Effect**: k(xᵢ, xⱼ) = σ²ₙ if i=j, 0 otherwise
- **Range**: [10⁻⁸, 10⁻³] - very small noise levels

## Training Process

```python
# 1. Fit linear regression mean function
mean_function.fit(X_train, y_train)
mean_predictions = mean_function(X_train)

# 2. Calculate residuals
residuals = y_train - mean_predictions

# 3. Fit GP on residuals
gp.fit(X_train, residuals)  # GP learns deviations from linear trend
```

## Prediction Process

```python
# 1. Get linear regression prediction
linear_pred = mean_function(X_new)

# 2. Get GP prediction (residuals)
gp_residual_pred = gp.predict(X_new)

# 3. Combine predictions
final_prediction = linear_pred + gp_residual_pred
```

## Kernel Characteristics

| Kernel Type | Smoothness | Length Scale Sensitivity | Best For |
|-------------|------------|-------------------------|----------|
| **RBF** | Very Smooth | High | Smooth, continuous functions |
| **Matern_3/2** | Medium | Medium | Functions with some roughness |
| **Matern_5/2** | Smooth | Medium | Functions with moderate smoothness |
| **RationalQuadratic** | Variable | Low | Multi-scale patterns |

## Advantages of This Approach

1. **Linear Trend Capture**: Linear regression captures the main trend in the data
2. **Non-linear Deviations**: GP learns the complex deviations from the linear trend
3. **Better Extrapolation**: Linear component helps with extrapolation beyond training data
4. **Interpretability**: Linear coefficients provide interpretable insights
5. **Robustness**: Less sensitive to kernel choice since linear trend is handled separately

## Example from Your Data

From the output, we can see:
- **Poly Material**: Linear regression R² = 0.8056 (strong linear trend)
- **Nano Material**: Linear regression R² = 0.3484 (weaker linear trend)

This means:
- **Poly**: Most of the variation is captured by linear regression, GP handles fine details
- **Nano**: More complex non-linear patterns, GP plays a larger role
