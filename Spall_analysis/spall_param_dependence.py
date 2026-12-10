# spall_param_dependence.py
"""
Analysis of spall strength parameter dependence.
This script analyzes how various parameters affect spall strength in different materials.
"""

# %%
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os
from matplotlib import rcParams

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

# Set publication quality plot parameters
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.titlesize': 18,
    'axes.linewidth': 1.5,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'lines.linewidth': 2,
    'lines.markersize': 8,
    'savefig.dpi': 600,
    'savefig.format': 'png',
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'figure.dpi': 600,
    'figure.figsize': (8, 6)
})

project_dir = Path(__file__).resolve().parents[1]
plots_dir = project_dir / 'runs/parameter_dependence'
plots_dir.mkdir(parents=True, exist_ok=True)

# 1. Load data
data_path = project_dir / 'data/copper_spall_aug2025.csv'
if not data_path.exists():
    raise FileNotFoundError(f"Data file not found at {data_path}")

df = pd.read_csv(data_path)

# 2. Parse Launch ID → Row, Column (expects strings like 'R3C5')
def parse_rc(s):
    """
    Parse launch ID string to extract row and column numbers.
    
    Args:
        s (str): Launch ID string in format 'R{row}C{column}'
        
    Returns:
        tuple: (row, column) as integers, or (np.nan, np.nan) if parsing fails
    """
    m = re.search(r'R(\d+)C(\d+)', str(s))
    return (int(m.group(1)), int(m.group(2))) if m else (np.nan, np.nan)

df[['Row', 'Column']] = df['Launch ID'].apply(lambda s: pd.Series(parse_rc(s)))

# Convert Row and Column to strings, filling missing as 'missing'
df['Row'] = df['Row'].apply(lambda x: str(int(x)) if pd.notna(x) else 'missing')
df['Column'] = df['Column'].apply(lambda x: str(int(x)) if pd.notna(x) else 'missing')

# 3. Define feature groups & target
measured_features = [
    'Laser Energy',
    'Return Signal Strength',
    'Sample Thickness',
    'Base Pressure'
]
calculated_features = [
    'Strain Rate (s^-1)',
    'Hugoniot Stress (GPa)',
    'Rise Slope (m/s/s)',
    'Pullback Slope (m/s/s)',
    'Recompression Slope (m/s/s)'
]
target = 'Spall Strength (GPa)'

# 4. Loop per material
for mat in df['Material'].unique():
    df_mat = df[df['Material'] == mat]
    n = len(df_mat)
    if n < 10:
        print(f"Skipping {mat}: only {n} valid rows")
        continue

    for feature_group, group_name in zip([measured_features, calculated_features], ['measured', 'calculated']):
        # Drop rows with missing values in the current feature group or target
        df_group = df_mat.dropna(subset=feature_group + [target])
        if len(df_group) < 10:
            print(f"Skipping {mat} {group_name}: only {len(df_group)} valid rows")
            continue
        X = df_group[feature_group]
        y = df_group[target]

        # Preprocessing pipeline (all numeric)
        numeric_cols = feature_group
        num_pipe = Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler())
        ])
        preproc = ColumnTransformer([
            ('num', num_pipe, numeric_cols)
        ])
        pipe = Pipeline([
            ('prep', preproc),
            ('rf', RandomForestRegressor(n_estimators=200, random_state=42))
        ])

        # Train/test split
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        pipe.fit(X_tr, y_tr)

        # Evaluate
        y_pred = pipe.predict(X_te)
        print(f"\n=== {mat} ({group_name}, n={len(df_group)}) ===")
        print(f"Test R²:  {r2_score(y_te, y_pred):.3f}")
        print(f"Test RMSE: {np.sqrt(mean_squared_error(y_te, y_pred)):.3f} GPa")

        # Feature importances
        fnames = numeric_cols.copy()
        imps = pipe.named_steps['rf'].feature_importances_
        fi = pd.Series(imps, index=fnames).sort_values(ascending=False)

        # Plot top 8 drivers
        plt.figure(figsize=(10, 6))
        ax = fi.head(8)[::-1].plot.barh(color='#2E86C1')
        plt.title(f"{mat} ({group_name}): Top 8 Drivers of Spall Strength", fontsize=16, pad=20, fontweight='bold')
        plt.xlabel("Feature Importance", fontsize=14, fontweight='bold')
        plt.ylabel("Features", fontsize=14, fontweight='bold')
        for i, v in enumerate(fi.head(8)[::-1]):
            ax.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=12)
        ax.grid(True, alpha=0.3)
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)
        plt.tight_layout()
        plt.savefig(plots_dir / f'{mat}_feature_importance_{group_name}.png', dpi=600, bbox_inches='tight')
        plt.show()

# Save a summary of results with enhanced formatting
results = []
for mat in df['Material'].unique():
    df_mat = df[df['Material'] == mat].dropna(subset=measured_features + calculated_features + [target])
    n = len(df_mat)
    if n < 10:
        continue
    
    for feature_group, group_name in zip([measured_features, calculated_features], ['measured', 'calculated']):
        X = df_mat[feature_group]
        y = df_mat[target]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        pipe = Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
            ('rf', RandomForestRegressor(n_estimators=200, random_state=42))
        ])
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)
        
        results.append({
            'Material': mat,
            'Feature Group': group_name,
            'Sample Size': n,
            'R² Score': r2_score(y_te, y_pred),
            'RMSE (GPa)': np.sqrt(mean_squared_error(y_te, y_pred))
        })

# Create and save results summary with enhanced formatting
results_df = pd.DataFrame(results)
results_df = results_df.round(3)  # Round to 3 decimal places
results_df.to_csv(plots_dir / 'model_performance_summary.csv', index=False)

# Create a summary plot
plt.figure(figsize=(10, 6))
x = np.arange(len(results_df))
width = 0.35

fig, ax1 = plt.subplots(figsize=(10, 6))
ax2 = ax1.twinx()

# Plot R² scores
bars1 = ax1.bar(x - width/2, results_df['R² Score'], width, label='R² Score', color='#2E86C1')
ax1.set_ylabel('R² Score', fontsize=14, fontweight='bold')
ax1.set_ylim(0, 1)

# Plot RMSE
bars2 = ax2.bar(x + width/2, results_df['RMSE (GPa)'], width, label='RMSE (GPa)', color='#E74C3C')
ax2.set_ylabel('RMSE (GPa)', fontsize=14, fontweight='bold')

# Customize the plot
ax1.set_xlabel('Material', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(results_df['Material'], rotation=45, ha='right')
plt.title('Model Performance by Material', fontsize=16, pad=20, fontweight='bold')

# Add legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=12)

# Enhance grid and spines
ax1.grid(True, alpha=0.3)
for spine in ax1.spines.values():
    spine.set_linewidth(1.5)

plt.tight_layout()
plt.savefig(plots_dir / 'model_performance_summary.png', dpi=600, bbox_inches='tight')
plt.show()

print(f"\nPlots and results have been saved in: {plots_dir}")
# %%