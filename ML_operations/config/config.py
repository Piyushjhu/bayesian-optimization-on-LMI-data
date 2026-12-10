"""
Configuration file for ML Operations Package

This file contains all user-configurable parameters for the spall strength analysis.

USER-DEFINED INPUTS (Edit these values as needed):
==================================================
"""

# =============================================================================
# USER-DEFINED INPUTS - EDIT THESE VALUES AS NEEDED
# =============================================================================

# Outlier Detection Thresholds
USER_REGRESSION_SIGMA_THRESHOLD = 1.5     # Threshold for regression outliers (2.0 = 2-sigma rule)
USER_FEATURE_SIGMA_THRESHOLD = 2.0         # Threshold for feature outliers (2.0 = 2-sigma rule)
USER_DOMAIN_OUTLIER_CHOICE = 3             # Domain outlier aggressiveness: 1=Conservative, 2=Moderate, 3=Aggressive, 4=Very Aggressive

# K-Nearest Neighbors Parameters
USER_N_NEIGHBORS = 5                       # Number of neighbors for domain outlier detection
USER_K_NEIGHBORS_AGGRESSIVE = 3            # Number of neighbors for aggressive domain outlier detection

# Bayesian Optimization Settings
USER_BATCH_SIZE = 5                        # Number of experiments to suggest in each batch
USER_N_CANDIDATES = 2000                   # Number of candidate points for batch selection
USER_N_GPS = 3                             # Number of Gaussian Processes in ensemble

# Exploration Parameters
USER_XI = 0.01                             # Exploration-exploitation trade-off parameter
USER_KAPPA = 2.576                         # Exploration parameter for UCB acquisition function
USER_ADAPTIVE_EXPLORATION = True           # Enable adaptive exploration parameters

# Noise Levels for GP Ensemble
USER_NOISE_LEVELS = [1e-6, 1e-4, 1e-2]    # Noise levels for Gaussian Process ensemble

# Acquisition Function Weights
USER_ACQUISITION_WEIGHTS = {'ei': 0.4, 'ucb': 0.3, 'pi': 0.2, 'entropy': 0.1}  # Weights for ensemble

# Physics Constraints
USER_STRAIN_RATE_MIN = 5.5                 # Minimum strain rate (log10 scale)
USER_STRAIN_RATE_MAX = 6.8                 # Maximum strain rate (log10 scale)
USER_SHOCK_STRESS_MIN = 5.0                # Minimum shock stress (GPa)
USER_SHOCK_STRESS_MAX = 60.0               # Maximum shock stress (GPa)

# Visualization Settings
USER_GENERATE_3D_SURFACES = True           # Generate 3D surface plots
USER_GENERATE_2D_PLOTS = True              # Generate 2D plots
USER_GENERATE_PNG_PLOTS = True             # Generate PNG plots
USER_GENERATE_HTML_PLOTS = True            # Generate HTML plots

# Plot Styling Parameters
USER_FIGURE_SIZE = (16, 6)                 # Figure size (width, height) in inches
USER_DPI = 300                             # DPI for PNG plots
USER_COLOR_SCHEME = "viridis"              # Color scheme for plots
USER_SURFACE_OPACITY = 0.8                 # Opacity for 3D surface plots
USER_ASPECT_RATIO = "1:1:1"                # Aspect ratio for 3D plots

# GIF Configuration
USER_GIF_DURATION = 2.0                    # Duration of GIF animations in seconds
USER_GIF_FPS = 10                          # Frames per second for GIF animations

# =============================================================================
# END USER-DEFINED INPUTS
# =============================================================================

from dataclasses import dataclass, field
from typing import List, Tuple, Optional

@dataclass
class AnalysisConfig:
    """Configuration for the main analysis"""
    
    # Data file configuration
    data_file: str = "spall_data.csv"
    
    # Feature and target columns
    feature_columns: List[str] = None
    target_column: str = "Spall Strength (GPa)"
    
    # Material configuration
    materials: List[str] = None
    
    # Analysis options
    run_bayesian_optimization: bool = True
    run_traditional_ml: bool = False
    run_visualization: bool = True
    
    # Output configuration
    output_dir: str = "plots_representation_v_1"
    save_results: bool = True
    generate_gif: bool = False
    
    def __post_init__(self):
        if self.feature_columns is None:
            self.feature_columns = ["Strain Rate (s^-1)", "Hugoniot Stress (GPa)"]
        if self.materials is None:
            self.materials = ["Poly", "Nano"]

@dataclass
class OutlierConfig:
    """Configuration for outlier detection"""
    
    # Outlier detection method
    use_regression_outliers: bool = True
    use_feature_outliers: bool = True
    use_domain_outliers: bool = True
    
    # Domain outlier aggressiveness (from user-defined input)
    domain_outlier_choice: int = USER_DOMAIN_OUTLIER_CHOICE  # 1=Conservative, 2=Moderate, 3=Aggressive, 4=Very Aggressive, 5=Custom
    
    # Thresholds (from user-defined inputs)
    feature_sigma_threshold: float = USER_FEATURE_SIGMA_THRESHOLD
    residual_sigma_threshold: float = USER_REGRESSION_SIGMA_THRESHOLD
    
    # K-nearest neighbors parameters (from user-defined inputs)
    n_neighbors: int = USER_N_NEIGHBORS
    k_neighbors_aggressive: int = USER_K_NEIGHBORS_AGGRESSIVE

@dataclass
class BayesianOptimizationConfig:
    """Configuration for Bayesian Optimization"""
    
    # GP Ensemble configuration (from user-defined inputs)
    n_gps: int = USER_N_GPS
    noise_levels: List[float] = field(default_factory=lambda: USER_NOISE_LEVELS)
    
    # Kernel configuration
    use_automatic_kernel_selection: bool = True
    default_kernel: str = "Matern_5/2"
    kernel_types: Optional[List[str]] = None  # User-selected kernel types
    
    # Acquisition functions
    acquisition_functions: List[str] = None
    acquisition_weights: dict = field(default_factory=lambda: USER_ACQUISITION_WEIGHTS)
    
    # Batch optimization (from user-defined inputs)
    batch_size: int = USER_BATCH_SIZE
    n_candidates: int = USER_N_CANDIDATES
    
    # Exploration parameters (from user-defined inputs)
    xi: float = USER_XI
    kappa: float = USER_KAPPA
    adaptive_exploration: bool = USER_ADAPTIVE_EXPLORATION
    
    # Physics constraints (from user-defined inputs)
    use_physics_constraints: bool = True
    constraint_handling: bool = True
    strain_rate_bounds: Tuple[float, float] = (USER_STRAIN_RATE_MIN, USER_STRAIN_RATE_MAX)
    shock_stress_bounds: Tuple[float, float] = (USER_SHOCK_STRESS_MIN, USER_SHOCK_STRESS_MAX)
    
    def __post_init__(self):
        if self.acquisition_functions is None:
            self.acquisition_functions = ['ei', 'ucb', 'pi']

@dataclass
class VisualizationConfig:
    """Configuration for visualization"""
    
    # Plot types (from user-defined inputs)
    generate_3d_surfaces: bool = USER_GENERATE_3D_SURFACES
    generate_2d_plots: bool = USER_GENERATE_2D_PLOTS
    generate_png_plots: bool = USER_GENERATE_PNG_PLOTS
    generate_html_plots: bool = USER_GENERATE_HTML_PLOTS
    
    # Plot styling (from user-defined inputs)
    figure_size: Tuple[int, int] = field(default_factory=lambda: USER_FIGURE_SIZE)
    dpi: int = USER_DPI
    color_scheme: str = USER_COLOR_SCHEME
    
    # 3D plot configuration (from user-defined inputs)
    surface_opacity: float = USER_SURFACE_OPACITY
    aspect_ratio: str = USER_ASPECT_RATIO
    
    # GIF configuration (from user-defined inputs)
    gif_duration: float = USER_GIF_DURATION
    gif_fps: int = USER_GIF_FPS

@dataclass
class MLConfig:
    """Configuration for traditional ML models"""
    
    # Model types
    models: List[str] = None
    
    # Cross-validation
    cv_folds: int = 5
    test_size: float = 0.2
    validation_size: float = 0.1
    
    # Hyperparameter tuning
    use_grid_search: bool = True
    n_jobs: int = -1
    
    def __post_init__(self):
        if self.models is None:
            self.models = ['RandomForest', 'GradientBoosting', 'SVR', 'LASSO']

@dataclass
class LoggingConfig:
    """Configuration for logging"""
    
    log_level: str = "INFO"
    log_file: str = "logs/analysis_log.txt"
    log_format: str = "%(asctime)s - %(levelname)s - %(message)s"
    
# Default configuration
DEFAULT_CONFIG = {
    'analysis': AnalysisConfig(),
    'outlier': OutlierConfig(),
    'bo': BayesianOptimizationConfig(),
    'visualization': VisualizationConfig(),
    'ml': MLConfig(),
    'logging': LoggingConfig()
}

def get_config() -> dict:
    """Get the default configuration"""
    return DEFAULT_CONFIG.copy()

def update_config(config: dict, **kwargs) -> dict:
    """Update configuration with user parameters"""
    for key, value in kwargs.items():
        if key in config:
            if hasattr(config[key], '__dict__'):
                for attr, attr_value in value.items():
                    if hasattr(config[key], attr):
                        setattr(config[key], attr, attr_value)
            else:
                config[key] = value
        # Handle special case for kernel_types in BO config
        elif key == 'bo' and isinstance(value, dict):
            for attr, attr_value in value.items():
                if hasattr(config['bo'], attr):
                    setattr(config['bo'], attr, attr_value)
    return config
