"""Space-filling designs on a one-dimensional grid."""

import numpy as np


def latin_hypercube_1d(grid, shot_budget, rng):
    """Pick one uniform-grid setting per equal-width stratum, in random order."""
    strata = np.minimum(np.arange(len(grid)) * shot_budget // (len(grid) - 1), shot_budget - 1)
    settings = [rng.choice(grid[strata == stratum]) for stratum in range(shot_budget)]
    return rng.permutation(settings)
