"""Gaussian process predictions for a latent response with noisy observations."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler


class LatentGP:
    """Fit a Matérn GP and report uncertainty in its underlying response."""

    def fit(self, features, response, response_std=None):
        self.input_scaler = StandardScaler()
        self.response_scaler = StandardScaler()
        x = self.input_scaler.fit_transform(features)
        y = self.response_scaler.fit_transform(np.asarray(response).reshape(-1, 1)).ravel()

        # Reported measurement errors enter the training covariance only.
        alpha = 1e-8
        if response_std is not None:
            scaled_std = np.asarray(response_std) / self.response_scaler.scale_[0]
            alpha = alpha + scaled_std**2

        signal = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.ones(x.shape[1]), length_scale_bounds=(0.1, 10.0), nu=2.5
        )
        noise = WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-4, 2.0))
        self.model = GaussianProcessRegressor(kernel=signal + noise, alpha=alpha).fit(x, y)
        return self

    def predict(self, features):
        x = self.input_scaler.transform(features)
        mean, observed_std = self.model.predict(x, return_std=True)
        variance = observed_std**2 - self.model.kernel_.k2.noise_level
        latent_std = np.sqrt(np.maximum(variance, 0.0)) * self.response_scaler.scale_[0]
        return self.response_scaler.inverse_transform(mean[:, None]).ravel(), latent_std

    def predict_observation(self, features, response_std=0.0):
        """Predict a measured response, including residual and reported measurement noise."""
        x = self.input_scaler.transform(features)
        mean, std = self.model.predict(x, return_std=True)
        predictive_std = np.hypot(std * self.response_scaler.scale_[0], response_std)
        return self.response_scaler.inverse_transform(mean[:, None]).ravel(), predictive_std

    def expected_improvement(self, candidates, best_observed):
        """Expected positive gain over the best observed response under the latent GP."""
        mean, sd = self.predict(candidates)
        gain = mean - best_observed
        z = gain / np.maximum(sd, 1e-12)
        return gain * ndtr(z) + sd * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)

    def expected_variance_reduction(self, candidates, reference, response_std=0.0):
        """Return the drop in mean latent variance across reference settings per usable shot.

        Hold fitted kernel parameters fixed for this one-shot calculation.
        The prospective reading includes residual noise and any supplied measurement SD.
        """
        candidate_x = self.input_scaler.transform(candidates)
        reference_x = self.input_scaler.transform(reference)
        signal = self.model.kernel_.k1
        train_x = self.model.X_train_
        candidate_projection = solve_triangular(
            self.model.L_, signal(train_x, candidate_x), lower=True
        )
        reference_projection = solve_triangular(
            self.model.L_, signal(train_x, reference_x), lower=True
        )
        cross_covariance = (
            signal(reference_x, candidate_x) - reference_projection.T @ candidate_projection
        )
        latent_variance = signal.diag(candidate_x) - np.sum(candidate_projection**2, axis=0)
        scale = self.response_scaler.scale_[0]
        observation_variance = (
            np.maximum(latent_variance, 0.0)
            + self.model.kernel_.k2.noise_level
            + (np.asarray(response_std) / scale)**2
        )
        return scale**2 * np.mean(cross_covariance**2, axis=0) / observation_variance
