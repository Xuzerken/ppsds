"""Wasserstein DRPP predictors implementing the one-step Algorithm 1.

Upper predictors fit once in residual coordinates. Lower predictors either
fit once with constant (or explicitly chosen uniform) shift bounds, or
recompute the shift bounds and solve on each observed state-control pair.
Both satisfy the library's predictor contract by structure.
"""

from dataclasses import replace

import numpy as np

from ....ambiguity.additive_drift.wasserstein import AdditiveDriftWassersteinSet, WassersteinStage
from ....numerics.wasserstein_smooth import SmoothSettings, fit_stage
from ..._inputs import as_vector

__all__ = [
    "WassersteinUpperDrpp", "WassersteinLowerDrpp",
    "TranslatedDensity", "WassersteinSmoothPredictor",
]


def _observed(value, dimension, name):
    if value is None:
        raise ValueError("Observed state and control are required for one-step W-DRPP.")
    vector = as_vector(value, dimension, name)
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must be finite.")
    return vector


class TranslatedDensity:
    """A residual-coordinate density translated by the nominal next state."""

    def __init__(self, residual_density, shift):
        self.residual_density = residual_density
        shift = _observed(shift, residual_density.centers.shape[1], "shift")
        self.shift = np.frombuffer(np.ascontiguousarray(shift).tobytes(), dtype=float)

    @property
    def mean(self):
        return self.residual_density.mean + self.shift

    @property
    def covariance(self):
        return self.residual_density.covariance.copy()

    def logpdf(self, x):
        points = np.asarray(x, dtype=float)
        d = len(self.shift)
        if (points.ndim == 0 and d != 1
                or points.ndim == 1 and points.shape != (d,)
                or points.ndim == 2 and points.shape[1] != d
                or points.ndim > 2):
            raise ValueError("Pass one state vector (dx,) or a batch (M, dx).")
        if not np.isfinite(points).all():
            raise ValueError("Evaluation points must be finite.")
        return self.residual_density.logpdf(points - self.shift)

    def pdf(self, x):
        return np.exp(self.logpdf(x))


def _prediction_moments(distribution):
    mean = np.asarray(distribution.mean, dtype=float)
    covariance = np.asarray(distribution.covariance, dtype=float)
    if (mean.shape != distribution.shift.shape or covariance.shape != (len(mean), len(mean))
            or not np.isfinite(mean).all() or not np.isfinite(covariance).all()):
        raise ArithmeticError("The fitted density has invalid moments.")
    if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12):
        raise ArithmeticError("The fitted covariance is not symmetric.")
    covariance = (covariance + covariance.T) / 2
    eigenvalues = np.linalg.eigvalsh(covariance)
    if eigenvalues[0] < -1e-10 * max(1.0, float(np.linalg.norm(covariance, ord=2))):
        raise ArithmeticError("The fitted covariance is not positive semidefinite.")
    return mean, covariance, eigenvalues


class WassersteinSmoothPredictor:
    """Compatibility adapter for an already fitted residual density.

    This predictor never rewrites the nominal map or the fitted density. Each
    update requires an explicit state and control. lamb_pred contains covariance
    eigenvalues; the scalar Wasserstein multiplier is dual_lambda.
    """

    def __init__(self, f_bar, density):
        self.f_bar, self.density = f_bar, density
        self.reset()

    @property
    def dual_lambda(self):
        return self.density.lambda_dual

    def reset(self):
        self.x_pred = self.Sigma_pred = self.lamb_pred = None
        self._distribution = None

    def update(self, x_observe=None, u_observe=None):
        x_observe = _observed(x_observe, self.density.centers.shape[1], "x_observe")
        u_observe = _observed(u_observe, None, "u_observe")
        distribution = TranslatedDensity(self.density, self.f_bar(x_observe, u_observe))
        self.x_pred, self.Sigma_pred, self.lamb_pred = _prediction_moments(distribution)
        self._distribution = distribution

    def predict(self):
        if self._distribution is None:
            raise RuntimeError("Call update before predict.")
        return self._distribution


class _WassersteinPredictor:
    def __init__(self, ambiguity_set, mode, tau, settings, fit_on_init, use_uniform_bound):
        if not isinstance(ambiguity_set, AdditiveDriftWassersteinSet):
            raise TypeError("Expected an AdditiveDriftWassersteinSet.")
        tau = float(tau)
        if np.isnan(tau) or tau <= 0:
            raise ValueError("tau must be strictly positive (possibly infinity).")
        if settings is not None and not isinstance(settings, SmoothSettings):
            raise TypeError("settings must be a SmoothSettings instance.")
        self.ambiguity_set = ambiguity_set
        self.mode = mode
        self.tau = tau
        # The public tau argument selects the mathematical program, including
        # when the caller supplies a settings object for numerical tolerances.
        self.settings = SmoothSettings(tau=tau) if settings is None else replace(settings, tau=tau)
        self.use_uniform_bound = bool(use_uniform_bound)
        self.uses_offline_cache = (
            mode == "upper" or ambiguity_set.has_constant_shift_radii or self.use_uniform_bound
        )
        if not self.uses_offline_cache and self.settings.checkpoint_path is not None:
            raise ValueError("A fixed checkpoint path cannot be shared by query-dependent stages.")
        self._uniform_radii = (
            ambiguity_set.uniform_kernel_radii(mode) if self.use_uniform_bound else None
        )
        if self.use_uniform_bound and self._uniform_radii is None:
            raise ValueError("Uniform-bound mode requires Assumption 6.")
        self._cached_density = None
        self.reset()
        if self.uses_offline_cache and fit_on_init:
            self.fit()

    def fit(self):
        """Fit the cached stage once; query-dependent lower models fit in update."""
        if not self.uses_offline_cache:
            raise RuntimeError("Query-dependent lower fitting requires update(x, u).")
        if self._cached_density is None:
            if self.use_uniform_bound:
                stage = WassersteinStage(
                    self.ambiguity_set.nominal_residuals,
                    self.ambiguity_set.epsilon,
                    self._uniform_radii,
                )
            else:
                stage = self.ambiguity_set.stage(mode=self.mode)
            self._cached_density = fit_stage(stage, self.mode, self.settings)
        self._residual_density = self._cached_density
        return self._cached_density

    @property
    def residual_density(self):
        """Fitted residual density, or None when no fitting has taken place."""
        return self._residual_density

    @property
    def dual_lambda(self):
        density = self.residual_density
        return None if density is None else density.lambda_dual

    def reset(self):
        """Clear prediction state while retaining a reusable offline fit."""
        self.x_pred = self.Sigma_pred = self.lamb_pred = None
        self._distribution = None
        self._residual_density = self._cached_density

    def update(self, x_observe=None, u_observe=None):
        ambiguity = self.ambiguity_set
        x = _observed(x_observe, ambiguity.x_dim, "x_observe")
        u = _observed(u_observe, ambiguity.u_dim, "u_observe")
        if self.use_uniform_bound:
            # A cached uniform lower bound must not silently be extrapolated
            # beyond its declared domain. There is still no online refit.
            ambiguity._validate_uniform_query(x, u, self._uniform_radii)
        shift = ambiguity.nominal(x, u)
        if self.uses_offline_cache:
            density = self.fit()
        else:
            stage = ambiguity.stage(x, u, mode=self.mode)
            density = fit_stage(stage, self.mode, self.settings)
        distribution = TranslatedDensity(density, shift)
        self.x_pred, self.Sigma_pred, self.lamb_pred = _prediction_moments(distribution)
        self._residual_density = density
        self._distribution = distribution

    def predict(self):
        if self._distribution is None:
            raise RuntimeError("Call update before predict.")
        return self._distribution


class WassersteinUpperDrpp(_WassersteinPredictor):
    """W-Upper (P3/P4): one offline fit followed by online translations.

    fit_on_init=False defers the offline fit until fit() or the first update.
    """

    def __init__(self, ambiguity_set, *, tau=128.0, settings=None, fit_on_init=True):
        super().__init__(ambiguity_set, "upper", tau, settings, fit_on_init, False)


class WassersteinLowerDrpp(_WassersteinPredictor):
    """W-Lower (P5/P6), with constant-radius and query-dependent paths.

    Set use_uniform_bound=True to select the conservative uniform bound from
    Assumption 6, if supplied. Otherwise the actual query radii are used.
    fit_on_init=False can defer a constant or uniform-radius offline fit.
    """

    def __init__(
        self, ambiguity_set, *, tau=128.0, settings=None, use_uniform_bound=False,
        fit_on_init=True,
    ):
        super().__init__(ambiguity_set, "lower", tau, settings, fit_on_init, use_uniform_bound)
