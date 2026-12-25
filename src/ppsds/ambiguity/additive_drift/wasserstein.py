"""Conditional W1 ambiguity sets for additive-drift, additive-noise systems.

The dynamics class is kept coupled at the modelling level. The solver stage
contains nominal residuals and per-anchor bounds for the tractable upper and
lower relaxations. In particular, independent anchor balls are a relaxation
and do not represent all possible coupled dynamics exactly.
"""

from dataclasses import dataclass
from math import log
import warnings

import numpy as np
from scipy.optimize import brentq

from ._dynamics_classes import (
    DynamicsUncertaintyClass,
    LipschitzDiscrepancyClass,
    ParametricLinearClass,
    PointwiseEnvelopeClass,
    RkhsBallClass,
    _budget,
    _history,
    _scalar,
    _vector,
)

__all__ = [
    "DynamicsUncertaintyClass", "PointwiseEnvelopeClass", "ParametricLinearClass",
    "RkhsBallClass", "LipschitzDiscrepancyClass", "calibrated_wasserstein_radius",
    "AdditiveDriftWassersteinSet", "WassersteinStage",
]


def _positive_integer(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < 1):
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def calibrated_wasserstein_radius(n_samples, d_x, beta_w, c1, c2, a, eta=1e-3):
    """Invert the concentration inequality in Eq. (9) of the W-DRPP paper.

    c1, c2 and a must be valid concentration constants for the noise law.
    Supplying arbitrary positive constants does not confer a coverage guarantee.
    The two-dimensional small-radius branch is inverted in log coordinates for
    accuracy even when q is small. The crossover uses the r > 1 branch.
    """
    n_samples = _positive_integer(n_samples, "n_samples")
    d_x = _positive_integer(d_x, "d_x")
    beta_w = _budget(beta_w)
    c1, c2 = _scalar(c1, "c1"), _scalar(c2, "c2", positive=True)
    a, eta = _scalar(a, "a"), _scalar(eta, "eta", positive=True)
    if beta_w == 0 or c1 < 1 or a <= 1:
        raise ValueError("Require 0 < beta_w < 1, c1 >= 1 and a > 1.")
    q = (log(c1) - log(beta_w)) / c2 / n_samples
    if not np.isfinite(q) or q <= 0:
        raise ValueError("Concentration ratio q is outside the representable positive range.")
    if d_x == 1 and q <= 1:
        return float(np.sqrt(q))
    if d_x == 2 and q <= log(3)**-2:
        log_q = log(q)

        def equation(log_r):
            # log(2 + 1/r) is evaluated without overflow.
            return 2 * (log_r - log(np.logaddexp(log(2), -log_r))) - log_q

        return float(np.exp(brentq(equation, log_q / 2, 0.0, xtol=1e-13)))
    if d_x >= 3 and q <= 1:
        return float(q**(1 / d_x))
    return float(max(np.nextafter(1., np.inf), 1. + eta, q**(1 / a)))


def _matrix(value, name, *, allow_empty_columns=False):
    array = np.asarray(value, dtype=float)
    if (array.ndim != 2 or not len(array)
            or (not allow_empty_columns and not array.shape[1])
            or not np.isfinite(array).all()):
        raise ValueError(f"{name} must be a finite matrix with at least one row.")
    return array


def _readonly(array):
    # A bytes-backed array cannot be made writable by changing the NumPy flags.
    array = np.ascontiguousarray(array, dtype=float)
    return np.frombuffer(array.tobytes(), dtype=float).reshape(array.shape)


def _radii(values, n):
    values = np.asarray(values, dtype=float)
    if values.shape != (n,) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Kernel radii must be finite nonnegative values of shape (N,).")
    return _readonly(values)


def _mode(mode):
    if mode not in ("upper", "lower"):
        raise ValueError("Mode must be 'upper' or 'lower'.")


@dataclass(frozen=True, init=False)
class WassersteinStage:
    """Immutable stage inputs for the residual-coordinate numerical programs.

    radii are physical anchor-shift bounds R_i (one per empirical sample).
    A positional scalar is ambiguous with the legacy drift norm bound g,
    so it is rejected. Use the explicit array or the legacy keyword
    drift_radius=g (which sets every R_i=2*g).
    """

    residuals: np.ndarray
    epsilon: float
    lower_radii: np.ndarray

    def __init__(self, residuals, epsilon, radii=None, *, drift_radius=None):
        residuals = _matrix(residuals, "residuals")
        if (radii is None) == (drift_radius is None):
            raise ValueError("Specify exactly one of radii or drift_radius.")
        if drift_radius is not None:
            g = _scalar(drift_radius, "drift_radius")
            warnings.warn(
                "drift_radius is the legacy pointwise norm bound g; prefer "
                "an explicit array of anchor-shift radii R_i=2*g.",
                DeprecationWarning, stacklevel=2,
            )
            radii = np.full(len(residuals), 2 * g)
        elif np.ndim(radii) == 0:
            raise ValueError(
                "Scalar radii are ambiguous: pass an (N,) array of physical "
                "anchor-shift bounds, or drift_radius=g for the legacy norm bound."
            )
        object.__setattr__(self, "residuals", _readonly(residuals))
        object.__setattr__(self, "epsilon", _scalar(epsilon, "epsilon", positive=True))
        object.__setattr__(self, "lower_radii", _radii(radii, len(residuals)))

    def kernel_radii(self, mode):
        """Return P3/P4 zero radii or the P5/P6 anchor-shift bounds."""
        _mode(mode)
        if mode == "upper":
            return _readonly(np.zeros(len(self.residuals)))
        return self.lower_radii


class AdditiveDriftWassersteinSet:
    """A one-stage conditional Wasserstein ambiguity set (Eq. (10)).

    Supply either historical transition matrices or explicit nominal residuals
    and a concatenated state-control history. Each row is one empirical sample
    slot, including duplicates. A positive epsilon may be supplied directly
    (e.g. independent oracle calibration), or calibrated via
    :meth:`from_confidence_budget`. The nominal residuals/fixed bounds are
    snapshots; do not mutate the dynamics class after constructing the set.
    """

    def __init__(
        self, dynamics_class, x_hist=None, u_hist=None, x_next_hist=None,
        epsilon=None, *, residuals=None, z_hist=None,
    ):
        for name in ("nominal", "anchor_shift_radii", "uniform_shift_bound"):
            if not callable(getattr(dynamics_class, name, None)):
                raise ValueError(f"Dynamics class must implement {name}.")
        self.dynamics_class = dynamics_class
        self._beta_f = _budget(dynamics_class.failure_budget)
        if not isinstance(dynamics_class.has_constant_shift_radii, (bool, np.bool_)):
            raise ValueError("has_constant_shift_radii must be boolean.")
        if residuals is not None:
            if any(value is not None for value in (x_hist, u_hist, x_next_hist)):
                raise ValueError("Specify either transitions or residuals and z_hist.")
            points = _matrix(residuals, "residuals")
            history = _history(z_hist)
            if len(points) != len(history) or history.shape[1] < points.shape[1]:
                raise ValueError("Residual and history dimensions must agree.")
        else:
            if z_hist is not None:
                raise ValueError("z_hist is only accepted with explicit residuals.")
            x_hist = _matrix(x_hist, "x_hist")
            u_hist = _matrix(u_hist, "u_hist", allow_empty_columns=True)
            x_next_hist = _matrix(x_next_hist, "x_next_hist")
            if x_hist.shape != x_next_hist.shape or len(x_hist) != len(u_hist):
                raise ValueError("Transition histories must have matching rows and state dimensions.")
            history = np.column_stack((x_hist, u_hist))
            nominal = [self._nominal_checked(x, u) for x, u in zip(x_hist, u_hist)]
            points = x_next_hist - np.stack(nominal)
        if not np.isfinite(points).all():
            raise ValueError("Nominal residuals must be finite.")
        self._residuals = _readonly(points)
        self._z_hist = _readonly(history)
        self.x_dim = points.shape[1]
        self.u_dim = history.shape[1] - self.x_dim
        self._epsilon = _scalar(epsilon, "epsilon", positive=True)
        self._beta_w = None
        self._beta = None
        self._constant_radii = None
        if dynamics_class.has_constant_shift_radii:
            # A constant class can evaluate the bounds at any historical point,
            # even if a separate uniform-bound method was not supplied.
            z0 = self._z_hist[0]
            self._constant_radii = _radii(
                dynamics_class.anchor_shift_radii(z0[:self.x_dim], z0[self.x_dim:], self._z_hist),
                len(self._residuals),
            )

    @staticmethod
    def _history_shape(x_hist, residuals):
        source = residuals if residuals is not None else x_hist
        return _matrix(source, "residuals or x_hist").shape

    @classmethod
    def from_confidence_budget(
        cls, dynamics_class, x_hist=None, u_hist=None, x_next_hist=None,
        *, beta, c1, c2, a, eta=1e-3, residuals=None, z_hist=None,
    ):
        """Allocate beta = beta_f + beta_w by the union bound (Proposition 1)."""
        beta = _budget(beta)
        beta_f = _budget(dynamics_class.failure_budget)
        if beta <= beta_f:
            raise ValueError("Require beta_f < beta < 1.")
        n, d = cls._history_shape(x_hist, residuals)
        beta_w = beta - beta_f
        epsilon = calibrated_wasserstein_radius(n, d, beta_w, c1, c2, a, eta)
        instance = cls(dynamics_class, x_hist, u_hist, x_next_hist, epsilon,
                       residuals=residuals, z_hist=z_hist)
        instance._beta_w = beta_w
        instance._beta = beta
        return instance

    @property
    def nominal_residuals(self):
        return self._residuals

    @property
    def z_hist(self):
        return self._z_hist

    @property
    def epsilon(self):
        return self._epsilon

    @property
    def beta_f(self):
        return self._beta_f

    @property
    def beta_w(self):
        return self._beta_w

    @property
    def beta(self):
        return self._beta

    @property
    def has_constant_shift_radii(self):
        return self._constant_radii is not None

    def _nominal_checked(self, x, u):
        result = _vector(self.dynamics_class.nominal(x, u), "nominal state")
        if result.shape != x.shape:
            raise ValueError("Nominal map must preserve the state dimension.")
        return result

    def _validate_query(self, x, u):
        x, u = _vector(x, "state"), _vector(u, "control")
        if x.shape != (self.x_dim,) or u.shape != (self.u_dim,):
            raise ValueError("Query dimensions must match the historical data.")
        return x, u

    def nominal(self, x, u):
        """Nominal shift in Eq. (13)."""
        return self._nominal_checked(*self._validate_query(x, u))

    def nominal_anchors(self, x, u):
        return self._residuals + self.nominal(x, u)

    def kernel_radii(self, x, u, mode):
        _mode(mode)
        x, u = self._validate_query(x, u)
        if mode == "upper":
            return _readonly(np.zeros(len(self._residuals)))
        if self._constant_radii is not None:
            return self._constant_radii
        return _radii(self.dynamics_class.anchor_shift_radii(x, u, self._z_hist),
                      len(self._residuals))

    def uniform_kernel_radii(self, mode):
        """Return z-independent bounds, or None when Assumption 6 is unavailable."""
        _mode(mode)
        if mode == "upper":
            return _readonly(np.zeros(len(self._residuals)))
        if self._constant_radii is not None:
            return self._constant_radii
        values = self.dynamics_class.uniform_shift_bound(self._z_hist)
        return None if values is None else _radii(values, len(self._residuals))

    def _validate_uniform_query(self, x, u, radii):
        """Reject observable violations of the bound used for a cached lower fit."""
        x, u = self._validate_query(x, u)
        if self.has_constant_shift_radii:
            return
        cls = self.dynamics_class
        if type(cls) in (
            PointwiseEnvelopeClass, ParametricLinearClass, RkhsBallClass,
            LipschitzDiscrepancyClass,
        ):
            # The built-in classes can check the declared domain assumptions
            # without recomputing the per-anchor radii or fitting the density.
            cls._validate_uniform_query(np.concatenate((x, u)), self._z_hist)
            return
        # Custom classes (including subclasses with overridden geometry) must
        # provide a bound which dominates their actual query-dependent radii.
        actual = self.kernel_radii(x, u, "lower")
        if np.any(actual > radii + 1e-12 * np.maximum(1.0, radii)):
            raise ValueError("Query anchor-shift radii exceed the cached uniform bound.")

    def stage(self, x=None, u=None, *, mode="lower", use_uniform_bound=False):
        """Build numerical stage data using constant, uniform, or query radii."""
        _mode(mode)
        if mode == "upper" or use_uniform_bound or self.has_constant_shift_radii:
            values = self.uniform_kernel_radii(mode)
            if values is None:
                raise ValueError("No uniform anchor-shift bound is available.")
            if x is not None or u is not None:
                if mode == "lower" and use_uniform_bound:
                    self._validate_uniform_query(x, u, values)
                else:
                    self._validate_query(x, u)
        else:
            if x is None or u is None:
                raise ValueError("Both state and control are required for query-dependent radii.")
            values = self.kernel_radii(x, u, mode)
        return WassersteinStage(self._residuals, self._epsilon, values)
