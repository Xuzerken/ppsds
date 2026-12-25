"""Admissible dynamics classes and anchor-shift bounds (Tables II and III).

The nominal map takes separate state and control vectors. Envelope, feature and
kernel callables take the concatenated vector z = [x, u]. Global bounds and
regularity assumptions are supplied by the caller; finite checks at observed
points cannot establish them on the entire domain.
"""

from typing import Protocol

import numpy as np


def _scalar(value, name, *, positive=False):
    array = np.asarray(value, dtype=float)
    if array.ndim != 0 or not np.isfinite(array):
        raise ValueError(f"{name} must be a finite scalar.")
    value = float(array)
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}.")
    return value


def _budget(value):
    value = _scalar(value, "failure budget")
    if value >= 1:
        raise ValueError("Failure budget must be in [0, 1).")
    return value


def _vector(value, name):
    array = np.asarray(value, dtype=float)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite vector.")
    return array


def _history(z_hist):
    data = np.asarray(z_hist, dtype=float)
    if data.ndim != 2 or not len(data) or not data.shape[1] or not np.isfinite(data).all():
        raise ValueError("z_hist must be a finite nonempty (N, dx + du) matrix.")
    return data


def _query(x, u, z_hist):
    z = np.concatenate((_vector(x, "state"), _vector(u, "control")))
    history = _history(z_hist)
    if history.shape[1] != z.size:
        raise ValueError("Query and historical state-control dimensions must agree.")
    return z, history


def _check_bound(values, bound, name):
    if bound is not None and np.any(np.asarray(values) > bound + 1e-12 * max(1., bound)):
        raise ValueError(f"Observed {name} exceeds the supplied global bound.")


class DynamicsUncertaintyClass(Protocol):
    """Structural contract for a stage's admissible dynamics class."""

    failure_budget: float
    has_constant_shift_radii: bool

    def nominal(self, x: np.ndarray, u: np.ndarray) -> np.ndarray: ...

    def anchor_shift_radii(self, x, u, z_hist) -> np.ndarray: ...

    def uniform_shift_bound(self, z_hist) -> np.ndarray | None: ...


class _NominalClass:
    def __init__(self, f_bar, failure_budget):
        if not callable(f_bar):
            raise ValueError("f_bar must be callable.")
        self._f_bar = f_bar
        self.failure_budget = _budget(failure_budget)

    def nominal(self, x, u):
        x = _vector(x, "state")
        u = _vector(u, "control")
        result = _vector(self._f_bar(x, u), "nominal next state")
        if result.shape != x.shape or not len(result):
            raise ValueError("The nominal map must return a state vector of shape (dx,).")
        return result

    @property
    def has_constant_shift_radii(self):
        return False


class PointwiseEnvelopeClass(_NominalClass):
    """Squared pointwise envelope gamma(z), or a constant norm bound g.

    gamma_max is an optional global bound on gamma (squared norm). In the
    constant case the anchor-shift bound is exactly the chosen upper bound 2*g
    even if query and historical point coincide.
    """

    def __init__(self, f_bar, gamma_fn=None, *, g=None, gamma_max=None, failure_budget=0.0):
        super().__init__(f_bar, failure_budget)
        if (gamma_fn is None) == (g is None):
            raise ValueError("Specify exactly one of gamma_fn or g.")
        if gamma_fn is not None and not callable(gamma_fn):
            raise ValueError("gamma_fn must be callable.")
        self._g = None if g is None else _scalar(g, "g")
        self._gamma_fn = gamma_fn
        self._gamma_max = None if gamma_max is None else _scalar(gamma_max, "gamma_max")
        if self._g is not None:
            _check_bound(self._g**2, self._gamma_max, "gamma")

    @property
    def has_constant_shift_radii(self):
        return self._g is not None

    def _radius(self, z):
        if self._g is not None:
            return self._g
        value = _scalar(self._gamma_fn(z), "gamma(z)")
        _check_bound(value, self._gamma_max, "gamma")
        return np.sqrt(value)

    def anchor_shift_radii(self, x, u, z_hist):
        z, history = _query(x, u, z_hist)
        if self.has_constant_shift_radii:
            return np.full(len(history), 2 * self._g)
        return self._radius(z) + np.array([self._radius(point) for point in history])

    def uniform_shift_bound(self, z_hist):
        history = _history(z_hist)
        if self.has_constant_shift_radii:
            return np.full(len(history), 2 * self._g)
        if self._gamma_max is None:
            return None
        return np.sqrt(self._gamma_max) + np.array([self._radius(z) for z in history])

    def _validate_uniform_query(self, z, history):
        # The cached history has already been checked against gamma_max.
        self._radius(z)


class ParametricLinearClass(_NominalClass):
    """Feature-linear discrepancy with matrix spectral norm at most rho.

    phi_bound, when supplied, bounds the Euclidean norm of phi(z) globally.
    """

    def __init__(self, f_bar, phi_fn, rho, *, phi_bound=None, failure_budget=0.0):
        super().__init__(f_bar, failure_budget)
        if not callable(phi_fn):
            raise ValueError("phi_fn must be callable.")
        self._phi_fn = phi_fn
        self._rho = _scalar(rho, "rho")
        self._phi_bound = None if phi_bound is None else _scalar(phi_bound, "phi_bound")

    def _feature(self, z):
        feature = _vector(self._phi_fn(z), "phi(z)")
        if not len(feature):
            raise ValueError("phi(z) must be nonempty.")
        _check_bound(np.linalg.norm(feature), self._phi_bound, "feature norm")
        return feature

    def anchor_shift_radii(self, x, u, z_hist):
        z, history = _query(x, u, z_hist)
        query = self._feature(z)
        features = [self._feature(point) for point in history]
        if any(f.shape != query.shape for f in features):
            raise ValueError("Features must have a fixed dimension.")
        return self._rho * np.linalg.norm(query - np.stack(features), axis=1)

    def uniform_shift_bound(self, z_hist):
        history = _history(z_hist)
        if self._phi_bound is None:
            return None
        features = [self._feature(point) for point in history]
        if any(f.shape != features[0].shape for f in features):
            raise ValueError("Features must have a fixed dimension.")
        return self._rho * (self._phi_bound + np.array([
            np.linalg.norm(f) for f in features
        ]))

    def _validate_uniform_query(self, z, history):
        feature = self._feature(z)
        if feature.shape != self._feature(history[0]).shape:
            raise ValueError("Features must have a fixed dimension.")


class RkhsBallClass(_NominalClass):
    """Vector-valued discrepancy in a radius-rho ball of a scalar-kernel RKHS."""

    def __init__(self, f_bar, kernel_fn, rho, *, k_max=None, failure_budget=0.0):
        super().__init__(f_bar, failure_budget)
        if not callable(kernel_fn):
            raise ValueError("kernel_fn must be callable.")
        self._kernel_fn = kernel_fn
        self._rho = _scalar(rho, "rho")
        self._k_max = None if k_max is None else _scalar(k_max, "k_max")

    def _diag(self, z):
        value = _scalar(self._kernel_fn(z, z), "kernel diagonal")
        _check_bound(value, self._k_max, "kernel diagonal")
        return value

    def anchor_shift_radii(self, x, u, z_hist):
        z, history = _query(x, u, z_hist)
        diag = self._diag(z)
        result = []
        for point in history:
            other = self._diag(point)
            cross = np.asarray(self._kernel_fn(z, point), dtype=float)
            if cross.ndim != 0 or not np.isfinite(cross):
                raise ValueError("Kernel must return finite scalars.")
            distance_sq = diag + other - 2 * float(cross)
            if distance_sq < -1e-12 * max(1., diag + other):
                raise ValueError("Kernel violates nonnegative squared feature distance.")
            result.append(self._rho * np.sqrt(max(distance_sq, 0.0)))
        return np.asarray(result)

    def uniform_shift_bound(self, z_hist):
        history = _history(z_hist)
        if self._k_max is None:
            return None
        return self._rho * (np.sqrt(self._k_max) + np.array([
            np.sqrt(self._diag(point)) for point in history
        ]))

    def _validate_uniform_query(self, z, history):
        self._diag(z)


class LipschitzDiscrepancyClass(_NominalClass):
    """Discrepancy with Lipschitz constant L on the state-control domain."""

    def __init__(self, f_bar, lipschitz_const, *, domain_diameter=None, failure_budget=0.0):
        super().__init__(f_bar, failure_budget)
        self._lipschitz_const = _scalar(lipschitz_const, "lipschitz_const")
        self._domain_diameter = (
            None if domain_diameter is None else _scalar(domain_diameter, "domain_diameter")
        )

    def anchor_shift_radii(self, x, u, z_hist):
        z, history = _query(x, u, z_hist)
        distances = np.linalg.norm(z - history, axis=1)
        _check_bound(distances, self._domain_diameter, "query-to-history distance")
        return self._lipschitz_const * distances

    def uniform_shift_bound(self, z_hist):
        history = _history(z_hist)
        if self._domain_diameter is None:
            return None
        _check_bound(np.linalg.norm(history[:, None] - history[None, :], axis=2),
                     self._domain_diameter, "historical distance")
        return np.full(len(history), self._lipschitz_const * self._domain_diameter)

    def _validate_uniform_query(self, z, history):
        # A diameter is a restriction on every query-to-history distance.
        _check_bound(np.linalg.norm(z - history, axis=1),
                     self._domain_diameter, "query-to-history distance")
