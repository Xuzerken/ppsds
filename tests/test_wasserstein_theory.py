"""Independent mathematical and interface checks for Wasserstein DRPP."""

from dataclasses import dataclass
from math import factorial, gamma, log, pi
from typing import Protocol, runtime_checkable

import numpy as np
import pytest
from scipy.integrate import cubature, quad

from ppsds import (
    AdditiveDriftWassersteinSet,
    LipschitzDiscrepancyClass,
    ParametricLinearClass,
    PointwiseEnvelopeClass,
    RkhsBallClass,
    WassersteinLowerDrpp,
    WassersteinUpperDrpp,
    calibrated_wasserstein_radius,
)
from ppsds.ambiguity.additive_drift.wasserstein import WassersteinStage
from ppsds.numerics.wasserstein_smooth import SmoothSettings, fit_stage
from ppsds.numerics.wasserstein_tau1 import (
    lower_bound_tau1,
    multistep_lower_bound_tau1,
    multistep_upper_bound_tau1,
    radial_mass,
    solve_tau1,
    upper_bound_tau1,
)
from ppsds.probabilistic_predictor.base import ProbabilisticPredictor


def nominal(x, u):
    return np.asarray(x) + np.sum(u)


def feature(z):
    return np.array([z[0] + z[1], z[2], 1.0])


def kernel(z, other):
    return float(np.exp(-np.sum((z - other) ** 2)))


def clipped_matrix(rng, shape, radius):
    values = rng.normal(size=shape)
    return values / np.linalg.norm(values) * radius * rng.random()


def test_constant_envelope_and_stage_shapes():
    """A physical drift radius g is not the squared envelope gamma."""
    prior = PointwiseEnvelopeClass(nominal, g=0.3)
    assert prior.has_constant_shift_radii is True
    history = np.array([[0.0, 0.2, -0.1], [0.1, 0.3, 0.2]])
    qx, qu = np.array([0.4, -0.2]), np.array([0.1])
    np.testing.assert_allclose(prior.anchor_shift_radii(qx, qu, history), [0.6, 0.6])
    np.testing.assert_allclose(prior.uniform_shift_bound(history), [0.6, 0.6])
    expected = np.array([[0.03, -0.2], [-0.1, 0.4]])
    following = np.array([nominal(z[:2], z[2:]) for z in history]) + expected
    ambiguity = AdditiveDriftWassersteinSet(
        prior, history[:, :2], history[:, 2:], following, epsilon=0.4
    )
    np.testing.assert_allclose(ambiguity.nominal_residuals, expected, atol=1e-14)
    np.testing.assert_allclose(ambiguity.nominal_anchors(qx, qu), expected + nominal(qx, qu))
    np.testing.assert_array_equal(ambiguity.kernel_radii(qx, qu, "upper"), [0.0, 0.0])
    np.testing.assert_allclose(ambiguity.kernel_radii(qx, qu, "lower"), [0.6, 0.6])
    np.testing.assert_allclose(ambiguity.uniform_kernel_radii("lower"), [0.6, 0.6])
    stage = ambiguity.stage(qx, qu)
    np.testing.assert_allclose(stage.residuals, expected, atol=1e-14)
    np.testing.assert_allclose(stage.kernel_radii("lower"), [0.6, 0.6])
    assert stage.epsilon == 0.4
    with pytest.raises(ValueError):
        stage.residuals[0, 0] = 10
    with pytest.raises(ValueError):
        stage.lower_radii[0] = 10


def test_legacy_stage_radius_requires_unambiguous_migration():
    points = np.array([[-0.2], [0.4]])
    with pytest.raises(ValueError, match="Scalar radii are ambiguous"):
        WassersteinStage(points, 0.5, 0.3)
    with pytest.warns(DeprecationWarning, match="legacy pointwise norm bound"):
        legacy = WassersteinStage(points, 0.5, drift_radius=0.3)
    explicit = WassersteinStage(points, 0.5, radii=[0.6, 0.6])
    np.testing.assert_array_equal(legacy.kernel_radii("lower"), explicit.kernel_radii("lower"))
    np.testing.assert_array_equal(legacy.kernel_radii("upper"), [0.0, 0.0])
    with pytest.raises(ValueError, match="exactly one"):
        WassersteinStage(points, 0.5, radii=[0.6, 0.6], drift_radius=0.3)


def test_all_four_anchor_shift_classes_monte_carlo():
    """Each sampled discrepancy is admissible by construction, without using class internals."""
    rng = np.random.default_rng(71249)
    history = rng.uniform(-0.7, 0.7, (5, 3))
    z = rng.uniform(-0.7, 0.7, 3)
    scale = 0.7

    def envelope(q):
        return (0.3 + 0.1 * np.linalg.norm(q)) ** 2

    priors = [
        PointwiseEnvelopeClass(nominal, envelope, gamma_max=0.5**2),
        ParametricLinearClass(nominal, feature, scale, phi_bound=2.0),
        RkhsBallClass(nominal, kernel, scale, k_max=1.0),
        LipschitzDiscrepancyClass(nominal, scale, domain_diameter=3.0),
    ]
    # Validate the formulas directly so a loose over-bound cannot pass by itself.
    expected = [
        np.array([np.sqrt(envelope(z)) + np.sqrt(envelope(q)) for q in history]),
        scale * np.array([np.linalg.norm(feature(z) - feature(q)) for q in history]),
        scale * np.array([np.sqrt(2 - 2 * kernel(z, q)) for q in history]),
        scale * np.linalg.norm(z - history, axis=1),
    ]
    radii = []
    for prior, want in zip(priors, expected):
        bound = prior.anchor_shift_radii(z[:2], z[2:], history)
        np.testing.assert_allclose(bound, want, atol=1e-12, rtol=0)
        assert bound.shape == (len(history),)
        assert np.all(bound >= 0)
        assert np.all(bound <= prior.uniform_shift_bound(history) + 1e-10)
        radii.append(bound)
    # Independent pointwise vectors, coupled feature-linear, RKHS and Lipschitz
    # discrepancies. The RKHS candidates are finite kernel expansions whose
    # vector-valued RKHS norm is bounded by rho.
    query = np.vstack((z, history))
    basis = rng.uniform(-0.7, 0.7, (4, 3))
    gram = np.array([[kernel(a, b) for b in basis] for a in basis])
    kernel_values = np.array([[kernel(a, b) for b in basis] for a in query])
    features = np.stack([feature(a) for a in query])
    for _ in range(100):
        pointwise = np.array([
            clipped_matrix(rng, (2,), np.sqrt(envelope(a))) for a in query
        ])
        linear = features @ clipped_matrix(rng, (2, 3), scale).T
        coefficients = rng.normal(size=(2, len(basis)))
        coefficients *= scale * rng.random() / np.sqrt(
            np.trace(coefficients @ gram @ coefficients.T)
        )
        rkhs = kernel_values @ coefficients.T
        lipschitz = query @ clipped_matrix(rng, (2, 3), scale).T
        for values, bound in zip((pointwise, linear, rkhs, lipschitz), radii):
            assert np.all(np.linalg.norm(values[0] - values[1:], axis=1) <= bound + 1e-10)

    for prior in priors[1:]:
        for index, anchor in enumerate(history):
            assert prior.anchor_shift_radii(anchor[:2], anchor[2:], history)[index] == 0.0
    for prior in (
        PointwiseEnvelopeClass(nominal, envelope),
        ParametricLinearClass(nominal, feature, scale),
        RkhsBallClass(nominal, kernel, scale),
        LipschitzDiscrepancyClass(nominal, scale),
    ):
        assert prior.uniform_shift_bound(history) is None
        assert not prior.has_constant_shift_radii


def theta(radius, dim, exponent):
    if radius > 1:
        return radius**exponent
    if dim == 1:
        return radius**2
    if dim == 2:
        return (radius / np.log(2 + 1 / radius)) ** 2
    return radius**dim


@pytest.mark.parametrize("dimension", [1, 2, 3, 5])
@pytest.mark.parametrize("q", [
    1e-5, 0.1, (log(3) ** -2) * (1 - 1e-6),
    (log(3) ** -2) * (1 + 1e-6), 0.95, 1.0, 1.01, 2.3,
])
def test_confidence_calibration_all_branches(dimension, q):
    n, c1, beta_w, exponent, eta = 17, 2.0, 0.15, 1.5, 1e-3
    c2 = np.log(c1 / beta_w) / (n * q)
    # Use the computed q for the branch decision; its last bit can differ
    # from the parameter above by rounding.
    q_actual = (log(c1) - log(beta_w)) / c2 / n
    radius = calibrated_wasserstein_radius(n, dimension, beta_w, c1, c2, exponent, eta)
    assert c1 * np.exp(-c2 * n * theta(radius, dimension, exponent)) <= beta_w + 1e-12
    if dimension == 2 and q_actual <= log(3) ** -2:
        assert radius <= 1
        assert theta(radius, dimension, exponent) == pytest.approx(q_actual, abs=1e-12)
    elif dimension != 2 and q_actual <= 1:
        assert radius == pytest.approx(q_actual ** (1 / max(2, dimension)), abs=1e-12)
    else:
        assert radius == pytest.approx(max(1 + eta, q_actual ** (1 / exponent)), abs=1e-12)


def test_budget_decoupling_and_invalid_domains():
    prior = PointwiseEnvelopeClass(nominal, g=0.3, failure_budget=0.05)
    history = np.zeros((3, 2))
    residuals = np.array([[0.0], [0.2], [0.4]])
    kwargs = dict(residuals=residuals, z_hist=history, c1=2, c2=4, a=2)
    ambiguity = AdditiveDriftWassersteinSet.from_confidence_budget(
        prior, beta=0.2, **kwargs
    )
    assert ambiguity.beta_w == pytest.approx(0.15)
    assert ambiguity.epsilon == pytest.approx(
        calibrated_wasserstein_radius(3, 1, 0.15, 2, 4, 2)
    )
    direct = AdditiveDriftWassersteinSet(
        prior, residuals=residuals, z_hist=history, epsilon=0.5
    )
    assert direct.beta_w is None
    for beta in (0.04, 0.05, 1.0, np.nan):
        with pytest.raises(ValueError):
            AdditiveDriftWassersteinSet.from_confidence_budget(prior, beta=beta, **kwargs)
    for args in (
        (0, 1, 0.2, 1, 1, 2), (2.5, 1, 0.2, 1, 1, 2),
        (3, 0, 0.2, 1, 1, 2), (3, 1, 0, 1, 1, 2),
        (3, 1, 1, 1, 1, 2), (3, 1, 0.2, 0.9, 1, 2),
        (3, 1, 0.2, 1, 0, 2), (3, 1, 0.2, 1, 1, 1),
        (3, 1, 0.2, 1, 1, 2, 0),
    ):
        with pytest.raises(ValueError):
            calibrated_wasserstein_radius(*args)


@pytest.mark.parametrize("dimension", [1, 2, 3, 4])
@pytest.mark.parametrize("radius", [0.0, 0.23, 1.7])
def test_radial_kernel_mass_and_derivative_against_integral(dimension, radius):
    lam = 2.3
    sphere = 2 * pi ** (dimension / 2) / gamma(dimension / 2)
    masses, minus_derivatives = radial_mass(lam, [radius], dimension)

    def field(r, derivative=False):
        h = max(r - radius, 0.0)
        return sphere * r ** (dimension - 1) * np.exp(-lam * h) * (h if derivative else 1)

    def total(derivative):
        left = quad(field, 0, radius, args=(derivative,), epsabs=1e-12, epsrel=1e-12)[0]
        right = quad(field, radius, np.inf, args=(derivative,), epsabs=1e-12, epsrel=1e-12)[0]
        return left + right

    assert masses[0] == pytest.approx(total(False), rel=1e-10, abs=0)
    assert minus_derivatives[0] == pytest.approx(total(True), rel=1e-10, abs=0)


@pytest.mark.parametrize("dimension", [1, 2, 3, 4])
def test_tau1_bounds_root_and_stage_summation(dimension):
    epsilons = [0.4, 0.7, 1.1]
    r = np.array([0.0, 0.2, 0.9])
    rng = np.random.default_rng(318)
    anchors = rng.normal(size=(len(r), dimension))
    upper_values = []
    lower_values = []
    for eps in epsilons:
        upper = solve_tau1(anchors, eps, mode="minus")
        lower = solve_tau1(anchors, eps, r, mode="plus")
        mass, derivative = radial_mass(lower.lambda_dual, r, dimension)
        assert abs(np.mean(derivative / mass) - eps) < 1e-10
        assert upper.lambda_dual == pytest.approx(dimension / eps)
        independent_upper = (
            -dimension + dimension * log(dimension / eps)
            - log(2 * pi ** (dimension / 2) / gamma(dimension / 2) * factorial(dimension - 1))
        )
        u_value = upper_bound_tau1(eps, dimension)
        l_value = lower_bound_tau1(eps, r, dimension)
        assert u_value == pytest.approx(independent_upper, abs=1e-12)
        assert l_value == pytest.approx(-lower.lambda_dual * eps - np.mean(np.log(len(r) * mass)))
        assert u_value == pytest.approx(upper.diagnostics["objective_normalized"])
        assert l_value == pytest.approx(lower.diagnostics["objective_normalized"])
        assert u_value - lower_bound_tau1(eps, np.zeros_like(r), dimension) == pytest.approx(log(len(r)))
        assert l_value <= u_value
        upper_values.append(u_value)
        lower_values.append(l_value)
    assert multistep_upper_bound_tau1(epsilons, dimension) == pytest.approx(sum(upper_values))
    assert multistep_lower_bound_tau1(
        epsilons, [r] * len(epsilons), dimension
    ) == pytest.approx(sum(lower_values))


def integrate_density_1d(density):
    centers, radii = density.centers[:, 0], density.radii
    cuts = np.sort(np.unique(np.r_[centers - radii, centers + radii, centers]))
    edges = np.r_[-np.inf, cuts, np.inf]
    return sum(quad(lambda x: float(density.pdf(np.array([x]))), a, b,
                    epsrel=1e-8, epsabs=1e-9, limit=500)[0]
               for a, b in zip(edges[:-1], edges[1:]))


def integrate_density_2d(density):
    # A box that extends at least 28 decay lengths outside all plateaux;
    # the omitted tail mass is negligible at this test's tolerance.
    padding = max(density.radii) + 28 / density.lambda_dual
    result = cubature(
        density.pdf, density.centers.min(axis=0) - padding,
        density.centers.max(axis=0) + padding,
        rule="gk15", atol=1e-8, rtol=1e-7, max_subdivisions=5000,
    )
    assert result.status == "converged"
    return float(result.estimate)


@pytest.mark.parametrize("dimension", [1, 2])
def test_smooth_values_sandwich_and_normalization(dimension):
    # Two distinct anchors and unequal lower radii exercise the smooth
    # objective, rather than a one-anchor case whose tau dependence is trivial.
    centers = np.zeros((2, dimension))
    centers[:, 0] = [-0.25, 0.35]
    if dimension == 2:
        centers[:, 1] = [-0.08, 0.11]
    stage = WassersteinStage(centers, 0.7, np.array([0.08, 0.24]))
    upper, lower = [], []
    integrator = integrate_density_1d if dimension == 1 else integrate_density_2d
    taus = [1, 8, 32, 128]
    for tau in taus:
        settings = SmoothSettings(tau=tau, integration_2d="independent_recovery")
        for method, values in (("upper", upper), ("lower", lower)):
            density = fit_stage(stage, method, settings)
            assert abs(integrator(density) - 1) < 1e-5
            values.append(density.diagnostics["objective_normalized"])
    tol = 2e-4  # Optimization uses a numerical first-order acceptance gate.
    assert all(a <= b + tol for a, b in zip(lower, lower[1:]))
    assert all(a >= b - tol for a, b in zip(upper, upper[1:]))
    assert lower[-1] <= upper[-1] + tol
    lower_exact = fit_stage(stage, "lower", SmoothSettings(tau=np.inf))
    upper_exact = fit_stage(stage, "upper", SmoothSettings(tau=np.inf))
    for density in (lower_exact, upper_exact):
        assert abs(integrator(density) - 1) < 1e-5
        assert density.tau == np.inf
        assert density.diagnostics["objective_gap_estimate"] <= 1.2e-6
        assert not density.diagnostics["global_optimality_certified"]
    exact_l = lower_exact.diagnostics["objective_normalized"]
    exact_u = upper_exact.diagnostics["objective_normalized"]
    assert exact_l <= exact_u + tol
    for tau, l_value, u_value in zip(taus, lower, upper):
        assert -tol <= exact_l - l_value <= log(2) / tau + tol
        assert -tol <= u_value - exact_u <= log(2) / tau + tol
    if dimension == 2:
        # With R=0, both exact programs coincide and the two LSE objectives
        # differ by exactly log(N)/tau at *matching* optimizer parameters.
        stage_zero = WassersteinStage(centers, 0.7, np.zeros(2))
        for tau in (8, 128):
            settings = SmoothSettings(tau=tau, integration_2d="independent_recovery")
            u_density = fit_stage(stage_zero, "upper", settings)
            l_density = fit_stage(stage_zero, "lower", settings)
            assert u_density.diagnostics["objective_normalized"] - l_density.diagnostics[
                "objective_normalized"
            ] == pytest.approx(log(2) / tau, abs=tol)


@pytest.mark.parametrize("dimension", [1, 2, 3, 5])
@pytest.mark.parametrize("method,mode", [("upper", "minus"), ("lower", "plus")])
def test_one_anchor_unsmoothed_matches_analytical_path(dimension, method, mode):
    centers = np.arange(dimension)[None, :] * 0.3
    stage = WassersteinStage(centers, 0.7, np.array([0.2]))
    density = fit_stage(stage, method, SmoothSettings(tau=np.inf))
    analytic = solve_tau1(centers, stage.epsilon, stage.kernel_radii(method), mode)
    points = np.random.default_rng(50).normal(size=(8, dimension))
    assert density.tau == np.inf
    assert density.diagnostics["objective_gap_estimate"] == 0
    np.testing.assert_allclose(density.logpdf(points), analytic.logpdf(points), atol=1e-12)
    np.testing.assert_allclose(density.mean, analytic.mean, atol=1e-12)
    np.testing.assert_allclose(density.covariance, analytic.covariance, atol=1e-12)


@pytest.mark.parametrize("tau", [8, np.inf])
def test_multianchor_nonanalytical_high_dimension_is_not_silently_substituted(tau):
    stage = WassersteinStage(np.zeros((2, 3)), 0.7, np.zeros(2))
    with pytest.raises(NotImplementedError):
        fit_stage(stage, "lower", SmoothSettings(tau=tau))


@runtime_checkable
class RuntimePredictorContract(ProbabilisticPredictor, Protocol):
    """A test-only runtime facade for the upstream non-runtime-checkable Protocol."""


@pytest.mark.parametrize("predictor_cls", [WassersteinUpperDrpp, WassersteinLowerDrpp])
@pytest.mark.parametrize("tau", [1, 128, np.inf])
def test_predictor_protocol_cache_translation_and_reset(predictor_cls, tau):
    prior = PointwiseEnvelopeClass(nominal, g=0.3)
    ambiguity = AdditiveDriftWassersteinSet(
        prior, residuals=[[-0.2], [0.4]], z_hist=[[-0.1, 0.1], [0.4, 0.2]],
        epsilon=0.5,
    )
    predictor = predictor_cls(ambiguity, tau=tau)
    assert isinstance(predictor, RuntimePredictorContract)
    assert ProbabilisticPredictor not in type(predictor).__mro__
    for method in ("update", "predict", "reset"):
        assert callable(getattr(predictor, method))
    for attribute in ("x_pred", "Sigma_pred", "lamb_pred"):
        assert getattr(predictor, attribute) is None
    with pytest.raises((ValueError, RuntimeError)):
        predictor.predict()
    predictor.update(np.array([0.1]), np.array([0.2]))
    points = np.array([[-1.0], [0.1], [0.9]])
    scores = predictor.predict().logpdf(points + 0.3)
    mean = np.array(predictor.x_pred)
    covariance = np.array(predictor.Sigma_pred)
    cached = predictor.residual_density
    predictor.update(np.array([2.0]), np.array([-0.1]))
    assert predictor.residual_density is cached
    np.testing.assert_allclose(predictor.predict().logpdf(points + 1.9), scores, atol=1e-12)
    np.testing.assert_allclose(predictor.x_pred, mean + 1.6, atol=1e-12)
    np.testing.assert_allclose(predictor.Sigma_pred, covariance, atol=1e-12)
    np.testing.assert_allclose(predictor.lamb_pred, np.linalg.eigvalsh(covariance), atol=1e-12)
    assert np.all(predictor.lamb_pred > 0)
    assert predictor.dual_lambda > 0
    predictor.reset()
    assert predictor.x_pred is predictor.Sigma_pred is predictor.lamb_pred is None
    with pytest.raises((ValueError, RuntimeError)):
        predictor.predict()
    predictor.update(np.array([0.1]), np.array([0.2]))
    np.testing.assert_allclose(predictor.predict().logpdf(points + 0.3), scores, atol=1e-12)


@dataclass
class QueryDependentConstant:
    """Numerically constant user-defined class with no cache hint."""

    failure_budget: float = 0.0
    has_constant_shift_radii: bool = False

    def nominal(self, x, u):
        return nominal(x, u)

    def anchor_shift_radii(self, x, u, z_hist):
        return np.full(len(z_hist), 0.6)

    def uniform_shift_bound(self, z_hist):
        return np.full(len(z_hist), 0.6)


@pytest.mark.parametrize("tau", [1, 128, np.inf])
def test_online_lower_path_matches_uniform_cache_and_reacts_to_query(tau):
    data = dict(residuals=[[-0.2], [0.4]], z_hist=[[0.0, 0.0], [0.2, 0.0]], epsilon=0.5)
    ambiguity = AdditiveDriftWassersteinSet(QueryDependentConstant(), **data)
    online = WassersteinLowerDrpp(ambiguity, tau=tau)
    offline = WassersteinLowerDrpp(ambiguity, tau=tau, use_uniform_bound=True)
    points = np.linspace(-2, 2, 13)[:, None]
    last_online = None
    last_offline = None
    for x in (0.0, 0.3, 0.7):
        for predictor in (online, offline):
            predictor.update(np.array([x]), np.array([0.0]))
        np.testing.assert_allclose(online.predict().logpdf(points),
                                   offline.predict().logpdf(points), atol=1e-12)
        assert online.residual_density is not last_online
        if last_offline is not None:
            assert offline.residual_density is last_offline
        last_online, last_offline = online.residual_density, offline.residual_density
    prior = LipschitzDiscrepancyClass(nominal, 0.4)
    dynamic_ambiguity = AdditiveDriftWassersteinSet(prior, **data)
    with pytest.raises(ValueError):
        WassersteinLowerDrpp(dynamic_ambiguity, tau=1, use_uniform_bound=True)
    predictor = WassersteinLowerDrpp(dynamic_ambiguity, tau=tau)
    predictor.update(np.array([0.2]), np.array([0.0]))
    first = predictor.residual_density
    predictor.update(np.array([0.8]), np.array([0.0]))
    assert np.all(predictor.residual_density.radii > first.radii)
    assert not np.allclose(predictor.residual_density.logpdf(points), first.logpdf(points))


@pytest.mark.parametrize("prior", [
    PointwiseEnvelopeClass(nominal, lambda z: 1 + z[0] ** 2, gamma_max=1.25),
    ParametricLinearClass(nominal, lambda z: z, rho=1, phi_bound=1),
    RkhsBallClass(nominal, lambda z, other: z @ other, rho=1, k_max=1),
    LipschitzDiscrepancyClass(nominal, 1, domain_diameter=1),
])
def test_uniform_lower_rejects_query_outside_declared_domain(prior):
    ambiguity = AdditiveDriftWassersteinSet(
        prior, residuals=[[-0.2], [0.4]], z_hist=[[0.0, 0.0], [0.25, 0.0]], epsilon=0.5,
    )
    predictor = WassersteinLowerDrpp(
        ambiguity, tau=1, use_uniform_bound=True, fit_on_init=False,
    )
    assert predictor.residual_density is None
    with pytest.raises(ValueError, match="exceeds the supplied global bound"):
        predictor.update([2.0], [0.0])
    # An invalid first observation must not trigger an expensive offline fit.
    assert predictor.residual_density is None
    with pytest.raises(ValueError, match="exceeds the supplied global bound"):
        ambiguity.stage([2.0], [0.0], mode="lower", use_uniform_bound=True)
    predictor.update([0.2], [0.0])
    previous = predictor.predict()
    with pytest.raises(ValueError, match="exceeds the supplied global bound"):
        predictor.update([2.0], [0.0])
    assert predictor.predict() is previous


class QueryDependentWithLimitedBound(QueryDependentConstant):
    def anchor_shift_radii(self, x, u, z_hist):
        return np.full(len(z_hist), abs(x[0]))


def test_custom_uniform_lower_rejects_insufficient_cached_bound():
    ambiguity = AdditiveDriftWassersteinSet(
        QueryDependentWithLimitedBound(), residuals=[[-0.2], [0.4]],
        z_hist=[[0.0, 0.0], [0.2, 0.0]], epsilon=0.5,
    )
    predictor = WassersteinLowerDrpp(ambiguity, tau=1, use_uniform_bound=True)
    predictor.update([0.5], [0.0])
    cached = predictor.residual_density
    with pytest.raises(ValueError, match="exceed the cached uniform bound"):
        predictor.update([0.8], [0.0])
    assert predictor.residual_density is cached
