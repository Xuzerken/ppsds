"""Regressions for finite-tau convergence and translation-safe covariance."""

import hashlib
import json

import numpy as np
import pytest

from ppsds.ambiguity.additive_drift.wasserstein import WassersteinStage
from ppsds.numerics.wasserstein_recovery2d import (
    PRECISIONS,
    SOLVER_VERSION,
    load_checkpoint,
    problem_identity,
)
from ppsds.numerics.wasserstein_smooth import SmoothSettings, fit_stage


@pytest.mark.parametrize("tau", [0.5, 8.0, 128.0, np.inf])
@pytest.mark.parametrize("method,epsilon,radius,center", [
    ("lower", 1e-6, 0.2, 0.0),
    ("upper", 0.01, 0.0, 1e6),
])
def test_single_anchor_matches_independent_closed_form(tau, method, epsilon, radius, center):
    """For N=1 the exact, P4 and P6 kernels coincide for every tau."""
    stage = WassersteinStage([[center]], epsilon, [radius])
    density = fit_stage(stage, method, SmoothSettings(tau=tau))
    lam = 2 / (epsilon + np.sqrt(epsilon**2 + 4 * epsilon * radius))
    mass = 2 * (radius + 1 / lam)
    variance = 2 * (radius**3 / 3 + radius**2 / lam
                    + 2 * radius / lam**2 + 2 / lam**3) / mass
    assert density.diagnostics["success"]
    assert density.tau == tau
    assert density.lambda_dual == pytest.approx(lam, rel=1e-10)
    assert density.diagnostics["objective_normalized"] == pytest.approx(
        -lam * epsilon - np.log(mass), abs=1e-10
    )
    np.testing.assert_allclose(density.mean, [center], rtol=0, atol=1e-12)
    np.testing.assert_allclose(density.covariance, [[variance]], rtol=1e-9, atol=0)
    assert density.covariance[0, 0] > 0
    assert density.logpdf([center]) == pytest.approx(-np.log(mass), abs=1e-10)


def test_small_radius_separated_anchors_do_not_accept_truncated_lambda_search():
    """Separated exponential peaks agree with their independent tail limit."""
    epsilon = 0.01
    tau = 128.0
    density = fit_stage(
        WassersteinStage([[-1.0], [1.0]], epsilon, [0.0, 0.0]),
        "upper", SmoothSettings(tau=tau),
    )
    # At separation 200 decay lengths, the overlap corrections are negligible.
    assert density.diagnostics["success"]
    assert density.lambda_dual == pytest.approx(1 / epsilon, rel=1e-6)
    assert density.diagnostics["objective_normalized"] == pytest.approx(
        -1 - np.log(4 * epsilon) + np.log(2) / tau, abs=1e-7
    )
    assert density.covariance[0, 0] == pytest.approx(1 + 2 * epsilon**2, rel=1e-7)


@pytest.mark.parametrize("method", ["upper", "lower"])
def test_exact_multi_anchor_covariance_must_be_representable(method):
    """Duplicate anchors yield a Laplace density; its covariance cannot be zero."""
    settings = SmoothSettings(tau=np.inf)
    density = fit_stage(WassersteinStage([[0.0], [0.0]], 1e-6, [0.0, 0.0]),
                        method, settings)
    assert density.diagnostics["success"]
    assert density.covariance[0, 0] == pytest.approx(2e-12, rel=1e-9, abs=0)
    # The true variance 2*epsilon**2 is positive but not representable
    # in binary64. Reject instead of reporting a successful singular density.
    with pytest.raises(ArithmeticError, match="covariance is not positive definite"):
        fit_stage(WassersteinStage([[0.0], [0.0]], 1e-170, [0.0, 0.0]),
                  method, settings)


@pytest.mark.parametrize("backend,method", [
    ("cartesian", "upper"),
    ("cartesian", "lower"),
    ("independent_newton", "upper"),
    ("independent_newton", "lower"),
    ("independent_recovery", "upper"),
    pytest.param("independent_recovery", "lower", marks=pytest.mark.slow),
])
def test_small_covariance_translation_invariance_2d(backend, method):
    """All finite smooth backends must preserve covariance under translation."""
    centers = np.array([[-0.004, 0.0], [0.004, 0.003]])
    shift = np.array([1e6, -1e6])
    radii = [0.002, 0.006]
    settings = SmoothSettings(integration_2d=backend)
    p = fit_stage(WassersteinStage(centers, 0.01, radii), method, settings)
    q = fit_stage(WassersteinStage(centers + shift, 0.01, radii), method, settings)
    assert p.diagnostics["success"] and q.diagnostics["success"]
    assert np.min(np.linalg.eigvalsh(q.covariance)) > 0
    np.testing.assert_allclose(q.covariance, p.covariance, rtol=2e-5, atol=1e-10)
    np.testing.assert_allclose(q.mean - shift, p.mean, rtol=0, atol=1e-8)
    assert q.lambda_dual == pytest.approx(p.lambda_dual, rel=2e-5)
    assert q.diagnostics["objective_normalized"] == pytest.approx(
        p.diagnostics["objective_normalized"], abs=2e-5
    )
    points = np.array([[0.0, 0.0], [0.003, 0.006], [-0.005, 0.001]])
    np.testing.assert_allclose(q.logpdf(points + shift), p.logpdf(points), rtol=0, atol=2e-5)


def test_recovery_rejects_pre_scaling_small_radius_checkpoint(tmp_path):
    stage = WassersteinStage([[0.0, 0.0], [0.004, 0.003]], 0.01, [0.002, 0.006])
    settings = SmoothSettings(integration_2d="independent_recovery")
    old_payload = dict(
        centers=stage.residuals.tolist(),
        epsilon=stage.epsilon,
        radii=stage.kernel_radii("lower").tolist(),
        method="lower",
        tau=settings.tau,
        gradient_tolerance=settings.gradient_tolerance,
        max_subdivisions=settings.max_subdivisions,
        solver=SOLVER_VERSION,
        precisions=PRECISIONS,
    )
    old_identity = hashlib.sha256(json.dumps(old_payload, sort_keys=True).encode()).hexdigest()
    checkpoint = tmp_path / "old_coordinate.json"
    checkpoint.write_text(json.dumps({
        "problem_identity": old_identity, "theta": [1.0, 0.0], "precision_level": 0,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="identity mismatch"):
        load_checkpoint(checkpoint, problem_identity(stage, "lower", settings), 2)
