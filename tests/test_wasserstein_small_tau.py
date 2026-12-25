"""Independent integration tests for the public small-positive-tau path."""

import numpy as np
import pytest
from scipy.integrate import cubature, quad

from ppsds.ambiguity.additive_drift.wasserstein import WassersteinStage
from ppsds.numerics.wasserstein_smooth import SmoothSettings, fit_stage


def integrate_pdf(density):
    if density.centers.shape[1] == 1:
        x = density.centers[:, 0]
        r = density.radii
        cuts = np.r_[-np.inf, np.unique(np.r_[x-r, x, x+r]), np.inf]
        return sum(quad(lambda z: density.pdf([z]), a, b, epsabs=1e-9,
                        epsrel=1e-7, limit=300)[0]
                   for a, b in zip(cuts[:-1], cuts[1:]))
    pad = max(density.radii) + 35 / density.lambda_dual
    result = cubature(density.pdf, density.centers.min(axis=0)-pad,
                      density.centers.max(axis=0)+pad, rule="gk15",
                      atol=1e-8, rtol=1e-6)
    assert result.status == "converged"
    return float(result.estimate)


@pytest.mark.parametrize("dimension,backend,tau", [
    (1, "cartesian", 1e-3),
    (1, "cartesian", 1e-8),
    (2, "cartesian", 0.2),
    (2, "independent_newton", 0.2),
    (2, "independent_recovery", 0.2),
])
def test_small_tau_normalization_and_power_mean_offset(dimension, backend, tau):
    c = np.array([[-0.2, 0.0], [0.3, 0.1]])[:, :dimension]
    stage = WassersteinStage(c, 0.7, [0.0, 0.0])
    settings = SmoothSettings(tau=tau, integration_2d=backend)
    upper = fit_stage(stage, "upper", settings)
    lower = fit_stage(stage, "lower", settings)
    for density in (upper, lower):
        assert density.diagnostics["success"]
        assert integrate_pdf(density) == pytest.approx(1.0, abs=1e-5)
        assert np.all(np.linalg.eigvalsh(density.covariance) > 0)
        assert density.diagnostics.get("tail_mass_bound", 0.0) <= 1e-6
    # P4 and P6 have identical optimizing densities at zero physical radii;
    # their objective values differ by the constant log(N)/tau.
    assert upper.diagnostics["objective_normalized"] - lower.diagnostics[
        "objective_normalized"] == pytest.approx(np.log(2)/tau, rel=1e-12, abs=1e-7)
    points = np.array([[-0.2, 0.0], [0.1, 0.15], [0.5, -0.3]])[:, :dimension]
    np.testing.assert_allclose(upper.logpdf(points), lower.logpdf(points), atol=1e-7, rtol=0)


@pytest.mark.parametrize("dimension,backend", [(1, "cartesian"), (2, "independent_recovery")])
def test_small_tau_unequal_lower_radii(dimension, backend):
    centers = np.array([[-0.2, 0.0], [0.3, 0.1]])[:, :dimension]
    density = fit_stage(
        WassersteinStage(centers, 0.7, [0.03, 0.27]), "lower",
        SmoothSettings(tau=0.2, integration_2d=backend),
    )
    assert density.diagnostics["success"]
    assert integrate_pdf(density) == pytest.approx(1.0, abs=1e-5)
    assert density.diagnostics.get("tail_mass_bound", 0.0) <= 1e-6
    assert np.all(np.linalg.eigvalsh(density.covariance) > 0)
