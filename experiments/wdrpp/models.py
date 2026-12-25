"""Stationary two-dimensional benchmark models and seeded trajectories."""

from fractions import Fraction as F
from time import perf_counter

import numpy as np
from scipy.stats import gaussian_kde, multivariate_normal

from ppsds import (
    AdditiveDriftWassersteinSet,
    PointwiseEnvelopeClass,
    WassersteinLowerDrpp,
    WassersteinUpperDrpp,
    EigDrpp,
    NoiseDrpp,
)
from ppsds.experiment.noise_laws import NoiseLaw, PiecewiseUniformNoiseLaw
from ppsds.experiment.wasserstein_calibration import residual_statistics
from ppsds.numerics.wasserstein_certificate import score_certificate
from ppsds.numerics.wasserstein_smooth import SmoothSettings
from ppsds.numerics.wasserstein_tau1 import solve_tau1

MASTER = 2026111701
N, T, G = 8, 32, 0.3
METHODS = ("Nominal", "Eig-DRPP", "Noise-DRPP", "KDE", "W-upper", "W-lower", "Oracle")
MAIN_LAWS = ("G", "S3_three_blocks_v1", "C_q01")
NOISES = {
    "G": ("G", {}),
    "S3_three_blocks_v1": (
        "P",
        {"intervals": [[0.0, 0.2], [1.0, 1.3], [4.0, 4.5]], "weights": [0.8, 0.15, 0.05]},
    ),
    **{
        name: ("C", {"weight_small": 1 - q, "variance_small": 0.02})
        for name, q in (
            ("C_q20", 0.2),
            ("C_q10", 0.1),
            ("C_q01", 0.01),
            ("C_q005", 0.005),
            ("C_q001", 0.001),
        )
    },
}
STREAMS = {name: i for i, name in enumerate(NOISES)}
A = np.array([[1.0, 0.1], [0.0, 1.0]])
B = np.eye(2)
SIGMA = np.array([[1.0, 0.5], [0.5, 1.5]])
TRAINING_CONTROL = -np.ones(2)
QUERY_BIAS = np.array([G * np.tanh(4.0), 0.0])


class System:
    """The model used in Section VIII-A, with model mismatch in the additive drift."""

    dimension = 2

    def __init__(self, law, g=G):
        self.noise, self.shape_config = NOISES[law]
        self.g = float(g)
        self.L = np.linalg.cholesky(SIGMA)
        self.noise_law = (
            PiecewiseUniformNoiseLaw(self.shape_config, dimension=2)
            if self.noise == "P"
            else NoiseLaw(self.noise, self.shape_config, dimension=2)
        )
        self.training_control = -1.0
        self.A, self.B = A, B
        self.x0 = np.array([2.0, 1.0])

    def nominal(self, x, u):
        return A @ x + B @ u

    def sample_noise(self, rng):
        return self.L @ self.noise_law.sample(rng)

    def noise_logpdf(self, w):
        if self.noise == "G":
            return multivariate_normal(np.zeros(2), self.L @ self.L.T).logpdf(w)
        w = np.asarray(w)
        coordinates = np.linalg.solve(self.L, w.reshape(-1, 2).T).T
        values = self.noise_law.logpdf(coordinates) - np.linalg.slogdet(self.L)[1]
        return float(values[0]) if w.ndim <= 1 else values


def sample_noise(system, seed, count):
    # Preserve the frozen per-draw RNG order, including mixture selections.
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    return np.array([system.sample_noise(rng) for _ in range(count)])


def stratified_noise(system, seed, count_per_block):
    """Independent draws by true component, with probability weights for the audit."""
    from _calibration import components

    rng = np.random.default_rng(np.random.SeedSequence(seed))
    points, weights = [], []
    law = system.noise_law
    if system.noise == "P":
        for pi, first in zip(law.weights, law.intervals):
            for pj, second in zip(law.weights, law.intervals):
                raw = rng.uniform(
                    [first[0], second[0]], [first[1], second[1]], size=(count_per_block, 2)
                )
                points.append(((raw - law.center) / law.scale) @ system.L.T)
                weights.extend([float(pi * pj) / count_per_block] * count_per_block)
    else:
        for weight, mean, scale in components(system):
            z = mean + scale * rng.normal(size=(count_per_block, 2))
            points.append(z @ system.L.T)
            weights.extend([float(weight) / count_per_block] * count_per_block)
    return np.concatenate(points), np.asarray(weights)


def training_data(system, stream, repeat):
    bias = np.array([system.g * np.tanh(8 * (system.training_control + 0.5)), 0.0])
    return sample_noise(system, [MASTER, stream, 10, repeat], N) + bias


def actual_residuals(system, noises):
    """Propagate actual ordinary trajectories under the shifted (zero) control."""
    n_paths, horizon, d = noises.shape
    X = np.empty((n_paths, horizon + 1, d))
    U = np.zeros_like(noises)
    bias = np.zeros_like(noises)
    X[:, 0] = system.x0
    for k in range(horizon):
        bias[:, k, 0] = system.g * np.tanh(8 * (U[:, k, 0] + 0.5))
        X[:, k + 1] = X[:, k] @ A.T + U[:, k] @ B.T + bias[:, k] + noises[:, k]
    residuals = X[:, 1:] - X[:, :-1] @ A.T - U @ B.T
    np.testing.assert_allclose(residuals, noises + bias, atol=1e-12, rtol=1e-12)
    return residuals


def exact_truth_moments(system):
    """Moments of the actual binary64-standardized generating law."""
    from _calibration import components

    if system.noise == "P":
        law = system.noise_law
        previous = F(0)
        moments = [F(0), F(0)]
        for edge, bounds in zip(law.cdf, law.intervals):
            weight = F(float(edge)) - previous
            previous = F(float(edge))
            lo, hi = map(lambda x: F(float(x)), bounds)
            for order in (1, 2):
                moments[order - 1] += (
                    weight * (hi ** (order + 1) - lo ** (order + 1)) / ((order + 1) * (hi - lo))
                )
        center, scale = F(float(law.center)), F(float(law.scale))
        mu = float((moments[0] - center) / scale)
        var = float((moments[1] - moments[0] ** 2) / scale**2)
        return system.L @ np.full(2, mu), var * (system.L @ system.L.T)
    entries = []
    for weight, mean, scales in components(system):
        shift = [
            sum((F(float(system.L[i, j])) * F(float(mean[j])) for j in range(2)), F(0))
            for i in range(2)
        ]
        matrix = [
            [F(float(system.L[i, j])) * F(float(scales[j])) for j in range(2)] for i in range(2)
        ]
        entries.append((weight, shift, matrix))
    mean = [sum((w * m[i] for w, m, a in entries), F(0)) for i in range(2)]
    covariance = [
        [
            sum(
                (
                    w
                    * (
                        sum((a[i][k] * a[j][k] for k in range(2)), F(0))
                        + (m[i] - mean[i]) * (m[j] - mean[j])
                    )
                    for w, m, a in entries
                ),
                F(0),
            )
            for j in range(2)
        ]
        for i in range(2)
    ]
    return np.asarray(mean, float), np.asarray(covariance, float)


class RowKDE:
    """Adapt SciPy's column-oriented KDE to the common (points, d) interface."""

    def __init__(self, model):
        self.model = model

    def logpdf(self, points):
        return self.model.logpdf(np.asarray(points).T)

    def __getattr__(self, name):
        return getattr(self.model, name)


def fit_methods(system, samples, epsilon, multiplier, tau, *, progress=None):
    """Fit all six methods afresh. W methods use the public Algorithm 1 API."""
    densities, model_records, timings = {}, {}, []
    means, covariances, _ = residual_statistics(samples[:, None, :])
    covariance = (covariances[0] + covariances[0].T) / 2
    means_truth, covariance_truth = exact_truth_moments(system)
    for method in METHODS[:-1]:
        start = perf_counter()
        predictor = None
        if method == "Nominal":
            density = multivariate_normal(means[0], covariance)
            record = {
                "kind": "gaussian",
                "mean": means[0].tolist(),
                "covariance": covariance.tolist(),
            }
        elif method in ("Noise-DRPP", "Eig-DRPP"):
            cls = EigDrpp if method == "Eig-DRPP" else NoiseDrpp
            predictor = cls(
                system.nominal,
                means_truth.copy(),
                covariance_truth.copy(),
                [lambda x, u: system.g**2, 0.0, 1.0],
            )
            predictor.update(np.zeros(2), np.zeros(2))
            mu, cov = predictor.x_pred.copy(), predictor.Sigma_pred.copy()
            density = multivariate_normal(mu, cov)
            record = {"kind": "gaussian", "mean": mu.tolist(), "covariance": cov.tolist()}
        elif method == "KDE":
            kde = gaussian_kde(
                samples.T, bw_method=lambda model: multiplier * model.scotts_factor()
            )
            density = RowKDE(kde)
            record = {
                "kind": "kde",
                "samples": samples.tolist(),
                "factor": float(kde.factor),
                "multiplier": multiplier,
            }
        else:
            dyn = PointwiseEnvelopeClass(system.nominal, g=system.g)
            z_hist = np.column_stack(
                (np.zeros((len(samples), 2)), np.tile(TRAINING_CONTROL, (len(samples), 1)))
            )
            ambiguity = AdditiveDriftWassersteinSet(
                dyn, epsilon=epsilon, residuals=samples, z_hist=z_hist
            )
            cls = WassersteinUpperDrpp if method == "W-upper" else WassersteinLowerDrpp
            settings = SmoothSettings(tau=tau, integration_2d="independent_recovery")
            predictor = cls(ambiguity, tau=tau, settings=settings)
            density = predictor.residual_density
            peak = (
                float(np.max(density.s))
                + (np.log(len(density.s)) / density.tau if density.mode == "plus" else 0.0)
                - density.log_normalizer
            )
            if peak >= np.log(1e20):
                raise ArithmeticError("Predictive density cap exceeded")
            record = {
                "kind": "smooth",
                "parameters": density.parameters(),
                "certificate": score_certificate(density, epsilon, len(samples), 2 * G),
            }
        offline_seconds = perf_counter() - start
        densities[method] = density
        model_records[method] = record
        timing = {
            "method": method,
            "offline_fit_seconds": offline_seconds,
            "online_update_median_seconds": None,
            "online_score_median_seconds": None,
        }
        if method.startswith("W-"):
            # Update and score separately, and verify an actual nonzero state translation.
            xs = np.array([2.0, 1.0])
            point = system.nominal(xs, np.zeros(2)) + samples[0]
            predictor.update(xs, np.zeros(2))
            np.testing.assert_allclose(
                predictor.predict().logpdf(point),
                density.logpdf(samples[0]),
                atol=1e-11,
                rtol=1e-11,
            )
            updates, scores = [], []
            for _ in range(100):
                then = perf_counter()
                predictor.update(xs, np.zeros(2))
                updates.append(perf_counter() - then)
                then = perf_counter()
                predictor.predict().logpdf(point)
                scores.append(perf_counter() - then)
            timing.update(
                online_update_median_seconds=float(np.median(updates)),
                online_score_median_seconds=float(np.median(scores)),
            )
        timings.append(timing)
        if progress:
            progress(f"{method}: fit completed in {offline_seconds:.3f}s")
    return densities, model_records, timings


def tau1_bounds(samples, epsilon):
    start = perf_counter()
    lower = solve_tau1(samples, epsilon, 2 * G, "plus")
    upper = solve_tau1(samples, epsilon, 0.0, "minus")
    return {
        "lower_average": float(lower.diagnostics["objective_normalized"]),
        "upper_average": float(upper.diagnostics["objective_normalized"]),
        "tau1_seconds": perf_counter() - start,
    }


def support_set(samples, covariance=SIGMA):
    """The frozen expanded finite-support adversary (no moment constraints)."""
    L = np.linalg.cholesky(covariance)
    points = [samples, np.zeros((1, 2)), np.sqrt(2) * L.T, -np.sqrt(2) * L.T]
    for count, width in [(11, 4.0), (21, 4.0), (21, 8.0)]:
        x = np.linspace(-width, width, count)
        points.append(np.stack(np.meshgrid(x, x), axis=-1).reshape(-1, 2) @ L.T)
    support = np.unique(np.vstack(points), axis=0)
    assert all(np.any(np.all(support == source, axis=1)) for source in samples)
    return support
