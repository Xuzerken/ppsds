"""Analytic tau=1 Wasserstein kernel masses, values and densities (any dimension).

For R >= 0 and lambda > 0, the kernel is exp(-lambda (||x|| - R)_+).
The minus derivative of its mass is returned alongside the mass.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp, xlogy

from .wasserstein_smooth import SmoothDensity


def _positive_scalar(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return value


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    integer = int(value)
    if value != integer or integer < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return integer


def _radii(radii):
    R = np.asarray(radii, dtype=float)
    if R.size == 0 or np.any(R < 0) or not np.isfinite(R).all():
        raise ValueError("Kernel radii must be finite and nonnegative.")
    return R


def _log_sphere(dimension):
    return np.log(2.0) + dimension / 2 * np.log(np.pi) - gammaln(dimension / 2)


def _log_terms(lam, R, dimension, moment=0):
    """Log masses of the plateau and gamma-tail components."""
    m = dimension + moment
    j = np.arange(m)
    tail = (
        gammaln(m) - gammaln(m - j)
        + xlogy(m - 1 - j, R[..., None])
        - (j + 1) * np.log(lam)
    )
    inside = xlogy(m, R) - np.log(m)
    return _log_sphere(dimension) + np.concatenate((inside[..., None], tail), axis=-1)


def _log_mass_rate(lam, R, dimension, moment=0):
    logs = _log_terms(lam, R, dimension, moment)
    log_mass = logsumexp(logs, axis=-1)
    # This is lambda times -H'(lambda)/H(lambda); it avoids division by
    # exponentially large or small unnormalized kernel masses.
    rate = np.exp(logs[..., 1:] - log_mass[..., None]) @ np.arange(
        1, dimension + moment + 1, dtype=float
    )
    return log_mass, rate


def radial_mass(lam, radii, dimension, moment=0):
    """Return H and -dH/dlambda, optionally weighted by ||x||**moment.

    Inputs may be scalar or an array of nonnegative radii. The expression is
    the polar-integral polynomial in R and inverse powers of lambda.
    """
    lam = _positive_scalar(lam, "lambda")
    dimension = _integer(dimension, "dimension", 1)
    moment = _integer(moment, "moment", 0)
    R = _radii(radii)
    logs, rate = _log_mass_rate(lam, R, dimension, moment)
    with np.errstate(over="ignore", under="ignore"):
        mass = np.exp(logs)
        derivative = np.exp(logs + np.log(rate) - np.log(lam))
    if not np.all(np.isfinite(mass)) or not np.all(np.isfinite(derivative)):
        raise OverflowError("Radial kernel mass or derivative is not representable.")
    if np.any(mass <= 0):
        raise FloatingPointError("Radial kernel mass underflow.")
    return mass, derivative


def _lower_lambda(epsilon, radii, dimension):
    if np.all(radii == 0):
        return dimension / epsilon

    # In scaled coordinates x = epsilon * lambda, G(lambda)*epsilon^-1-1
    # is decreasing from +infinity to -1. The mixture rates are <= d_x.
    def root(x):
        _, rate = _log_mass_rate(x / epsilon, radii, dimension)
        return float(np.mean(rate) - x)

    hi = float(dimension)
    lo = hi / 2
    if root(hi) >= 0:
        return hi / epsilon  # roundoff at the zero-radius limiting root
    while root(lo) <= 0:
        lo /= 2
        if lo <= np.finfo(float).tiny or lo / epsilon <= 0:
            raise FloatingPointError("Positive lower-bound root is not representable.")
    x = brentq(root, lo, hi, xtol=np.nextafter(0.0, 1.0), rtol=1e-14)
    return float(x / epsilon)


def upper_bound_tau1(epsilon, dimension):
    """Corollary 1: stage upper value at tau=1, independent of the anchors."""
    e = _positive_scalar(epsilon, "epsilon")
    d = _integer(dimension, "dimension", 1)
    return float(-d + d * (np.log(d) - np.log(e)) - _log_sphere(d) - gammaln(d))


def lower_bound_tau1(epsilon, radii, dimension):
    """Corollary 2: stage lower value at tau=1 with one radius per anchor.

    Use query-independent radius bounds for the additive multistep guarantee.
    """
    e = _positive_scalar(epsilon, "epsilon")
    d = _integer(dimension, "dimension", 1)
    R = np.atleast_1d(_radii(radii))
    if R.ndim != 1:
        raise ValueError("One-dimensional radius array required.")
    lam = _lower_lambda(e, R, d)
    log_mass, _ = _log_mass_rate(lam, R, d)
    return float(-lam * e - np.log(len(R)) - np.mean(log_mass))


def multistep_upper_bound_tau1(epsilons, dimension):
    """Sum Corollary 1 stage values over the supplied horizon."""
    d = _integer(dimension, "dimension", 1)
    return float(sum(upper_bound_tau1(e, d) for e in epsilons))


def multistep_lower_bound_tau1(epsilons, stage_radii, dimension):
    """Sum Corollary 2 stage values using uniform query-independent radii."""
    epsilons, stage_radii = list(epsilons), list(stage_radii)
    if len(epsilons) != len(stage_radii):
        raise ValueError("Each stage requires one epsilon and one array of radii.")
    d = _integer(dimension, "dimension", 1)
    return float(sum(lower_bound_tau1(e, r, d) for e, r in zip(epsilons, stage_radii)))


def solve_tau1(centers, epsilon, radii=None, mode="minus"):
    """Construct the normalized tau=1 mixture and its analytic moments."""
    centers = np.asarray(centers, dtype=float)
    if (centers.ndim != 2 or not len(centers) or centers.shape[1] < 1
            or not np.isfinite(centers).all()):
        raise ValueError("Finite, nonempty (N, d) centers required.")
    n, d = centers.shape
    R = np.zeros(n) if radii is None else np.broadcast_to(_radii(radii), (n,)).copy()
    epsilon = _positive_scalar(epsilon, "epsilon")
    if mode not in ("minus", "plus"):
        raise ValueError("Mode must be minus (P4) or plus (P6).")
    if mode == "minus" and np.any(R != 0):
        raise ValueError("P4 has zero kernel radii.")
    lam = d / epsilon if mode == "minus" else _lower_lambda(epsilon, R, d)
    log_mass, rate = _log_mass_rate(lam, R, d)
    s = -log_mass if mode == "minus" else -np.log(n) - log_mass
    mean = centers.mean(axis=0)
    log_m2, _ = _log_mass_rate(lam, R, d, moment=2)
    covariance = (centers - mean).T @ (centers - mean) / n + np.eye(d) * float(
        np.exp(log_m2 - log_mass).mean() / d
    )
    objective = float(-lam * epsilon + np.mean(s))
    residual = float(epsilon - np.mean(rate) / lam)
    if not np.isfinite(covariance).all() or not np.isfinite([lam, residual, objective]).all():
        raise FloatingPointError("Tau=1 solution or moments not representable.")
    if np.linalg.eigvalsh(covariance)[0] <= 0:
        raise FloatingPointError("Tau=1 covariance is not positive definite.")
    return SmoothDensity(
        centers.copy(),
        R.copy(),
        float(lam),
        s,
        1.0,
        mode,
        0.0,
        {
            "solver_version": "tau1_radial_v2",
            "success": True,
            "objective_normalized": objective,
            "gradient_inf": abs(residual),
            "normalization": "analytic radial masses",
            "scope": "tau1 value and density, not tau128 objective or statistical coverage",
        },
        mean,
        covariance,
    )


def sample_radial_kernel(rng, count, dimension, lam, R):
    """Sample the plateau ball or translated gamma-tail components exactly."""
    count = _integer(count, "count", 0)
    dimension = _integer(dimension, "dimension", 1)
    lam = _positive_scalar(lam, "lambda")
    R = float(_radii(R))
    log_terms = _log_terms(lam, np.asarray(R), dimension)
    choice = rng.choice(len(log_terms), count, p=np.exp(log_terms - logsumexp(log_terms)))
    radius = np.empty(count)
    inside = choice == 0
    radius[inside] = R * rng.random(inside.sum()) ** (1 / dimension)
    for j in range(dimension):
        mask = choice == j + 1
        radius[mask] = R + rng.gamma(j + 1, 1 / lam, mask.sum())
    if dimension == 1:
        return (radius * rng.choice([-1.0, 1.0], count))[:, None]
    if dimension == 2:  # preserve the historical 2D direction-sampling sequence
        angle = rng.uniform(0, 2 * np.pi, count)
        return radius[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    directions = rng.normal(size=(count, dimension))
    norms = np.linalg.norm(directions, axis=1)
    while np.any(norms == 0):
        zero = norms == 0
        directions[zero] = rng.normal(size=(zero.sum(), dimension))
        norms = np.linalg.norm(directions, axis=1)
    return radius[:, None] * directions / norms[:, None]


def sample_smooth_density(density, count, rng, max_proposals=4000000):
    """Independent rejection samples using an analytic sum-of-kernels envelope."""
    p = density
    if p.tau < 1:
        raise ValueError("This envelope requires tau >= 1.")
    count = _integer(count, "count", 1)
    n, d = p.centers.shape
    logH, _ = _log_mass_rate(p.lambda_dual, p.radii, d)
    logterms = p.s + logH
    logsum = float(logsumexp(logterms))
    weights = np.exp(logterms - logsum)
    offset = np.log(n) / p.tau if p.mode == "minus" else 0.0
    logM = logsum - offset - p.log_normalizer
    if logM < -1e-6:
        raise ArithmeticError("Envelope mass below one: check density normalization")
    accepted = []
    total = 0
    have = 0
    while have < count:
        batch = min(max(2048, int((count - have) * np.exp(min(logM, 5)) * 1.1)), 100000)
        if total + batch > max_proposals:
            raise ArithmeticError("Density sampling proposal budget exhausted")
        choices = rng.choice(n, batch, p=weights)
        points = np.empty((batch, d))
        for i in range(n):
            mask = choices == i
            points[mask] = p.centers[i] + sample_radial_kernel(
                rng, int(mask.sum()), d, p.lambda_dual, p.radii[i]
            )
        phi = np.maximum(np.linalg.norm(points[:, None] - p.centers[None], axis=2) - p.radii, 0.0)
        log_envelope = logsumexp(p.s - p.lambda_dual * phi, axis=1) - offset - p.log_normalizer
        log_accept = p.logpdf(points) - log_envelope
        if np.max(log_accept) > 1e-8:
            raise ArithmeticError("Rejection envelope violated")
        selected = points[np.log(rng.random(batch)) <= log_accept]
        accepted.append(selected)
        total += batch
        have += len(selected)
    return np.concatenate(accepted)[:count], {
        "proposals": total,
        "accepted_before_trim": have,
        "log_envelope_mass": float(logM),
        "sampler": "analytic_kernel_envelope_rejection",
    }