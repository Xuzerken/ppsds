"""Exact maximum-kernel programs P3 and P5 in one and two dimensions.

The envelope is piecewise exponential, including the two infinite tails.
Its mass and first two moments can be evaluated without smoothing. A
convex cutting-plane minimization handles positive-measure ties without
requiring a differentiable objective. The reported optimality gap is
numerical (not an interval-arithmetic certificate).
"""
from math import factorial

import numpy as np
from scipy.optimize import linprog
from scipy.special import gammainc, gammaln

from .wasserstein_panels import critical_points
from .wasserstein_smooth import SmoothDensity, _require_positive_covariance


def _decay_integrals(lam, width, slope):
    """Three moments of exp(-lam*t) on [0,width], or of a constant."""
    powers = np.arange(1, 4)
    if slope == 0:
        return width**powers / powers
    if np.isinf(width):
        return np.array([1.0, 1.0, 2.0]) / lam**powers
    q = lam * width
    if q < 0.1:
        # Stable Taylor expansion on short finite intervals. At q < 0.1
        # the 12-term truncation is below double-precision roundoff.
        return width**powers * sum(
            (-q)**k / (factorial(k) * (powers + k)) for k in range(12)
        )
    return np.array([1.0, 1.0, 2.0]) * gammainc(powers, q) / lam**powers


def integrate_exact_1d(centers, radii, lam, s, *, moments=False):
    """Return scaled mass, lambda derivative, intercept subgradient and moments."""
    points = np.asarray(centers, dtype=float).reshape(-1)
    radii, s = np.asarray(radii, dtype=float), np.asarray(s, dtype=float)
    if lam <= 0 or not np.isfinite(lam):
        raise ValueError("lambda must be finite and strictly positive.")
    n = len(points)
    cuts = critical_points(points, radii, lam, s)
    bounds = np.r_[-np.inf, cuts, np.inf]
    shift = float(np.max(s))
    total = np.zeros(n + 2 + (2 if moments else 0))
    for a, b in zip(bounds[:-1], bounds[1:]):
        if np.isneginf(a):
            ref, direction, width = b, -1.0, np.inf
            mid = b - 1 / lam
        elif np.isposinf(b):
            ref, direction, width = a, 1.0, np.inf
            mid = a + 1 / lam
        else:
            mid = a + (b - a) / 2
            width = b - a
            h = np.maximum(np.abs(mid - points) - radii, 0.0)
            kernel_slopes = np.where(mid < points - radii, lam,
                                     np.where(mid > points + radii, -lam, 0.0))
            j = int(np.argmax(s - lam * h))
            ref, direction = (b, -1.0) if kernel_slopes[j] > 0 else (a, 1.0)
        hmid = np.maximum(np.abs(mid - points) - radii, 0.0)
        scores = s - lam * hmid
        sl = np.where(mid < points - radii, -1.0,
                      np.where(mid > points + radii, 1.0, 0.0))
        j = int(np.argmax(scores))
        # Distinct slopes can cross at an isolated point. A positive-length
        # tie has the same slope and intercept; any convex combination is
        # an admissible subgradient.
        tied = (sl == sl[j]) & (np.abs(scores - scores[j]) <= (
            8 * np.finfo(float).eps * max(1.0, abs(scores[j]))
        ))
        weights = tied / np.sum(tied)
        decay = sl[j] * direction
        if decay < 0:
            raise ArithmeticError("Incorrect maximum-envelope partition.")
        h_ref = np.maximum(np.abs(ref - points) - radii, 0.0)
        density_at_ref = np.exp(s[j] - lam * h_ref[j] - shift)
        i0, i1, i2 = density_at_ref * _decay_integrals(lam, width, decay)
        total[0] += i0
        total[1] -= float(weights @ h_ref) * i0 + direction * float(weights @ sl) * i1
        total[2:n+2] += weights * i0
        if moments:
            total[n+2] += ref*i0 + direction*i1
            total[n+3] += ref*ref*i0 + 2*ref*direction*i1 + i2
    if not np.isfinite(total).all() or total[0] <= 0:
        raise ArithmeticError("Invalid exact-envelope integrals.")
    return total, shift


def fit_exact(stage, method, settings):
    """Fit the unsmoothed program; fail explicitly if a numerical gate fails."""
    centers = stage.residuals
    n, d = centers.shape
    radii = stage.kernel_radii(method)
    epsilon = stage.epsilon
    mode = "minus" if method == "upper" else "plus"
    if n == 1:  # The max and both LSE operators coincide for a single anchor.
        from .wasserstein_tau1 import solve_tau1

        density = solve_tau1(centers, epsilon, radii, mode)
        density.tau = np.inf
        density.diagnostics["objective_gap_estimate"] = 0.0
        return density
    if d not in (1, 2):
        raise NotImplementedError("Unsmoothed maximum-kernel solver supports dimensions 1 and 2.")

    # Normalize length units to epsilon to keep integration and search
    # tolerances meaningful across units. Centering improves raw moments.
    origin = centers.mean(axis=0)
    c = (centers - origin)/epsilon
    r = radii/epsilon

    def evaluate(theta, moments=False, check=False):
        lam, t = theta[0], np.r_[0.0, theta[1:]]
        if d == 1:
            val, shift = integrate_exact_1d(c, r, lam, t, moments=moments)
            error = 0.0
        else:
            from .wasserstein_exact2d import integrate_exact_2d

            val, shift, error = integrate_exact_2d(
                c, r, lam, t, moments=moments, rtol=min(settings.check_rtol, 1e-9 if check else 1e-8),
                max_subdivisions=settings.max_subdivisions, alternate_rule=check
            )
        log_z = float(np.log(val[0]) + shift + d*np.log(epsilon))
        f = float(theta[0] - np.mean(t) + log_z)
        g = np.r_[1 + val[1] / val[0], val[3:n+2] / val[0] - 1 / n]
        return f, g, log_z, val, error/val[0]

    # The objective is convex in theta=(epsilon*lambda,t_2,...,t_N).
    # The zero-radius kernel at max(t) alone bounds the mass from below:
    # F >= x - d*log(x) + log(H_d(1,0)) + d*log(epsilon)
    #      + max(t)-mean(t).
    # This yields a compact sublevel box without arbitrary optimizer bounds.
    theta = np.r_[float(d), np.zeros(n-1)]
    f0, _, _, _, _ = evaluate(theta)
    global_floor = (
        d-d*np.log(d)+d*np.log(epsilon)+np.log(2.0)+d/2*np.log(np.pi)
        -gammaln(d/2)+gammaln(d)
    )
    slack = max(f0 - global_floor, 0.0)
    x_lo = d*np.exp(-slack/d-1)
    x_hi = 2*d*(slack/d+1)
    t_limit = max(n*slack + 1e-8, 1e-8)
    if x_lo <= 0 or not np.isfinite([x_lo, x_hi, t_limit]).all():
        raise ArithmeticError("Unrepresentable exact-solver sublevel box.")
    # Supporting hyperplanes bound the convex objective from below; an
    # incumbent feasible normalized density bounds it from above.
    box = [(x_lo, x_hi)] + [(-t_limit, t_limit)]*(n-1) + [(global_floor-1e-8, None)]
    cuts, bounds, history = [], [], []
    best, best_f, lower = theta.copy(), f0, global_floor
    tolerance = max(5e-8, min(settings.check_rtol, 1e-6))
    for it in range(max(300, 4*settings.maxiter)):
        f, g, _, _, _ = evaluate(theta)
        if f < best_f:
            best, best_f = theta.copy(), f
        cuts.append(np.r_[g, -1.0])
        bounds.append(float(g @ theta - f))
        if best_f - lower <= tolerance:
            break
        # These are supporting planes based on the numerical subgradients.
        result = linprog(np.r_[np.zeros(n), 1.0], A_ub=cuts, b_ub=bounds, bounds=box,
                         method="highs", options={"dual_feasibility_tolerance": 1e-9,
                                                  "primal_feasibility_tolerance": 1e-9})
        if not result.success:
            raise ArithmeticError(f"Exact-envelope convex solve failed: {result.message}")
        theta = result.x[:-1]
        lower = max(lower, float(result.fun))
        history.append({"iteration": it, "objective_gap": float(best_f-lower)})
        if best_f + 1e-8 < lower:
            raise ArithmeticError("Numerical supporting planes are inconsistent.")
    else:
        raise ArithmeticError(f"Exact-envelope objective gap did not close: {best_f-lower:.3g}")
    f, _, log_z, val, error = evaluate(best, moments=True, check=True)
    if abs(f-best_f) > 2e-7 or f - lower > tolerance + 2e-7 or error > settings.check_rtol:
        raise ArithmeticError("Exact-envelope independent quadrature check failed.")
    t = np.r_[0.0, best[1:]]
    lam = float(best[0] / epsilon)
    mu = val[n+2:n+2+d] / val[0]
    covariance = epsilon**2*(val[n+2+d:].reshape(d, d)/val[0] - np.outer(mu, mu))
    covariance = (covariance + covariance.T)/2
    _require_positive_covariance(covariance)
    diag = {
        "solver_version": f"exact_maximum_{d}d_v1",
        "success": True,
        "objective_normalized": -f,
        "objective_gap_estimate": max(0.0, float(f-lower)),
        "objective_upper_bound_estimate": -lower,
        "independent_mass_difference": abs(np.expm1(f-best_f)),
        "quadrature_error_relative": error,
        "normalization": ("piecewise exponential integration" if d == 1
                          else "layer-cake disk-union integration"),
        "global_optimality_certified": False,
        "iterations": it+1,
        "history": history,
    }
    return SmoothDensity(centers.copy(), radii.copy(), lam, t-log_z, np.inf,
                         mode, 0.0, diag, origin+epsilon*mu, covariance)
