"""P4/P6 smooth densities with adaptive quadrature in dimensions one and two.

The common intercept is eliminated analytically. All integration error fields
are numerical estimates, not interval certificates of global optimality.
Requires scipy >= 1.15 for the two-dimensional cubature implementation.
"""
from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np
from scipy.integrate import cubature, quad_vec
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


@dataclass(frozen=True)
class SmoothSettings:
    tau: float = 128.0
    fit_rtol: float = 1e-5
    check_rtol: float = 1e-6
    max_subdivisions: int = 10000
    maxiter: int = 250
    gradient_tolerance: float = 8e-5
    integration_1d: str = "adaptive"
    panel_order: int = 12
    check_1d: str = "adaptive"
    integration_2d: str = "cartesian"
    checkpoint_path: str | None = None
    resume_checkpoint: bool = True

    def __post_init__(self):
        if self.tau <= 0 or np.isnan(self.tau):
            raise ValueError("tau must be positive (infinity selects the exact maximum).")
        for name in ("fit_rtol", "check_rtol", "gradient_tolerance"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        for name in ("max_subdivisions", "maxiter", "panel_order"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or int(value) != value or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.integration_1d not in ("adaptive", "panels") or self.check_1d not in ("adaptive", "panels_refined"):
            raise ValueError("Unknown 1D integration method.")
        if self.integration_2d not in ("cartesian", "independent_newton", "independent_recovery"):
            raise ValueError("Unknown 2D integration method.")


@dataclass
class SmoothDensity:
    centers: np.ndarray
    radii: np.ndarray
    lambda_dual: float
    s: np.ndarray
    tau: float
    mode: str
    log_normalizer: float
    diagnostics: dict = field(default_factory=dict)
    mean: np.ndarray | None = None
    covariance: np.ndarray | None = None

    def logpdf(self, x):
        x = np.asarray(x, dtype=float)
        d = self.centers.shape[1]
        if x.ndim > 2 or (x.ndim == 1 and x.size != d) or (x.ndim == 2 and x.shape[1] != d) or (x.ndim == 0 and d != 1):
            raise ValueError("Pass a single (d,) point or a batch with shape (M, d).")
        scalar = x.ndim <= 1
        points = x.reshape(-1, self.centers.shape[1])
        distances = np.linalg.norm(points[:, None] - self.centers[None], axis=2)
        phi = np.maximum(distances - self.radii, 0)
        a = self.s - self.lambda_dual * phi
        if np.isinf(self.tau):
            result = np.max(a, axis=1)
        elif self.tau < 1:
            # Separate the common log(N)/tau offset before taking a power
            # mean. This avoids overflowing exp(log(N)/tau) for P6.
            peak = float(np.max(self.s))
            offset = np.log(len(self.s)) / self.tau if self.mode == "plus" else 0.0
            # Keep the huge P6 offset in log_normalizer, rather than in the
            # individual intercepts. The two cancel *before* adding peak.
            result = _small_tau_log_mean(self.s - peak - self.lambda_dual * phi,
                                         self.tau, axis=1) + (peak + (offset - self.log_normalizer))
            return float(result[0]) if scalar else result
        else:
            result = logsumexp(self.tau * a, axis=1) / self.tau
            if self.mode == "minus":
                result -= np.log(len(self.s)) / self.tau
        result -= self.log_normalizer
        return float(result[0]) if scalar else result

    def pdf(self, x):
        return np.exp(self.logpdf(x))

    def parameters(self):
        return {"centers": self.centers.tolist(), "radii": self.radii.tolist(),
                "lambda_dual": self.lambda_dual, "s": self.s.tolist(),
                "tau": self.tau, "mode": self.mode,
                "log_normalizer": self.log_normalizer,
                "mean": None if self.mean is None else self.mean.tolist(),
                "covariance": None if self.covariance is None else self.covariance.tolist(),
                "diagnostics": self.diagnostics}


def _small_tau_log_mean(values, tau, *, axis=None):
    """Log of the power mean, stable near tau=0 without exponentiating its offset."""
    scaled = tau * values
    count = scaled.size if axis is None else scaled.shape[axis]
    regular = logsumexp(scaled, axis=axis) - np.log(count)
    near_zero = np.max(np.abs(scaled), axis=axis) < 0.1
    # expm1/log1p avoids cancellation of two nearly equal logarithms.
    with np.errstate(divide="ignore", invalid="ignore"):
        precise = np.log1p(np.mean(np.expm1(np.clip(scaled, -.1, .1)), axis=axis))
    return np.where(near_zero, precise, regular) / tau


def _moment_origin(centers, radii, lam):
    """Center large translated moments; retain the normal-scale historical route."""
    origin = np.mean(centers, axis=0)
    characteristic = np.ptp(centers, axis=0) + np.max(radii) + 1 / lam
    return origin if np.any(np.abs(origin) > 64 * characteristic) else None


def _covariance_from_fields(val, n, d, origin=None):
    mean = val[n+2:n+2+d] / val[0]
    covariance = val[n+2+d:].reshape(d, d) / val[0] - np.outer(mean, mean)
    covariance = (covariance + covariance.T) / 2
    _require_positive_covariance(covariance)
    return mean if origin is None else origin + mean, covariance


def _require_positive_covariance(covariance):
    """Reject nonrepresentable or nonpositive moments; never clip eigenvalues."""
    if not np.isfinite(covariance).all() or np.linalg.eigvalsh(covariance)[0] <= 0:
        raise ArithmeticError("Fitted covariance is not positive definite.")


def _gradient_gate_size(physical, epsilon):
    """Retain paper gates on their calibrated scales; guard small-unit problems."""
    physical = np.asarray(physical, dtype=float)
    residual = float(np.max(np.abs(physical)))
    # The old absolute lambda derivative tolerance can accept a large relative
    # radius error for small epsilon. The paper's seven calibrated epsilon
    # values all exceed 0.2; their established numerical gate is unchanged.
    if epsilon < 0.1:
        residual = max(residual, abs(float(physical[0])) / epsilon)
    return residual


def integrate_fields(centers, radii, lam, s, tau, mode, settings, *, check=False,
                     moments=False, moment_origin=None):
    """Integrate mass/derivatives; change both nodes and tolerances for checks."""
    n, d = centers.shape
    offset = np.log(n) / tau if mode == "minus" else 0.0
    peak = float(np.max(s))
    shift = peak + (np.log(n) / tau if tau < 1 and mode == "plus" else 0.0)

    def integrand(points):
        points = np.asarray(points).reshape(-1, d)
        phi = np.maximum(np.linalg.norm(points[:, None] - centers[None], axis=2) - radii, 0)
        a = s - lam * phi
        if tau < 1:
            h = np.exp(_small_tau_log_mean(a - peak, tau, axis=1))
        else:
            h = np.exp(logsumexp(tau * a, axis=1) / tau - offset - shift)
        sm = softmax(tau * a, axis=1)
        fields = [h[:, None], (-h * np.sum(sm * phi, axis=1))[:, None], h[:, None] * sm]
        if moments:
            relative = points if moment_origin is None else points - moment_origin
            fields.extend([h[:, None] * relative,
                           h[:, None] * (relative[:, :, None] * relative[:, None, :]).reshape(-1, d*d)])
        return np.concatenate(fields, axis=1)

    tolerance = settings.check_rtol if check else settings.fit_rtol
    if d == 1 and check and settings.check_1d == "panels_refined":
        from .wasserstein_panels import integrate_smooth_1d
        total, shift = integrate_smooth_1d(centers,radii,lam,s,tau,mode,36,moments,moment_origin=moment_origin)
        finer, _ = integrate_smooth_1d(centers,radii,lam,s,tau,mode,48,moments,moment_origin=moment_origin)
        error = float(np.max(np.abs(total-finer)))
        if error/max(finer[0],1e-300)>settings.check_rtol:
            raise ArithmeticError("Refined panel quadrature did not stabilize.")
        return finer,error,0.,shift
    if d == 1:
        cuts = np.unique(np.r_[centers[:, 0], centers[:, 0] - radii, centers[:, 0] + radii])
        if check and settings.integration_1d=="panels":
            from .wasserstein_panels import critical_points
            cuts=np.unique(np.r_[cuts,critical_points(centers,radii,lam,s)])
        # Wide intervals between isolated anchors/plateaux can hide narrow
        # endpoint peaks from adaptive rules. Split off their decay layers.
        if np.ptp(cuts) * lam > 20:
            layers = np.array([-38., -8., -1., 0., 1., 8., 38.]) / lam
            cuts = np.unique((cuts[:, None] + layers).ravel())
        bounds = np.r_[-np.inf, cuts, np.inf]
        total = None
        error = 0.0
        for a, b in zip(bounds[:-1], bounds[1:]):
            val, err, info = quad_vec(lambda x: integrand([[x]])[0], a, b,
                                     epsabs=tolerance * 0.01, epsrel=tolerance,
                                     quadrature="gk15" if check else "gk21",
                                     limit=settings.max_subdivisions, full_output=True)
            if not info.success:
                raise ArithmeticError(f"1D quadrature failed: {info.message}")
            total = val if total is None else total + val
            error += err
        tail = 0.0
    elif d == 2:
        # Outside this box, every kernel is outside its plateau. A union
        # bound by complete radial tails controls the omitted mass.
        margin = float(np.max(radii) + 38.0 / lam)
        lo, hi = centers.min(axis=0) - margin, centers.max(axis=0) + margin
        # A single kernel gives a positive mass lower bound. Absolute error
        # budgets scale with that bound, so they remain meaningful across units.
        kernel_mass = np.pi*radii**2 + 2*np.pi*radii/lam + 2*np.pi/lam**2
        if tau < 1:
            # Either a single kernel (with the scaled power-mean factor)
            # or the geometric-mean lower envelope gives a mass floor.
            # The latter remains useful when log(N)/tau is very large.
            single = np.max(np.log(kernel_mass) + s - peak) - np.log(n) / tau
            distance = np.mean(np.linalg.norm(centers - centers[0], axis=1))
            geometric = (np.log(2 * np.pi) - 2 * np.log(lam)
                         + np.mean(s) - peak - lam * distance)
            mass_lower = float(np.exp(max(single, geometric)))
        else:
            mass_lower = float(np.max(np.exp(s-shift)*kernel_mass)*np.exp(-offset))
        scales = np.r_[1., np.full(n+1,.125), np.full(d+d*d,.01)] if moments else np.r_[1.,np.full(n+1,.125)]
        result = cubature(lambda x: integrand(x)*scales, lo, hi, rtol=tolerance,
                          atol=tolerance*mass_lower, rule="gk15" if check else "gk21",
                          max_subdivisions=settings.max_subdivisions)
        if result.status != "converged":
            raise ArithmeticError(f"2D cubature failed after {result.subdivisions} subdivisions; scaled values={result.estimate}; scaled errors={result.error}")
        total, error = result.estimate/scales, float(result.error[0])
        if tau < 1:
            # For tau<1, the scaled P6 and P4 are power means bounded
            # by the arithmetic mean (not the unscaled sum of kernels).
            tail_weights = np.exp(s - peak + lam * (radii - margin)) / n
        else:
            tail_weights = np.exp(s - shift + lam * radii - lam * margin)
        tail = float(np.sum(tail_weights) * 2 * np.pi * (margin / lam + 1 / lam**2))
    else:
        raise ValueError("Adaptive smooth integration supports dimensions 1 and 2 only.")
    if not np.isfinite(total).all() or total[0] <= 0:
        raise ArithmeticError("Invalid integral.")
    return total, error, tail, shift


def fit_smooth(stage, method, settings=SmoothSettings()):
    """Solve a finite-tau program and normalize using independent quadrature."""
    if method not in ("upper", "lower"):
        raise ValueError("Method must be upper or lower.")
    if not np.isfinite(settings.tau):
        raise ValueError("Use fit_stage for the exact maximum-kernel program.")
    centers, epsilon = stage.residuals, stage.epsilon
    radii = stage.kernel_radii(method)
    mode = "minus" if method == "upper" else "plus"
    n, d = centers.shape
    if settings.tau == 1 or n == 1:
        from .wasserstein_tau1 import solve_tau1

        density = solve_tau1(centers, epsilon, radii, mode)
        # For a single anchor, both power means and the maximum are identical
        # for every tau. The exact analytic optimum avoids spurious gradient
        # acceptance at extreme scales.
        density.tau = settings.tau
        if n == 1:
            density.diagnostics.update(
                scope="single-anchor analytic optimum for all tau, not statistical coverage",
                objective_gap_estimate=0.0,
            )
        return density
    if settings.tau < np.finfo(float).eps:
        raise ArithmeticError("Multi-anchor finite tau below machine precision is unsupported.")
    if d not in (1, 2):
        raise NotImplementedError("Finite smooth integration (tau != 1) supports dimensions 1 and 2.")
    if d == 2 and settings.integration_2d == "independent_recovery":
        from .wasserstein_recovery2d import fit_recovery
        return fit_recovery(stage, method, settings, checkpoint_path=settings.checkpoint_path,
                            resume=settings.resume_checkpoint)
    if d == 2 and settings.integration_2d == "independent_newton":
        from .wasserstein_newton2d import fit_newton
        return fit_newton(stage, method, settings)

    # The default adaptive Cartesian backend optimizes entirely in translated,
    # epsilon-scaled coordinates, including its moment calculation. The paper's
    # separate recovery backend retains its established solver and acceptance.
    # Start from the tau=1 analytic lambda rather than the spread of centers;
    # separated peaks do not force lambda toward zero.
    from .wasserstein_tau1 import _lower_lambda

    started = perf_counter()
    origin = centers.mean(axis=0)
    c = (centers - origin) / epsilon
    r = radii / epsilon
    scale = float(d if method == "upper" else _lower_lambda(1., r, d))
    if not np.isfinite([scale]).all() or scale <= 0:
        raise ArithmeticError("Unrepresentable scaled multiplier.")
    # The +/- distinction is solely an additive constant in the objective.
    # Remove the potentially huge constant for very small tau before fitting.
    mode_fit = "minus" if settings.tau < 1 else mode
    adjustment = np.log(n) / settings.tau if mode != mode_fit else 0.0
    log_jacobian = d * np.log(epsilon)
    theta = np.r_[1.0, np.zeros(n-1)]
    history = []
    controls = replace(settings, fit_rtol=min(settings.fit_rtol, settings.check_rtol, 1e-7))

    def evaluate(theta, *, check=False, moments=False, order=None):
        lam, t = float(scale*theta[0]), np.r_[0.0, theta[1:]]
        if order is not None and not check:
            from .wasserstein_panels import integrate_smooth_1d

            val, shift = integrate_smooth_1d(c, r, lam, t, settings.tau, mode_fit, order, moments)
            err = tail = 0.0
        else:
            val, err, tail, shift = integrate_fields(
                c, r, lam, t, settings.tau, mode_fit, controls, check=check, moments=moments
            )
        log_z = float(np.log(val[0]) + shift)
        gradient = np.r_[1.0 + val[1] / val[0], val[3:n+2] / val[0] - 1/n]
        scaled_gradient = gradient * np.r_[scale, np.ones(n-1)]
        objective = float(lam - np.mean(t) + log_z)
        return objective, scaled_gradient, gradient, log_z, val, err, tail

    # A rigorous single-kernel lower bound for the objective gives a positive
    # lower endpoint for lambda over the initial sublevel set. It is not an
    # artificial upper bound or a finite expansion schedule.
    from scipy.special import gammaln
    floor_constant = (np.log(2.) + d/2*np.log(np.pi) - gammaln(d/2) + gammaln(d)
                      - (np.log(n)/settings.tau if mode_fit == "minus" else 0.0))
    f_initial = evaluate(theta)[0]
    # F >= lambda - d log(lambda) + constant, since max(t)>=mean(t).
    log_lambda_floor = (floor_constant - f_initial) / d - 1.
    min_theta = max(np.exp(log_lambda_floor) / scale, np.finfo(float).tiny)
    min_theta = min(min_theta, .5)
    for order in (12, 24, 40, 64):
        fit_order = max(settings.panel_order, order) if d == 1 and settings.integration_1d == "panels" else None

        def objective(theta):
            f, scaled, gradient, _, _, _, _ = evaluate(theta, order=fit_order)
            history.append({"objective_scaled": f, "lambda_dual": float(theta[0]*scale/epsilon),
                            "gradient_inf_scaled": float(np.max(np.abs(gradient)))})
            return f, scaled

        result = minimize(
            objective, theta, method="L-BFGS-B", jac=True,
            bounds=[(min_theta, None)] + [(None, None)]*(n-1),
            options={"maxiter": settings.maxiter, "gtol": 1e-8, "ftol": 1e-13, "maxls": 35},
        )
        optimum = result.x
        lam, t = float(optimum[0]*scale), np.r_[0., optimum[1:]]
        final = evaluate(optimum, check=True, moments=True)
        other = evaluate(optimum, order=fit_order)
        _, scaled, gradient, log_z, val, err, tail = final
        mass_difference = float(abs(np.expm1(other[3]-log_z)))
        residual = float(max(np.max(np.abs(gradient)), np.max(np.abs(scaled)),
                             np.max(np.abs(other[2])), np.max(np.abs(other[1]))))
        if (result.success and residual <= settings.gradient_tolerance
                and mass_difference <= 1e-5 and tail/val[0] <= 1e-6):
            break
        theta = optimum
    else:
        raise ArithmeticError(
            f"Smooth fit rejected: {result.message}; scaled gradient={residual}; mass_delta={mass_difference}"
        )
    relative_mean, covariance = _covariance_from_fields(val, n, d)
    mean = origin + epsilon * relative_mean
    covariance *= epsilon**2
    _require_positive_covariance(covariance)
    lam_physical = lam / epsilon
    log_z_physical = log_z + log_jacobian
    diag = {"success": True, "message": str(result.message), "iterations": int(result.nit),
            "objective_normalized": float(-lam + np.mean(t) - log_z_physical - adjustment),
            "gradient_inf": float(np.max(np.abs(gradient * np.r_[epsilon, np.ones(n-1)]))),
            "scaled_gradient_inf": residual, "independent_mass_difference": mass_difference,
            "quadrature_error_relative": float(err / val[0]),
            "raw_log_mass": float(log_z_physical + adjustment), "raw_intercept": t.tolist(),
            "raw_objective": float(-lam+np.mean(t)),
            "tail_mass_bound": float(tail / val[0]), "seconds": perf_counter() - started,
            "quadrature_order": fit_order, "history": history,
            "integration_1d": settings.integration_1d, "integration_2d": "cartesian",
            "lambda_coordinate": "epsilon-scaled, analytic initialization",
            "global_optimality_certified": False}
    return SmoothDensity(centers.copy(), radii, lam_physical, t - log_z_physical,
                         settings.tau, mode, adjustment, diag, mean, covariance)


def fit_stage(stage, method, settings=SmoothSettings()):
    """Algorithm 1 numerical dispatch for an immutable residual-coordinate stage.

    The analytic tau=1 path supports arbitrary state dimensions, numerical
    smooth optimization supports 1D/2D, and the unsmoothed maximum-envelope
    path supports 1D/2D. Unsupported cases fail explicitly.
    """
    if method not in ("upper", "lower"):
        raise ValueError("Method must be upper or lower.")
    if np.isinf(settings.tau):
        from .wasserstein_exact import fit_exact

        return fit_exact(stage, method, settings)
    return fit_smooth(stage, method, settings)
