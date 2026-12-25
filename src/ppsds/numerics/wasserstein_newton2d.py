"""Radius-scaled 2D optimization with refreshed quadrature and Armijo checks.

A local tensor rule supplies warm starts/curvature only. Independent adaptive
objectives and gradients decide steps; two adaptive rules decide acceptance.
"""

import time
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp, softmax
from scipy.optimize import minimize
from .wasserstein_smooth import (
    SmoothDensity, SmoothSettings, integrate_fields, _small_tau_log_mean,
    _moment_origin, _covariance_from_fields, _gradient_gate_size,
)

SOLVER_VERSION = "radius_scaled_armijo_v4"


class _LocalTensorRule:
    """Bound memory while resolving narrow kernels next to isolated anchors."""

    def __init__(
        self, centers, radii, reference_lambda, tau, mode, scale, order=12, max_nodes=2000000
    ):
        self.centers, self.radii = centers, radii
        self.reference_lambda, self.tau, self.scale = reference_lambda, tau, scale
        self.offset = np.log(len(centers)) / tau if mode == "minus" else 0.0
        cuts_by_axis = []
        for axis in range(2):
            c = centers[:, axis]
            cuts = np.unique(
                np.r_[
                    c - radii,
                    c,
                    c + radii,
                    (
                        c[:, None]
                        + np.array([-0.5, 0.5, -2.0, 2.0, -6.0, 6.0, -12.0, 12.0, -24.0, 24.0])[
                            None, :
                        ]
                        / reference_lambda
                    ).ravel(),
                ]
            )
            tails = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 38.0]) / reference_lambda
            cuts_by_axis.append(np.unique(np.r_[cuts[0] - tails, cuts, cuts[-1] + tails]))
        intervals = np.prod([len(c) - 1 for c in cuts_by_axis])
        order = min(order, int(np.sqrt(max_nodes / intervals)))
        if order < 8:
            raise ArithmeticError("Local curvature quadrature exceeds its explicit node budget")
        self.order = order
        axes = []
        weights = []
        roots, base = leggauss(order)
        for cuts in cuts_by_axis:
            widths = np.diff(cuts) / 2
            axes.append(((cuts[:-1] + cuts[1:])[:, None] / 2 + widths[:, None] * roots).ravel())
            weights.append((widths[:, None] * base).ravel())
        grids = np.meshgrid(*axes, indexing="ij")
        self.points = np.stack([x.ravel() for x in grids], axis=1)
        wg = np.meshgrid(*weights, indexing="ij")
        self.logw = np.log(wg[0].ravel()) + np.log(wg[1].ravel())
        self.phi = None
        if len(self.points) * len(centers) <= 12000000:
            self.phi = np.maximum(
                np.linalg.norm(self.points[:, None] - centers[None], axis=2) - radii, 0.0
            )

    def evaluate(self, theta, epsilon, hessian=False):
        lam = self.scale * theta[0]
        t = np.r_[0.0, theta[1:]]
        n = len(t)
        peak = -np.inf
        mass = 0.0
        first_moment = np.zeros(n)
        second = np.zeros((n, n))
        kernel_second = np.zeros((n, n))
        for start in range(0, len(self.points), 4096):
            stop = start + 4096
            phi = (
                self.phi[start:stop]
                if self.phi is not None
                else np.maximum(
                    np.linalg.norm(self.points[start:stop, None] - self.centers[None], axis=2)
                    - self.radii,
                    0.0,
                )
            )
            a = t - lam * phi
            sm = softmax(self.tau * a, axis=1)
            if self.tau < 1:
                adjustment = np.log(n)/self.tau - self.offset
                logq = _small_tau_log_mean(a, self.tau, axis=1) + adjustment + self.logw[start:stop]
            else:
                logq = logsumexp(self.tau * a, axis=1) / self.tau - self.offset + self.logw[start:stop]
            new_peak = max(peak, float(np.max(logq)))
            factor = np.exp(peak - new_peak)
            mass *= factor
            first_moment *= factor
            second *= factor
            kernel_second *= factor
            peak = new_peak
            weight = np.exp(logq - peak)
            f = np.column_stack([-self.scale * np.sum(sm * phi, axis=1), sm[:, 1:]])
            mass += weight.sum()
            first_moment += weight @ f
            if hessian:
                second += f.T @ (weight[:, None] * f)
                kernel_second[0, 0] += self.scale**2 * np.sum(weight * np.sum(sm * phi**2, axis=1))
                cross = -self.scale * np.sum(weight[:, None] * sm[:, 1:] * phi[:, 1:], axis=0)
                kernel_second[0, 1:] += cross
                kernel_second[1:, 0] += cross
                kernel_second[1:, 1:] += np.diag(weight @ sm[:, 1:])
        if not mass > 0 or not np.isfinite(mass):
            raise ArithmeticError("Invalid local quadrature mass")
        avg = first_moment / mass
        logz = float(np.log(mass) + peak)
        gradient = avg + np.r_[epsilon * self.scale, np.full(n - 1, -1 / n)]
        objective = float(lam * epsilon - t.mean() + logz)
        if not hessian:
            return objective, gradient
        H = self.tau * kernel_second / mass - (self.tau - 1) * second / mass - np.outer(avg, avg)
        return objective, gradient, (H + H.T) / 2


def _armijo_step(theta, value, gradient, direction, evaluate, max_backtracks=20):
    """Objective descent may be accepted even when gradient infinity-norm rises."""
    slope = float(gradient @ direction)
    if not np.isfinite(slope) or slope >= 0:
        raise ArithmeticError("Non-descent search direction")
    alpha = min(1.0, 0.99 * theta[0] / (-direction[0])) if direction[0] < 0 else 1.0
    trials = []
    for _ in range(max_backtracks):
        candidate = theta + alpha * direction
        try:
            if candidate[0] <= 0 or not np.isfinite(candidate).all():
                raise ArithmeticError("Nonpositive lambda trial")
            checked = evaluate(candidate)
            accepted = checked["objective"] <= value + 1e-4 * alpha * slope
            trials.append(
                {
                    "alpha": float(alpha),
                    "objective": checked["objective"],
                    "accepted": bool(accepted),
                }
            )
            if accepted:
                return candidate, checked, float(alpha), trials
        except ArithmeticError as exc:
            trials.append({"alpha": float(alpha), "error": str(exc), "accepted": False})
        alpha /= 2
    return None, None, None, trials


def _positive_curvature(H):
    H = (H + H.T) / 2
    values, vectors = np.linalg.eigh(H)
    floor = max(1e-8, float(np.max(values)) * 1e-8)
    return (vectors * np.maximum(values, floor)) @ vectors.T


def fit_newton(stage, method, settings=SmoothSettings()):
    started = time.perf_counter()
    centers = stage.residuals
    n, d = centers.shape
    if d != 2:
        raise ValueError("This solver requires two dimensions")
    radii = stage.kernel_radii(method)
    mode = "minus" if method == "upper" else "plus"
    mode_fit = "minus" if settings.tau < 1 else mode
    adjustment = np.log(n)/settings.tau if mode_fit != mode else 0.
    # An affine change of lambda preserves convexity and avoids unit imbalance.
    scale = float(d / (stage.epsilon + np.mean(radii)))
    if stage.epsilon < 0.1:
        from .wasserstein_tau1 import _lower_lambda
        scale = float(d / stage.epsilon if method == "upper" else
                      _lower_lambda(stage.epsilon, radii, d))
    theta = np.r_[1.0, np.zeros(n - 1)]
    check = SmoothSettings(
        tau=settings.tau,
        fit_rtol=min(settings.fit_rtol, 2e-7),
        check_rtol=min(settings.check_rtol, 2e-7),
        max_subdivisions=settings.max_subdivisions,
        gradient_tolerance=settings.gradient_tolerance,
    )
    history = []
    meshes = []
    line_search = []
    warm_history = []

    def independent(x, moments=False, other_rule=False):
        lam = float(scale * x[0])
        t = np.r_[0.0, x[1:]]
        origin = _moment_origin(centers, radii, lam) if moments else None
        val, err, tail, shift = integrate_fields(
            centers, radii, lam, t, settings.tau, mode_fit, check, check=not other_rule,
            moments=moments, moment_origin=origin
        )
        logz = float(np.log(val[0]) + shift)
        physical = np.r_[stage.epsilon + val[1] / val[0], val[3 : n + 2] / val[0] - 1 / n]
        return {
            "values": val,
            "moment_origin": origin,
            "error": err,
            "tail": tail,
            "logz": logz,
            "objective": float(lam * stage.epsilon - t.mean() + logz),
            "physical_gradient": physical,
            "gradient": physical * np.r_[scale, np.ones(n - 1)],
        }

    def mesh(x, order=12):
        try:
            rule = _LocalTensorRule(
                centers, radii, float(scale * x[0]), settings.tau, mode_fit, scale, order
            )
        except ArithmeticError as exc:
            if "node budget" not in str(exc):
                raise
            meshes.append(
                {
                    "lambda_reference": float(scale * x[0]),
                    "order": None,
                    "nodes": 0,
                    "fallback": "independent_gradient_secant",
                    "reason": str(exc),
                }
            )
            return None
        meshes.append(
            {
                "lambda_reference": rule.reference_lambda,
                "order": rule.order,
                "nodes": len(rule.points),
            }
        )
        return rule

    def curvature(rule, x):
        if rule is None:
            return np.diag(np.r_[float(d), np.full(n - 1, 1 / n)])
        return _positive_curvature(rule.evaluate(x, stage.epsilon, True)[2])

    # No artificial upper bound on lambda; the mesh is an optional accelerator.
    rule = mesh(theta, 8)
    warm_success = False
    if rule is not None:
        warm = minimize(
            lambda x: rule.evaluate(x, stage.epsilon),
            theta,
            jac=True,
            method="L-BFGS-B",
            bounds=[(1e-12, None)] + [(None, None)] * (n - 1),
            options={
                "maxiter": min(settings.maxiter, 80),
                "gtol": 1e-4,
                "ftol": 1e-10,
                "maxls": 35,
            },
        )
        theta = warm.x.copy()
        warm_success = bool(warm.success)
        warm_history.append(
            {
                "round": 0,
                "lambda_dual": float(scale * theta[0]),
                "success": warm_success,
                "message": str(warm.message),
                "iterations": int(warm.nit),
            }
        )
    else:
        warm_history.append({"skipped": "grid budget; independent secant optimization"})
    current = independent(theta)
    rule = mesh(theta, 16)
    B = curvature(rule, theta)
    target = min(2e-5, settings.gradient_tolerance / 2)
    for iteration in range(min(settings.maxiter, 40)):
        res = _gradient_gate_size(current["physical_gradient"], stage.epsilon)
        scaled_res = float(np.max(np.abs(current["gradient"])))
        history.append(
            {
                "iteration": iteration,
                "lambda_dual": float(scale * theta[0]),
                "gradient_inf": res,
                "scaled_gradient_inf": scaled_res,
                "objective": current["objective"],
            }
        )
        if max(res, scaled_res) <= target:
            break
        ratio = scale * theta[0] / rule.reference_lambda if rule is not None else 1.0
        if ratio < 2 / 3 or ratio > 1.5:
            rule = mesh(theta, 16)
            B = curvature(rule, theta)
        direction = np.linalg.solve(B, -current["gradient"])
        trial, checked, alpha, trials = _armijo_step(
            theta, current["objective"], current["gradient"], direction, independent
        )
        line_search.append({"iteration": iteration, "trials": trials})
        if trial is None:
            # A stale/preconditioned direction must not be the only way forward.
            rule = mesh(theta, 20)
            B = curvature(rule, theta)
            direction = np.linalg.solve(B, -current["gradient"])
            trial, checked, alpha, trials = _armijo_step(
                theta, current["objective"], current["gradient"], direction, independent
            )
            line_search.append({"iteration": iteration, "refreshed": True, "trials": trials})
        if trial is None:
            break
        step = trial - theta
        y = checked["gradient"] - current["gradient"]
        sy = float(step @ y)
        Bs = B @ step
        sBs = float(step @ Bs)
        if sy > 1e-10 * np.linalg.norm(step) * np.linalg.norm(y) and sBs > 0:
            B = _positive_curvature(B - np.outer(Bs, Bs) / sBs + np.outer(y, y) / sy)
        theta = trial
        current = checked
    residual = _gradient_gate_size(current["physical_gradient"], stage.epsilon)
    if residual > settings.gradient_tolerance:
        raise ArithmeticError(
            f"Adaptive 2D gradient rejected: {residual}; history={history}; meshes={meshes}; line_search={line_search[-2:]}"
        )
    final = independent(theta, moments=True)
    other = independent(theta, other_rule=True)
    val = final["values"]
    logz = final["logz"]
    lam = float(scale * theta[0])
    t = np.r_[0.0, theta[1:]]
    mass = float(abs(np.expm1(other["logz"] - logz)))
    residual = _gradient_gate_size(final["physical_gradient"], stage.epsilon)
    other_residual = _gradient_gate_size(other["physical_gradient"], stage.epsilon)
    tail = float(final["tail"] / val[0])
    if max(residual, other_residual) > settings.gradient_tolerance or mass > 1e-5 or tail > 1e-6:
        raise ArithmeticError(
            f"Adaptive 2D final check rejected: gradients={residual}/{other_residual}, mass={mass}, tail={tail}"
        )
    mean, cov = _covariance_from_fields(val, n, d, final["moment_origin"])
    fixed_objective = rule.evaluate(theta, stage.epsilon)[0] if rule is not None else None
    diag = {
        "success": True,
        "solver_version": SOLVER_VERSION,
        "message": "Radius-scaled warm start, refreshed curvature and independent Armijo steps",
        "iterations": len(history),
        "gradient_inf": residual,
        "other_rule_gradient_inf": other_residual,
        "independent_mass_difference": mass,
        "quadrature_error_relative": float(final["error"] / val[0]),
        "raw_log_mass": logz + adjustment,
        "raw_intercept": t.tolist(),
        "raw_objective": float(-lam * stage.epsilon + t.mean()),
        "objective_normalized": -final["objective"] - adjustment,
        "tail_mass_bound": tail,
        "seconds": time.perf_counter() - started,
        "history": history,
        "mesh_history": meshes,
        "line_search_history": line_search,
        "warm_start_history": warm_history,
        "initial_lambda": scale,
        "lambda_coordinate": "lambda/initial_radius_scale",
        "artificial_lambda_upper_bound": None,
        "quadrature_order": rule.order if rule is not None else None,
        "fit_nodes": len(rule.points) if rule is not None else 0,
        "integration_2d": "independent_gradient_newton",
        "global_optimality_certified": False,
        "warm_start_optimizer_success": warm_success,
        "warm_start_bound_expansions": 0,
        "warm_start_mass_difference": float(
            abs(np.expm1(fixed_objective - lam * stage.epsilon + t.mean() - logz))
        )
        if fixed_objective is not None
        else None,
    }
    return SmoothDensity(
        centers.copy(), radii, lam, t - logz, settings.tau, mode, adjustment, diag, mean, cov
    )
