"""Precision-refined P4/P6 solver with early full gates and durable parameters.

The convex objective, kernels and final numerical gates are unchanged.
Checkpoints are unaccepted candidates, never published predictive models.
"""

import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize

from .wasserstein_newton2d import _LocalTensorRule, _armijo_step, _positive_curvature
from .wasserstein_smooth import (
    SmoothDensity, SmoothSettings, integrate_fields, _moment_origin,
    _covariance_from_fields, _gradient_gate_size,
)

SOLVER_VERSION = "precision_resume_earlygate_v3"
PRECISIONS = (2e-7, 2e-9, 2e-11)


def problem_identity(stage, method, settings):
    payload = dict(
        centers=stage.residuals.tolist(),
        epsilon=stage.epsilon,
        radii=stage.kernel_radii(method).tolist(),
        method=method,
        tau=settings.tau,
        gradient_tolerance=settings.gradient_tolerance,
        max_subdivisions=settings.max_subdivisions,
        solver=SOLVER_VERSION,
        precisions=PRECISIONS,
    )
    # Small-radius fits now initialize theta in a different lambda coordinate.
    # A checkpoint from the old coordinate cannot be reused as a candidate.
    # Leave the identity of the calibrated paper-scale problems unchanged.
    if stage.epsilon < 0.1:
        payload["lambda_coordinate"] = "analytic_small_radius_v1"
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_checkpoint(path, identity, size):
    state = json.loads(Path(path).read_text(encoding="utf-8"))
    if state.get("problem_identity") != identity:
        raise ValueError("Checkpoint problem identity mismatch")
    theta = np.asarray(state["theta"], float)
    if theta.shape != (size,) or not np.isfinite(theta).all() or theta[0] <= 0:
        raise ValueError("Invalid checkpoint parameters")
    if state.get("precision_level") not in range(len(PRECISIONS)):
        raise ValueError("Invalid checkpoint precision")
    return state


def fit_recovery(
    stage,
    method,
    settings=SmoothSettings(),
    *,
    checkpoint_path=None,
    resume=True,
    checkpoint_callback=None,
):
    started = time.perf_counter()
    centers = stage.residuals
    n, d = centers.shape
    if d != 2:
        raise ValueError("Recovery solver requires dimension two")
    radii = stage.kernel_radii(method)
    mode = "minus" if method == "upper" else "plus"
    mode_fit = "minus" if settings.tau < 1 else mode
    adjustment = np.log(n)/settings.tau if mode_fit != mode else 0.
    scale = float(d / (stage.epsilon + np.mean(radii)))
    if stage.epsilon < 0.1:
        from .wasserstein_tau1 import _lower_lambda
        scale = float(d / stage.epsilon if method == "upper" else
                      _lower_lambda(stage.epsilon, radii, d))
    identity = problem_identity(stage, method, settings)
    path = None if checkpoint_path is None else Path(checkpoint_path)
    theta = np.r_[1.0, np.zeros(n - 1)]
    level = 0
    warm_done = False
    history, meshes, searches, gate_history = [], [], [], []
    restored = False
    previous_checkpoints = 0
    checkpoint_count = 0
    if path is not None and path.exists():
        if not resume:
            raise ValueError("Checkpoint already exists; resume or choose a fresh path")
        state = load_checkpoint(path, identity, n)
        theta = np.array(state["theta"], float)
        level = state["precision_level"]
        warm_done = state["warm_done"]
        previous_checkpoints = state["checkpoint_count"]
        restored = True

    def save(phase, x):
        nonlocal checkpoint_count
        checkpoint_count += 1
        state = dict(
            problem_identity=identity,
            solver_version=SOLVER_VERSION,
            theta=np.asarray(x).tolist(),
            precision_level=level,
            warm_done=warm_done,
            phase=phase,
            checkpoint_count=previous_checkpoints + checkpoint_count,
            elapsed_this_attempt=time.perf_counter() - started,
            candidate_only=True,
            mathematical_model_accepted=False,
        )
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".writing")
            with temporary.open("w", encoding="utf-8", newline="\n") as f:
                json.dump(state, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, path)
        if checkpoint_callback is not None:
            checkpoint_callback(state)

    def independent(x, *, moments=False, other=False):
        precision = min(PRECISIONS[level], settings.fit_rtol, settings.check_rtol)
        controls = SmoothSettings(
            tau=settings.tau,
            fit_rtol=precision,
            check_rtol=precision,
            max_subdivisions=settings.max_subdivisions * 4**level,
            gradient_tolerance=settings.gradient_tolerance,
        )
        lam = float(scale * x[0])
        intercepts = np.r_[0.0, x[1:]]
        origin = _moment_origin(centers, radii, lam) if moments else None
        val, error, tail, shift = integrate_fields(
            centers,
            radii,
            lam,
            intercepts,
            settings.tau,
            mode_fit,
            controls,
            check=not other,
            moments=moments,
            moment_origin=origin,
        )
        logz = float(np.log(val[0]) + shift)
        physical = np.r_[stage.epsilon + val[1] / val[0], val[3 : n + 2] / val[0] - 1 / n]
        return dict(
            values=val,
            moment_origin=origin,
            error=error,
            tail=tail,
            logz=logz,
            objective=float(lam * stage.epsilon - intercepts.mean() + logz),
            physical_gradient=physical,
            gradient=physical * np.r_[scale, np.ones(n - 1)],
        )

    def mesh(x, order):
        try:
            rule = _LocalTensorRule(
                centers, radii, float(scale * x[0]), settings.tau, mode_fit, scale, order
            )
        except ArithmeticError as exc:
            if "node budget" not in str(exc):
                raise
            meshes.append(dict(order=None, nodes=0, reason=str(exc)))
            return None
        meshes.append(
            dict(order=rule.order, nodes=len(rule.points), lambda_reference=rule.reference_lambda)
        )
        return rule

    def curvature(rule, x):
        if rule is None:
            return np.diag(np.r_[float(d), np.full(n - 1, 1 / n)])
        return _positive_curvature(rule.evaluate(x, stage.epsilon, True)[2])

    def gate(x):
        final = independent(x, moments=True)
        other = independent(x, other=True)
        val = final["values"]
        residual = _gradient_gate_size(final["physical_gradient"], stage.epsilon)
        other_residual = _gradient_gate_size(other["physical_gradient"], stage.epsilon)
        mass = float(abs(np.expm1(other["logz"] - final["logz"])))
        tail = float(final["tail"] / val[0])
        intercepts = np.r_[0.0, x[1:]] - final["logz"]
        peak = float(max(intercepts) + (np.log(n) / settings.tau if mode_fit == "plus" else 0.0))
        accepted = (
            max(residual, other_residual) <= settings.gradient_tolerance
            and mass <= 1e-5
            and tail <= 1e-6
            and peak < np.log(1e20)
        )
        gate_history.append(
            dict(
                precision_level=level,
                gradient_inf=residual,
                other_rule_gradient_inf=other_residual,
                mass_difference=mass,
                tail_mass_bound=tail,
                log_peak_bound=peak,
                accepted=bool(accepted),
            )
        )
        return accepted, final, other, mass, tail

    save("resume" if restored else "initialized", theta)
    rule = None
    if not warm_done:
        rule = mesh(theta, 8)
        if rule is not None:
            warm = minimize(
                lambda x: rule.evaluate(x, stage.epsilon),
                theta,
                jac=True,
                method="L-BFGS-B",
                bounds=[(1e-12, None)] + [(None, None)] * (n - 1),
                callback=lambda x: save("warm_iteration", x),
                options=dict(maxiter=min(settings.maxiter, 80), gtol=1e-4, ftol=1e-10, maxls=35),
            )
            theta = warm.x.copy()
        warm_done = True
        save("warm_complete", theta)
    current = independent(theta)
    B = None
    accepted_result = None
    for iteration in range(settings.maxiter):
        residual = _gradient_gate_size(current["physical_gradient"], stage.epsilon)
        history.append(
            dict(
                iteration=iteration,
                lambda_dual=float(scale * theta[0]),
                gradient_inf=residual,
                objective=current["objective"],
                precision_level=level,
            )
        )
        if residual <= settings.gradient_tolerance:
            passed, final, other, mass, tail = gate(theta)
            save("full_gate_passed" if passed else "full_gate_rejected", theta)
            if passed:
                accepted_result = final, other, mass, tail
                break
            if level < len(PRECISIONS) - 1:
                level += 1
                save("gate_precision_refinement", theta)
                current = independent(theta)
                B = None
                continue
            current = final
        # Full original gates take priority over optional extra precision.
        # Only unresolved near-convergence cases need a more accurate integral.
        if residual <= 2e-4 and level == 0:
            level = 1
            save("precision_refinement", theta)
            current = independent(theta)
            B = None
            continue
        if B is None:
            rule = mesh(theta, 16)
            B = curvature(rule, theta)
        if rule is not None and not 2 / 3 <= scale * theta[0] / rule.reference_lambda <= 1.5:
            rule = mesh(theta, 16)
            B = curvature(rule, theta)
        direction = np.linalg.solve(B, -current["gradient"])
        trial, checked, alpha, trials = _armijo_step(
            theta, current["objective"], current["gradient"], direction, independent
        )
        searches.append(dict(iteration=iteration, precision_level=level, trials=trials))
        if trial is None:
            save("line_search_stalled", theta)
            if level < len(PRECISIONS) - 1:
                level += 1
                save("stall_precision_refinement", theta)
                current = independent(theta)
                B = None
                continue
            raise ArithmeticError(
                f"Recovery line search stalled; checkpoint={path}; history={history}"
            )
        step = trial - theta
        y = checked["gradient"] - current["gradient"]
        sy = float(step @ y)
        Bs = B @ step
        sBs = float(step @ Bs)
        if sy > 1e-10 * np.linalg.norm(step) * np.linalg.norm(y) and sBs > 0:
            B = _positive_curvature(B - np.outer(Bs, Bs) / sBs + np.outer(y, y) / sy)
        theta, current = trial, checked
        save("accepted_iteration", theta)
    if accepted_result is None:
        raise ArithmeticError(
            f"Recovery iterations exhausted; checkpoint={path}; history={history}"
        )
    final, other, mass, tail = accepted_result
    val = final["values"]
    mean, covariance = _covariance_from_fields(val, n, d, final["moment_origin"])
    diag = dict(
        success=True,
        solver_version=SOLVER_VERSION,
        iterations=len(history),
        gradient_inf=_gradient_gate_size(final["physical_gradient"], stage.epsilon),
        other_rule_gradient_inf=_gradient_gate_size(other["physical_gradient"], stage.epsilon),
        independent_mass_difference=mass,
        tail_mass_bound=tail,
        quadrature_error_relative=float(final["error"] / val[0]),
        raw_log_mass=final["logz"] + adjustment,
        objective_normalized=-final["objective"] - adjustment,
        seconds=time.perf_counter() - started,
        history=history,
        mesh_history=meshes,
        line_search_history=searches,
        full_gate_history=gate_history,
        final_precision=PRECISIONS[level],
        resumed=restored,
        checkpoint_count=previous_checkpoints + checkpoint_count,
        previous_checkpoints=previous_checkpoints,
        problem_identity=identity,
        initial_lambda=scale,
        artificial_lambda_upper_bound=None,
        integration_2d="independent_recovery",
        global_optimality_certified=False,
        early_acceptance="all original independent gates; no tighter internal residual required",
    )
    save("completed_candidate", theta)
    return SmoothDensity(
        centers.copy(),
        radii,
        float(scale * theta[0]),
        np.r_[0.0, theta[1:]] - final["logz"],
        settings.tau,
        mode,
        adjustment,
        diag,
        mean,
        covariance,
    )
