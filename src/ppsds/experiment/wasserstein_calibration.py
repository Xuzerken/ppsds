"""Whole-trajectory reliability bootstrap and performance CV (separate modes)."""
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_CEILING
import hashlib
import json

import numpy as np

from ..numerics.wasserstein_certificate import CERTIFICATE_VERSION, score_certificate

DEFAULT_RADIUS_MODE = "performance_cv_5fold"
OOB_VALIDATION_VERSION = "drift_lipschitz_v2"
LEGACY_OOB_VALIDATION = "observed_legacy_v1"


def residual_statistics(residuals):
    means, covariances = [], []
    for k in range(residuals.shape[1]):
        r = residuals[:, k]
        raw = np.atleast_2d(np.cov(r, rowvar=False, ddof=1))
        cov = .95*raw + .05*np.diag(np.diag(raw))
        values, vectors = np.linalg.eigh(cov)
        floor = 1e-6*max(np.trace(cov)/len(cov), 1e-6)
        cov = (vectors*np.maximum(values, floor)) @ vectors.T
        means.append(r.mean(axis=0))
        covariances.append(cov)
    covariances = np.array(covariances)
    q = max(1e-6, float(np.median(np.sqrt(np.trace(covariances, axis1=1, axis2=2)))))
    return np.array(means), covariances, q


def calibrate(residuals, folds, candidates, fit_factory, *, physical_radius=False):
    """Factory receives training residuals and a physical parameter vector.

    Any failed candidate propagates to the caller. Audit/test arrays are not
    arguments, so they cannot participate in candidate selection here.
    """
    n, horizon, _ = residuals.shape
    records, selected = [], []
    for b, held_out in enumerate(folds):
        train = np.setdiff1d(np.arange(n), held_out)
        _, _, q = residual_statistics(residuals[train])
        scores = []
        all_values = []
        for candidate in candidates:
            parameter = np.atleast_1d(candidate).astype(float)
            if physical_radius:
                parameter *= q
            densities = fit_factory(residuals[train], parameter,
                                    f"fold{b}/candidate{len(scores)}")
            values = np.column_stack([p.logpdf(residuals[held_out, k])
                                      for k, p in enumerate(densities)])
            if not np.isfinite(values).all():
                raise ArithmeticError("Nonfinite held-out score.")
            scores.append(float(values.mean()))
            all_values.append(values.tolist())
        winner = next(i for i, score in enumerate(scores) if score >= max(scores)-1e-8)
        chosen = np.atleast_1d(candidates[winner]).astype(float)
        if physical_radius:
            chosen *= q
        selected.append(chosen)
        records.append({"fold": b, "train_ids": train.tolist(),
                        "validation_ids": held_out.tolist(), "q_train_only": q,
                        "candidate_scores": scores, "per_trajectory_stage_scores": all_values,
                        "selected_index": winner, "selected_parameter": chosen.tolist()})
    final = np.mean(selected, axis=0)
    densities = fit_factory(residuals, final, "full_refit")
    return densities, {"radius_mode": "performance_cv_5fold" if physical_radius else "parameter_cv_5fold",
                       "folds": records, "final_parameter": final.tolist(),
                       "aggregation": "arithmetic_mean_of_fold_selected_physical_parameters",
                       "coverage_guarantee": "none_established", "beta": None,
                       "beta_rel": None, "beta_coverage": None,
                       "C1": None, "C2": None}


@dataclass(frozen=True)
class BootstrapSettings:
    n_resamples: int = 100
    beta_rel: float = .05
    multipliers: tuple = (.025, .05, .1, .2, .4, .8, 1.6, 3.2, 6.4)
    decision_margin: float = 1e-6
    seed: int = 20261016
    max_empty_retries: int = 1000
    validation_mode: str = OOB_VALIDATION_VERSION

    def __post_init__(self):
        if self.validation_mode not in (OOB_VALIDATION_VERSION, LEGACY_OOB_VALIDATION):
            raise ValueError("Unknown OOB validation mode.")
        if (not isinstance(self.n_resamples, int) or self.n_resamples < 1
                or not 0 <= self.beta_rel < 1 or not np.isfinite(self.beta_rel)
                or not np.isfinite(self.decision_margin) or self.decision_margin <= 0
                or self.max_empty_retries < 1):
            raise ValueError("Invalid reliability bootstrap settings.")
        if (not self.multipliers or not np.isfinite(self.multipliers).all()
                or np.min(self.multipliers) <= 0):
            raise ValueError("Radius multipliers must be finite and positive.")


def reliability_threshold(B, beta_rel):
    """Use decimal input semantics, e.g. ceil(.95*100)=95 exactly."""
    if B < 1 or not 0 <= beta_rel < 1:
        raise ValueError("Invalid reliability target.")
    return int(((Decimal(1)-Decimal(str(beta_rel)))*B).to_integral_value(
        rounding=ROUND_CEILING))


def make_bootstrap_draws(N, settings, *, rng=None):
    """Reject only empty OOB sets, recording every rejected draw."""
    if N < 2:
        raise ValueError("OOB bootstrap needs at least two parent trajectories.")
    rng = np.random.default_rng(settings.seed) if rng is None else rng
    draws = []
    for b in range(settings.n_resamples):
        rejected = []
        for _ in range(settings.max_empty_retries):
            ids = np.asarray(rng.integers(0, N, size=N), dtype=int)
            counts = np.bincount(ids, minlength=N)
            oob = np.flatnonzero(counts == 0)
            if len(oob):
                draws.append({"indices": ids.tolist(), "counts": counts.tolist(),
                              "oob_ids": oob.tolist(), "rejected_empty": rejected})
                break
            rejected.append(ids.tolist())
        else:
            raise RuntimeError(f"Empty OOB retry limit reached for draw {b}.")
    return draws


def _hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _validate_draws(draws, N, B):
    if len(draws) != B:
        raise ValueError("Bootstrap table length does not match n_resamples.")
    for draw in draws:
        ids = np.asarray(draw["indices"])
        if ids.shape != (N,) or not np.issubdtype(ids.dtype, np.integer) or np.any((ids < 0) | (ids >= N)):
            raise ValueError("Each bootstrap row must have N valid integer positions.")
        counts = np.bincount(ids, minlength=N)
        oob = np.flatnonzero(counts == 0)
        if (not len(oob) or not np.array_equal(oob, draw["oob_ids"])
                or not np.array_equal(counts, draw["counts"])):
            raise ValueError("Invalid counts or OOB IDs in bootstrap table.")


def smallest_passing_radius(radii, indicators, beta_rel):
    """Examine all candidates; reliability need not be monotone in radius."""
    radii = np.asarray(radii, dtype=float)
    matrix = np.asarray(indicators, dtype=object)
    if matrix.ndim != 2 or matrix.shape[1] != len(radii) or matrix.shape[0] == 0:
        raise ValueError("Expected a complete B by candidate matrix.")
    if not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("Radii must be finite and positive.")
    if any(not isinstance(v, (bool, np.bool_)) for v in matrix.ravel()):
        raise ValueError("Incomplete or non-boolean reliability matrix.")
    counts = matrix.astype(bool).sum(axis=0)
    threshold = reliability_threshold(len(matrix), beta_rel)
    passed = np.flatnonzero(counts >= threshold)
    index = min(passed, key=lambda j: radii[j]) if len(passed) else None
    return {"threshold_count": threshold, "pass_counts": counts.tolist(),
            "pass_rates": (counts/len(matrix)).tolist(),
            "selected_index": None if index is None else int(index),
            "selected_epsilon": None if index is None else float(radii[index])}


def evaluate_score_certificate(fits, residuals, epsilon, N_slots,
                               certificate_R_mean, decision_margin=1e-6):
    """Evaluate one whole-horizon event, not separate per-stage events."""
    if len(fits) != residuals.shape[1] or len(residuals) == 0:
        raise ValueError("Expected nonempty trajectories and one density per stage.")
    certs = [score_certificate(p, epsilon, N_slots, certificate_R_mean) for p in fits]
    scores = np.column_stack([p.logpdf(residuals[:, k]) for k, p in enumerate(fits)])
    raw_scores = scores + np.array([p.log_normalizer for p in fits])[None, :]
    C = float(np.mean([c["C"] for c in certs]))
    S = float(scores.mean())
    raw_margin = float(raw_scores.mean() - np.mean([c["D_raw"] for c in certs]))
    normalized_margin = S-C
    if not np.isfinite(scores).all() or not np.isfinite([C, raw_margin]).all():
        raise ArithmeticError("Nonfinite score or certificate.")
    arithmetic_error = float(64*np.finfo(float).eps * max(
        1., np.max(np.abs(raw_scores)), abs(C), abs(S)))
    if arithmetic_error > decision_margin or abs(raw_margin-normalized_margin) > arithmetic_error:
        raise ArithmeticError("Margin arithmetic cannot resolve the decision tolerance.")
    return {"stage_certificates": certs, "per_trajectory_stage_scores": scores.tolist(),
            "S": S, "C": C, "margin": raw_margin,
            "normalized_margin": normalized_margin,
            "arithmetic_error_estimate": arithmetic_error,
            "decision_margin": decision_margin, "passed": bool(raw_margin >= decision_margin)}


def evaluate_reliability_event(fits, residuals, epsilon, N_slots,
                               certificate_R_mean, decision_margin=1e-6, *,
                               validation_mode=OOB_VALIDATION_VERSION):
    """Compare drift-stressed held-out scores with the physical certificate.

    For the current constant envelope, R=certificate_R_mean bounds every
    allowed residual translation. Every P4/P6 log density is lambda-Lipschitz:
    distance, its positive part, and log-sum-exp preserve that bound. Therefore
    log p(r)-lambda*R <= inf_{||delta||<=R} log p(r+delta).

    Passing this *sufficient*, potentially conservative empirical test does not
    establish noise-ball coverage or a population confidence level. The joint
    certificate is unchanged. In particular P4 still pays its physical lambda*R
    correction; that term cancels against the held-out stress debit rather than
    providing free calibration slack. Legacy observed events are explicit only.
    """
    if validation_mode not in (OOB_VALIDATION_VERSION, LEGACY_OOB_VALIDATION):
        raise ValueError("Unknown reliability validation mode.")
    observed = evaluate_score_certificate(fits, residuals, epsilon, N_slots,
                                         certificate_R_mean, decision_margin)
    if validation_mode == LEGACY_OOB_VALIDATION:
        return observed
    penalties = np.array([p.lambda_dual*certificate_R_mean for p in fits])
    scores = np.asarray(observed["per_trajectory_stage_scores"])
    bounds = scores-penalties[None, :]
    raw_scores = scores+np.array([p.log_normalizer for p in fits])[None, :]
    # Cancel P4's lambda*R symbolically, avoiding a large subtract/add pair.
    effective_raw_certs = np.array([
        c["F"]-c["delta"] if p.mode == "minus" else c["F"]+penalty
        for p, c, penalty in zip(fits, observed["stage_certificates"], penalties)])
    margin = float(np.mean(raw_scores-effective_raw_certs[None, :]))
    S_bound = float(bounds.mean())
    normalized_margin = float(S_bound-observed["C"])
    error = float(64*np.finfo(float).eps*max(
        1., np.max(np.abs(raw_scores)), np.max(np.abs(effective_raw_certs)),
        np.max(np.abs(bounds)), np.max(penalties), abs(observed["C"])))
    if (not np.isfinite([margin, S_bound, normalized_margin, error]).all()
            or error > decision_margin or abs(margin-normalized_margin) > error):
        raise ArithmeticError("Drift-stress arithmetic cannot resolve the decision tolerance.")
    return {**observed, "validation_mode": validation_mode,
            "validation_scope": "empirical_residual_translation_balls",
            "stress_method": "analytic_global_logpdf_lipschitz_lower_bound",
            "exact_worst_case_computed": False,
            "drift_stress_radius": float(certificate_R_mean),
            "stage_stress_debits": penalties.tolist(),
            "per_trajectory_stage_score_lower_bounds": bounds.tolist(),
            "S_drift_lower_bound": S_bound,
            "decision_score_field": "S_drift_lower_bound",
            "observed_margin": observed["margin"],
            "observed_passed": observed["passed"],
            "margin": margin, "normalized_margin": normalized_margin,
            "arithmetic_error_estimate": error,
            "passed": bool(margin >= decision_margin)}


def _validate_bootstrap_fits(fits, data, method, physical_R):
    if len(fits) != data.shape[1]:
        raise ArithmeticError("Missing stage fits.")
    for k, p in enumerate(fits):
        d = p.diagnostics
        if (not d.get("success") or d.get("independent_mass_difference", np.inf) > 1e-5
                or d.get("gradient_inf", np.inf) > 8e-5
                or d.get("tail_mass_bound", np.inf) > 1e-6
                or not np.isfinite([d.get("independent_mass_difference", np.nan),
                                    d.get("gradient_inf", np.nan),
                                    d.get("tail_mass_bound", np.nan)]).all()):
            raise ArithmeticError("Density failed numerical acceptance.")
        if not np.array_equal(p.centers, data[:, k]):
            raise ArithmeticError("Stage anchors must retain all ordered bootstrap slots.")
        expected = np.zeros(len(data)) if method == "upper" else np.full(len(data), physical_R)
        if not np.allclose(p.radii, expected, atol=1e-12, rtol=1e-12):
            raise ArithmeticError("Wrong kernel radii.")
        if p.mode != ("minus" if method == "upper" else "plus"):
            raise ArithmeticError("Wrong P4/P6 smoothing mode.")


def calibrate_reliability_bootstrap(residuals, fit_factory, *, method,
                                    certificate_R_mean, settings=BootstrapSettings(),
                                    bootstrap_draws=None, on_record=None,
                                    fit_metadata=None):
    """Select one common physical radius; audit/test data are not inputs.

    The factory receives (inbag_residuals, [physical_epsilon], label). It must
    retain duplicates and perform the frozen numerical refinement internally.
    No score-based retries, fallback to CV, or incomplete-matrix selection occur.
    """
    residuals = np.asarray(residuals, dtype=float)
    if (residuals.ndim != 3 or len(residuals) < 2 or residuals.shape[1] < 1
            or not np.isfinite(residuals).all() or method not in ("upper", "lower")
            or not np.isfinite(certificate_R_mean) or certificate_R_mean < 0):
        raise ValueError("Invalid parent residuals or method/envelope.")
    N, T, dimension = residuals.shape
    draws = make_bootstrap_draws(N, settings) if bootstrap_draws is None else bootstrap_draws
    _validate_draws(draws, N, settings.n_resamples)
    _, _, q = residual_statistics(residuals)
    radii = np.unique(np.asarray(settings.multipliers)*q)
    data_hash = hashlib.sha256(np.ascontiguousarray(residuals).tobytes()).hexdigest()
    config = asdict(settings)
    manifest = {"radius_mode": "reliability_bootstrap_oob", "status": "incomplete",
                "method": method, "N": N, "T": T, "d": dimension,
                "B": settings.n_resamples, "beta_rel": settings.beta_rel,
                "beta_coverage": None, "C1": None, "C2": None,
                "coverage_guarantee": "none_established",
                "reliability_guarantee": "empirical_drift_stress_bound_only"
                    if settings.validation_mode == OOB_VALIDATION_VERSION else "empirical_oob_only",
                "calibration_version": settings.validation_mode,
                "validation_mode": settings.validation_mode,
                "parent_scale": q, "scale_rule": "parent_training_once",
                "physical_radii": radii.tolist(), "config": config,
                "bootstrap_draws": draws, "data_hash": data_hash,
                "bootstrap_draw_hash": _hash_json(draws), "fit_metadata": fit_metadata,
                "certificate_version": CERTIFICATE_VERSION,
                "selected_epsilon": None, "final_parameter": None,
                "selection_rule": "smallest_passing_physical_radius", "records": []}
    cells = np.full((settings.n_resamples, len(radii)), None, dtype=object)
    for b, draw in enumerate(draws):
        inbag = residuals[draw["indices"]]
        oob = residuals[draw["oob_ids"]]
        for j, epsilon in enumerate(radii):
            record = {"draw": b, "candidate": j, "epsilon": float(epsilon),
                      "status": "incomplete"}
            identity = {"mode": manifest["radius_mode"], "method": method,
                        "certificate_version": CERTIFICATE_VERSION, "data_hash": data_hash,
                        "bootstrap_draw_hash": manifest["bootstrap_draw_hash"],
                        "data_shape": list(residuals.shape), "calibration_config": config,
                        "draw": draw["indices"], "epsilon": float(epsilon),
                        "physical_R": certificate_R_mean, "fit_metadata": fit_metadata}
            record["cache_fingerprint"] = _hash_json(identity)
            try:
                fits = fit_factory(inbag, np.array([epsilon]), f"bootstrap/draw{b}/candidate{j}")
                _validate_bootstrap_fits(fits, inbag, method, certificate_R_mean)
                record.update(evaluate_reliability_event(fits, oob, epsilon, N,
                    certificate_R_mean, settings.decision_margin,
                    validation_mode=settings.validation_mode))
                record.update(status="complete", fit_parameters=[p.parameters() for p in fits])
                cells[b, j] = record["passed"]
            except (ArithmeticError, RuntimeError, ValueError) as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
            manifest["records"].append(record)
            if on_record is not None:
                on_record(record)
    if any(v is None for v in cells.ravel()):
        manifest["failure_reason"] = "incomplete_candidate_matrix"
        return None, manifest
    selection = smallest_passing_radius(radii, cells, settings.beta_rel)
    manifest.update(selection)
    j = selection["selected_index"]
    if j is None:
        manifest["status"] = "no_passing_radius"
        return None, manifest
    manifest["boundary_flag"] = "minimum" if j == 0 else "maximum" if j == len(radii)-1 else "interior"
    epsilon = selection["selected_epsilon"]
    try:
        full = fit_factory(residuals, np.array([epsilon]), "full_refit")
        _validate_bootstrap_fits(full, residuals, method, certificate_R_mean)
        certs = [score_certificate(p, epsilon, N, certificate_R_mean) for p in full]
        manifest.update(status="complete", final_parameter=[epsilon],
                        full_refit={"stage_certificates": certs,
                                    "fit_parameters": [p.parameters() for p in full]})
        return full, manifest
    except (ArithmeticError, RuntimeError, ValueError) as exc:
        manifest.update(status="refit_failed", error=f"{type(exc).__name__}: {exc}")
        return None, manifest
