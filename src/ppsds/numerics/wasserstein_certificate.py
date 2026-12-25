"""Lower score certificates for the actual normalized P4/P6 densities.

These analytic inequalities do not establish statistical ball coverage.
"""
import numpy as np

CERTIFICATE_VERSION = "normalized_p4_p6_v1"


def score_certificate(fitted_stage, epsilon, N_slots, certificate_R_mean):
    """Keep the physical envelope separate from the upper kernel's zero radii."""
    p = fitted_stage
    if N_slots != len(p.s) or len(p.centers) != N_slots or N_slots < 1:
        raise ValueError("N_slots must count all in-bag positions, including duplicates.")
    if (not np.isfinite([epsilon, certificate_R_mean, p.lambda_dual,
                         p.log_normalizer]).all() or epsilon <= 0
            or certificate_R_mean < 0 or p.lambda_dual <= 0 or p.tau <= 0 or np.isnan(p.tau)
            or not np.isfinite(p.s).all()):
        raise ValueError("Invalid certificate parameters.")
    if p.mode not in ("minus", "plus"):
        raise ValueError("The density must explicitly identify P4 or P6.")
    if p.mode == "minus" and np.any(p.radii != 0):
        raise ValueError("P4 must use zero kernel radii.")
    if p.mode == "plus" and not np.isclose(np.mean(p.radii), certificate_R_mean,
                                            atol=1e-12, rtol=1e-12):
        raise ValueError("P6 kernel and physical certificate radii must agree.")
    delta = float(np.log(N_slots) / p.tau)
    correction = (p.lambda_dual * certificate_R_mean + delta
                  if p.mode == "minus" else 0.0)
    objective = float(-p.lambda_dual * epsilon + np.mean(p.s))
    raw_bound = float(objective - correction)
    return {
        "certificate_version": CERTIFICATE_VERSION,
        "method": "upper" if p.mode == "minus" else "lower",
        "N_slots": int(N_slots), "epsilon": float(epsilon),
        "F": objective, "D_raw": raw_bound,
        "C": float(raw_bound - p.log_normalizer),
        "lambda_dual": float(p.lambda_dual), "s": p.s.tolist(),
        "anchors": p.centers.tolist(), "kernel_radii": p.radii.tolist(),
        "certificate_R_mean": float(certificate_R_mean),
        "delta": delta, "correction": float(correction), "tau": float(p.tau),
        "logZ": float(p.log_normalizer),
        "logZ_error_estimate": p.diagnostics.get("quadrature_error_relative"),
        "certificate_formula_validity": "analytic_for_exact_normalized_density",
        "numerical_validation": "estimated",
    }
