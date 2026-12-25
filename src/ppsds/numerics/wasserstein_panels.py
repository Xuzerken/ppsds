"""Deterministic 1D smooth-kernel quadrature with analytic infinite tails.

On intervals between anchor/plateau endpoints every kernel is affine. Its
envelope has only three possible slopes; narrow LSE transitions are resolved
by explicit panels. This is quadrature for P4/P6, not an unsmoothed solver.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp, softmax


def critical_points(centers, radii, lam, s):
    a = np.asarray(centers).reshape(-1)
    endpoints = np.unique(np.r_[a - radii, a + radii])
    crossings = []
    for left, right in zip(endpoints[:-1], endpoints[1:]):
        middle = (left + right) / 2
        phi = np.maximum(np.abs(middle - a) - radii, 0)
        slopes = -lam * np.where(middle < a - radii, -1.0, np.where(middle > a + radii, 1.0, 0.0))
        intercepts = s - lam * phi - slopes * middle
        lines = [(slope, float(np.max(intercepts[slopes == slope]))) for slope in np.unique(slopes)]
        for i, (slope, intercept) in enumerate(lines):
            for slope2, intercept2 in lines[i + 1 :]:
                x = (intercept2 - intercept) / (slope - slope2)
                if left < x < right:
                    crossings.append(x)
    return np.unique(np.r_[endpoints, crossings])


def integrate_smooth_1d(centers, radii, lam, s, tau, mode, order=12, moments=False, *, moment_origin=None):
    a = np.asarray(centers).reshape(-1)
    n = len(a)
    critical = critical_points(centers, radii, lam, s)
    lo, hi = critical[0], critical[-1]
    offsets = np.array([-12.0, -4.0, -1.0, 0.0, 1.0, 4.0, 12.0]) / (tau * lam)
    if (hi - lo) * lam > 20:
        offsets = np.r_[offsets, np.array([-38., -8., -1., 1., 8., 38.])/lam]
    panels = np.unique(np.clip((critical[:, None] + offsets).ravel(), lo, hi))
    peak = float(np.max(s))
    shift = peak + (np.log(n) / tau if tau < 1 and mode == "plus" else 0.0)
    offset = np.log(n) / tau if mode == "minus" else 0.0

    def log_scaled(values, axis=None):
        if tau < 1:
            from .wasserstein_smooth import _small_tau_log_mean

            return _small_tau_log_mean(values - peak, tau, axis=axis)
        return logsumexp(tau * values, axis=axis) / tau - offset - shift
    total = np.zeros(n + 2 + (2 if moments else 0))
    if len(panels) > 1:
        roots, w = leggauss(order)
        widths = np.diff(panels) / 2
        x = ((panels[:-1] + panels[1:])[:, None] / 2 + widths[:, None] * roots).ravel()
        weights = (widths[:, None] * w).ravel()
        phi = np.maximum(np.abs(x[:, None] - a) - radii, 0)
        values = s - lam * phi
        h = np.exp(log_scaled(values, axis=1))
        sm = softmax(tau * values, axis=1)
        wh = weights * h
        total[0] = wh.sum()
        total[1] = -np.sum(wh * np.sum(sm * phi, axis=1))
        total[2 : n + 2] = wh @ sm
        if moments:
            relative = x if moment_origin is None else x - moment_origin[0]
            total[-2] = wh @ relative
            total[-1] = wh @ (relative * relative)
    for x, direction in ((lo, -1), (hi, 1)):
        phi = np.maximum(np.abs(x - a) - radii, 0)
        values = s - lam * phi
        sm = softmax(tau * values)
        mass = np.exp(log_scaled(values)) / lam
        total[0] += mass
        total[1] -= mass * (float(sm @ phi) + 1 / lam)
        total[2 : n + 2] += mass * sm
        if moments:
            relative = x if moment_origin is None else x - moment_origin[0]
            total[-2] += mass * (relative + direction / lam)
            total[-1] += mass * (relative * relative + 2 * direction * relative / lam + 2 / lam**2)
    return total, shift
