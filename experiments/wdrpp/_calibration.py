"""Certified Euclidean W1 calibration for the paper benchmark.

The standard-normal quantizer has infinite outer cells: no tail mass is dropped.
CDF and density enclosures use rational alternating-series remainders. A floating
LP proposes a plan; an exact-rational subcoupling and a residual-cost correction
certify its upper bound independently of solver feasibility tolerances.
"""

from fractions import Fraction as F
from functools import lru_cache
from math import isqrt, sqrt, nextafter, inf
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist
from scipy.stats import binom
from scipy.special import logsumexp
from ppsds.experiment.noise_laws import PiecewiseUniformNoiseLaw

PI_LO = F(
    "3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679"
)
PI_HI = PI_LO + F(1, 10**100)
SERIES_TOL = F(1, 10**42)
MASS_DENOMINATOR = 2**52
PROPOSAL_MASS_FLOOR = 1e-7


def float_up(x):
    x = F(x)
    y = float(x)
    while F(y) < x:
        y = nextafter(y, inf)
    return y


def sqrt_up(x):
    x = F(x)
    if x < 0:
        raise ValueError("Negative squared norm")
    y = sqrt(float(x))
    while F(y) ** 2 < x:
        y = nextafter(y, inf)
    return y


def sqrt_down(x):
    x = F(x)
    y = sqrt(float(x))
    while F(y) ** 2 > x:
        y = nextafter(y, -inf)
    return y


def interval_sum(xs):
    return sum((x[0] for x in xs), F(0)), sum((x[1] for x in xs), F(0))


def interval_scale(x, s):
    a, b = x[0] * s, x[1] * s
    return min(a, b), max(a, b)


def interval_product(x, y):
    z = [a * b for a in x for b in y]
    return min(z), max(z)


@lru_cache(None)
def phi0_interval():
    scale = 10**50
    low_argument = F(scale**2, 1) / (2 * PI_HI)
    high_argument = F(scale**2, 1) / (2 * PI_LO)
    lo = isqrt(low_argument.numerator // low_argument.denominator)
    hi = isqrt(high_argument.numerator // high_argument.denominator) + 1
    return F(lo, scale), F(hi, scale)


@lru_cache(None)
def exp_minus_interval(t):
    t = F(t)
    if t < 0:
        raise ValueError("Expected nonnegative exponent")
    term, total, n = F(1), F(1), 0
    while True:
        following = -term * t / (n + 1)
        if n + 1 > t and abs(following) < SERIES_TOL:
            return min(total, total + following), max(total, total + following)
        total += following
        term = following
        n += 1


@lru_cache(None)
def normal_density_interval(x):
    x = F(x)
    return interval_product(phi0_interval(), exp_minus_interval(x * x / 2))


@lru_cache(None)
def normal_cdf_interval(x):
    x = F(x)
    if x < 0:
        lo, hi = normal_cdf_interval(-x)
        return 1 - hi, 1 - lo
    term, total, n = x, x, 0
    while True:
        following = -term * x * x * (2 * n + 1) / (2 * (n + 1) * (2 * n + 3))
        if n + 1 > x * x / 2 and abs(following) < SERIES_TOL:
            integral = min(total, total + following), max(total, total + following)
            lo, hi = interval_product(phi0_interval(), integral)
            return F(1, 2) + lo, F(1, 2) + hi
        total += following
        term = following
        n += 1


@lru_cache(None)
def normal_quantizer(m, extent=4):
    """Symmetric midpoint representatives; the first/last cells extend to infinity."""
    if m < 3 or m % 2 != 1 or extent != 4:
        raise ValueError("This diagnostic freezes odd grids with extent four")
    h = F(2 * extent, m)
    centers = [-F(extent) + (F(i) + F(1, 2)) * h for i in range(m)]
    edges = [None] + [-F(extent) + i * h for i in range(1, m)] + [None]
    cdfs = [(F(0), F(0))] + [normal_cdf_interval(x) for x in edges[1:-1]] + [(F(1), F(1))]
    probabilities, errors = [], []
    for i, c in enumerate(centers):
        p = cdfs[i + 1][0] - cdfs[i][1], cdfs[i + 1][1] - cdfs[i][0]
        probabilities.append(p)
        terms = [interval_scale(p, 1 + c * c)]
        if edges[i] is not None:
            terms.append(interval_scale(normal_density_interval(edges[i]), edges[i] - 2 * c))
        if edges[i + 1] is not None:
            terms.append(
                interval_scale(normal_density_interval(edges[i + 1]), 2 * c - edges[i + 1])
            )
        errors.append(interval_sum(terms))
    mse = interval_sum(errors)
    assert mse[0] > 0
    return centers, probabilities, mse


def components(system):
    """Read Gaussian mixture components from the same sampling law."""
    d = system.dimension
    if d != 2:
        raise ValueError("The certified Gaussian-component grid requires dimension two")
    if system.noise == "G":
        return [(F(1), np.zeros(d), np.ones(d))]
    if system.noise == "S":
        law = system.noise_law
        weights = (
            [F(float(law.p)), 1 - F(float(law.p))] if system.shape_config else [F("0.3"), F("0.7")]
        )
        return [
            (
                p,
                np.array([(law.means[j] - law.center) / np.sqrt(law.variance), 0.0]),
                np.array([law.stds[j] / np.sqrt(law.variance), 1.0]),
            )
            for j, p in enumerate(weights)
        ]
    if system.noise == "C":
        if system.shape_config:
            law = system.noise_law
            weight = F(float(law.p))
            return [
                (p, np.zeros(d), np.full(d, np.sqrt(v)))
                for p, v in [(weight, law.small), (1 - weight, law.large)]
            ]
        return [
            (p, np.zeros(d), np.full(d, np.sqrt(v)))
            for p, v in [(F("0.95"), 0.2), (F("0.05"), 16.2)]
        ]
    if system.noise == "M":
        sigma = system.noise_law.sigma
        mu = 0.8 if sigma == 0.6 else np.sqrt(1 - sigma**2)
        return [(F(1, 2), np.array([sign * mu, 0.0]), np.array([sigma, 1.0])) for sign in [-1, 1]]
    raise ValueError("Certified Gaussian-component families: G, S, C, M")


def norm_squared(point):
    return sum((F(float(v)) ** 2 for v in point), F(0))


def build_grid(system, m):
    if system.noise == "P":
        return bounded_grid(system, m)
    started = time.perf_counter()
    centers, p1, mse = normal_quantizer(m)
    positions, intervals, quantization_parts = [], [], []
    for weight, mean, scales in components(system):
        # L and component parameters are the recorded binary64 constants. Treat
        # their values exactly, not the rounded result of a matrix product.
        matrix = [
            [F(float(system.L[i, j])) * F(float(scales[j])) for j in range(2)] for i in range(2)
        ]
        shift = [
            sum((F(float(system.L[i, j])) * F(float(mean[j])) for j in range(2)), F(0))
            for i in range(2)
        ]
        frobenius_sq = sum((a * a for row in matrix for a in row), F(0))
        geometry_error_sq = F(0)
        for ix, x in enumerate(centers):
            for iy, y in enumerate(centers):
                exact = [shift[i] + matrix[i][0] * x + matrix[i][1] * y for i in range(2)]
                point = [float(v) for v in exact]
                geometry_error_sq = max(
                    geometry_error_sq, sum(((F(v) - e) ** 2 for v, e in zip(point, exact)), F(0))
                )
                positions.append(point)
                intervals.append(interval_scale(interval_product(p1[ix], p1[iy]), weight))
        # Independent, centered quantization errors have covariance mse * I.
        rho_component = F(sqrt_up(mse[1] * frobenius_sq)) + F(sqrt_up(geometry_error_sq))
        quantization_parts.append(
            {
                "weight": float(weight),
                "frobenius_squared": float(frobenius_sq),
                "rho_upper": float_up(rho_component),
            }
        )
    positions = np.asarray(positions)
    midpoint = [(lo + hi) / 2 for lo, hi in intervals]
    integers = [
        (p * MASS_DENOMINATOR).numerator // (p * MASS_DENOMINATOR).denominator for p in midpoint
    ]
    largest = max(range(len(integers)), key=lambda j: integers[j])
    integers[largest] += MASS_DENOMINATOR - sum(integers)
    masses = [F(n, MASS_DENOMINATOR) for n in integers]
    tv_upper = (
        sum((max(abs(p - lo), abs(p - hi)) for p, (lo, hi) in zip(masses, intervals)), F(0)) / 2
    )
    maximum_grid_norm = max(sqrt_up(norm_squared(p)) for p in positions)
    mass_error_upper = F(2) * F(maximum_grid_norm) * tv_upper
    # Use the exact rational mixture weights, including their binary64 conversion error.
    quantization_upper = sum(
        (
            weight * F(part["rho_upper"])
            for (weight, _, _), part in zip(components(system), quantization_parts)
        ),
        F(0),
    )
    active = np.array([i for i, p in enumerate(masses) if p > 0])
    positions = positions[active]
    masses = [masses[i] for i in active]
    b = np.array([float(p) for p in masses])
    return {
        "positions": positions,
        "masses": masses,
        "b": b,
        "point_fractions": [[F(float(v)) for v in p] for p in positions],
        "maximum_grid_norm": maximum_grid_norm,
        "rho_quantization": float_up(quantization_upper),
        "rho_mass": float_up(mass_error_upper),
        "rho_total": float_up(quantization_upper + mass_error_upper),
        "metadata": {
            "m": m,
            "extent": 4,
            "points": len(b),
            "mass_sum_exact": str(sum(masses)),
            "one_dimensional_mse_upper": float_up(mse[1]),
            "components": quantization_parts,
            "quantization_upper": float_up(quantization_upper),
            "tv_mass_upper": float_up(tv_upper),
            "mass_error_upper": float_up(mass_error_upper),
            "rho_total": float_up(quantization_upper + mass_error_upper),
            "seconds": time.perf_counter() - started,
        },
    }


def certify_plan(samples, grid, rows, cols, values):
    """Exact nonnegative subcoupling + residual fill; no LP success assumption."""
    n, k = len(samples), len(grid["masses"])
    source = F(1, n)
    weights = [max(F(float(v)), F(0)) for v in values]
    row_indices = [[] for _ in range(n)]
    col_indices = [[] for _ in range(k)]
    for index, (i, j) in enumerate(zip(rows, cols)):
        row_indices[i].append(index)
        col_indices[j].append(index)
    for indices in row_indices:
        total = sum((weights[t] for t in indices), F(0))
        if total > source:
            scale = source / total
            for t in indices:
                weights[t] *= scale
    for j, indices in enumerate(col_indices):
        total = sum((weights[t] for t in indices), F(0))
        if total > grid["masses"][j]:
            scale = grid["masses"][j] / total
            for t in indices:
                weights[t] *= scale
    assert all(sum((weights[t] for t in indices), F(0)) <= source for indices in row_indices)
    assert all(
        sum((weights[t] for t in indices), F(0)) <= grid["masses"][j]
        for j, indices in enumerate(col_indices)
    )
    residual = 1 - sum(weights)
    assert 0 <= residual <= 1
    xs = [[F(float(v)) for v in p] for p in samples]
    objective = F(0)
    for i, j, w in zip(rows, cols, weights):
        squared = sum(((a - b) ** 2 for a, b in zip(xs[i], grid["point_fractions"][j])), F(0))
        objective += w * F(sqrt_up(squared))
    cmax = F(max(sqrt_up(norm_squared(x)) for x in samples)) + F(grid["maximum_grid_norm"])
    repaired_upper = objective + cmax * residual
    upper = repaired_upper + F(grid["rho_total"])
    # Rigorous diagnostic lower bound: any coordinate projection is 1-Lipschitz.
    coordinate_lowers = []
    for axis in range(2):
        aa = sorted((p[axis], source) for p in xs)
        bb = sorted((p[axis], mass) for p, mass in zip(grid["point_fractions"], grid["masses"]))
        i = j = 0
        ar, br, cost = aa[0][1], bb[0][1], F(0)
        while i < len(aa) and j < len(bb):
            amount = min(ar, br)
            cost += amount * abs(aa[i][0] - bb[j][0])
            ar, br = ar - amount, br - amount
            if ar == 0:
                i += 1
                if i < len(aa):
                    ar = aa[i][1]
            if br == 0:
                j += 1
                if j < len(bb):
                    br = bb[j][1]
        coordinate_lowers.append(cost)
    lower = max(F(0), max(coordinate_lowers) - F(grid["rho_total"]))
    return {
        "upper": float_up(upper),
        "lower": -float_up(-lower),
        "discrete_primal_upper": float_up(repaired_upper),
        "residual_mass": float_up(residual),
        "residual_cost_upper": float_up(cmax * residual),
        "rho_total": grid["rho_total"],
    }


def distance_upper(samples, grid, time_limit=30):
    started = time.perf_counter()
    n = len(samples)
    # Tiny RHS entries can cause false presolve infeasibility in a floating LP.
    # Only the *proposal* omits them. Certification below still uses every exact
    # target mass and explicitly pays for all remaining mass.
    active = np.flatnonzero(grid["b"] >= PROPOSAL_MASS_FLOOR)
    proposal_b = grid["b"][active].copy()
    proposal_b[np.argmax(proposal_b)] += 1.0 - proposal_b.sum()
    k = len(active)
    costs = cdist(samples, grid["positions"][active], metric="euclidean")
    variables = np.arange(n * k)
    constraints = coo_matrix(
        (
            np.ones(2 * n * k),
            (
                np.r_[np.repeat(np.arange(n), k), np.tile(np.arange(k) + n, n)],
                np.r_[variables, variables],
            ),
        ),
        shape=(n + k, n * k),
    ).tocsr()
    result = linprog(
        costs.ravel(),
        A_eq=constraints,
        b_eq=np.r_[np.full(n, 1 / n), proposal_b],
        bounds=(0, None),
        method="highs-ds",
        options={
            "time_limit": time_limit,
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if not result.success:
        raise ArithmeticError(f"LP status {result.status}: {result.message}")
    plan = result.x.reshape(n, k)
    rows, cols = np.nonzero(plan > 0)
    values = plan[rows, cols]
    original_cols = active[cols]
    certificate = certify_plan(samples, grid, rows, original_cols, values)
    certificate.update(
        raw_lp_cost=float(result.fun),
        lp_iterations=int(result.nit),
        seconds=time.perf_counter() - started,
        lp_marginal_error=float(
            max(np.abs(plan.sum(axis=1) - 1 / n).max(), np.abs(plan.sum(axis=0) - proposal_b).max())
        ),
        nonzero_entries=len(values),
        proposal_points=k,
        proposal_omitted_mass=float(grid["b"][grid["b"] < PROPOSAL_MASS_FLOOR].sum()),
    )
    return certificate, {"samples": samples, "rows": rows, "cols": original_cols, "values": values}


def tolerance_rank(count, beta_inner, delta):
    for rank in range(1, count + 1):
        if binom.sf(rank - 1, count, 1 - beta_inner) <= delta:
            return rank
    raise ValueError("Insufficient calibration repeats for requested confidence")


def cells(law, m):
    if isinstance(law, PiecewiseUniformNoiseLaw):
        previous = F(0)
        for j, (edge, bounds) in enumerate(zip(law.cdf, law.intervals)):
            weight = F(float(edge)) - previous
            previous = F(float(edge))
            lo, hi = map(lambda x: F(float(x)), bounds)
            count = m // len(law.intervals) + (j < m % len(law.intervals))
            for k in range(count):
                left, right = lo + (hi - lo) * F(k, count), lo + (hi - lo) * F(k + 1, count)
                mass = weight / count
                yield (
                    mass,
                    mass * (left + right) / 2,
                    mass * (left * left + left * right + right * right) / 3,
                )


def bounded_grid(system, m):
    if not isinstance(system.noise_law, PiecewiseUniformNoiseLaw):
        raise ValueError("Expected piecewise-uniform law")
    law = system.noise_law
    one = list(cells(law, m))
    assert sum((p for p, _, _ in one), F(0)) == 1
    center, scale = F(float(law.center)), F(float(law.scale))
    mse = sum((second - first * first / p for p, first, second in one), F(0)) / scale**2
    coordinates = [(p, (first / p - center) / scale) for p, first, _ in one]
    L = [[F(float(x)) for x in row] for row in system.L]
    probabilities, positions, rounding = [], [], F(0)
    for p, x in coordinates:
        for q, y in coordinates:
            exact = [row[0] * x + row[1] * y for row in L]
            point = [float(v) for v in exact]
            rounding = max(
                rounding, F(sqrt_up(sum(((v - F(w)) ** 2 for v, w in zip(exact, point)), F(0))))
            )
            positions.append(point)
            probabilities.append(p * q)
    energy = sum((x * x for row in L for x in row), F(0))
    quantization = F(sqrt_up(mse * energy)) + rounding
    integers = [
        (p * MASS_DENOMINATOR).numerator // (p * MASS_DENOMINATOR).denominator
        for p in probabilities
    ]
    integers[max(range(len(integers)), key=lambda j: probabilities[j])] += MASS_DENOMINATOR - sum(
        integers
    )
    masses = [F(x, MASS_DENOMINATOR) for x in integers]
    maximum_norm = max(sqrt_up(sum((F(x) ** 2 for x in point), F(0))) for point in positions)
    tv = sum((abs(p - q) for p, q in zip(probabilities, masses)), F(0)) / 2
    mass_error = 2 * F(maximum_norm) * tv
    active = [j for j, mass in enumerate(masses) if mass > 0]
    positions = np.asarray(positions)[active]
    masses = [masses[j] for j in active]
    rho = float_up(quantization + mass_error)
    return dict(
        positions=positions,
        masses=masses,
        b=np.array(list(map(float, masses))),
        point_fractions=[[F(float(v)) for v in point] for point in positions],
        maximum_grid_norm=maximum_norm,
        rho_total=rho,
        metadata=dict(
            version="bounded_exact_mass_v1",
            m=m,
            points=len(masses),
            mass_sum_exact=str(sum(masses)),
            one_dimensional_mse=float_up(mse),
            geometry_rounding=float_up(rounding),
            rho_quantization=float_up(quantization),
            rho_mass=float_up(mass_error),
            rho_total=rho,
            tails_omitted=False,
        ),
    )


def calibrate_kde(training, validation, g, candidates, *, training_control=-0.5):
    """Same one global Scott multiplier as the previous oracle comparison.

    Compute the Gaussian-kernel formula in batches so a wider prespecified
    bandwidth grid is inexpensive. Both matched and shifted queries get equal
    weight; the independent calibration data never enter final KDE centers.
    """
    n, d = training.shape[1:]
    scott = n ** (-1.0 / (d + 4))
    totals = np.zeros(len(candidates))
    matched_bias = g * np.tanh(8 * (training_control + 0.5))
    for samples in training:
        covariance = np.cov(samples.T)
        inverse = np.linalg.inv(covariance)
        constant = -0.5 * (d * np.log(2 * np.pi) + np.linalg.slogdet(covariance)[1])
        for bias in [matched_bias, g * np.tanh(4.0)]:
            # Equivalent translated coordinates avoid cancellation in covariance.
            query = validation + np.array([bias - matched_bias, 0.0])
            delta = query[:, None, :] - samples[None, :, :]
            squared = np.einsum("bni,ij,bnj->bn", delta, inverse, delta)
            for j, multiplier in enumerate(candidates):
                factor = multiplier * scott
                totals[j] += float(
                    np.mean(
                        logsumexp(-squared / (2 * factor**2), axis=1)
                        - np.log(n)
                        + constant
                        - d * np.log(factor)
                    )
                )
    totals /= 2 * len(training)
    best = int(np.argmax(totals))
    return {
        "multiplier": candidates[best],
        "candidate_mean_scores": totals.tolist(),
        "candidates": candidates,
        "boundary_selected": best in [0, len(candidates) - 1],
        "training_count": len(training),
        "validation_count": len(validation),
        "objective": "equal average of matched and shifted calibration log scores",
    }


def recalibrate(system, noise_stream, master, n, g, *, progress=None):
    """Recompute the frozen oracle calibration with independent draws.

    The certificate upper bounds the exact W1 distance by a quantization
    coupling, an exact-rational subcoupling and residual transport. The rank
    is chosen by the binomial tolerance interval (beta_inner=.20, delta=.01).
    No evaluation paths enter this function.
    """
    from models import sample_noise

    grid = build_grid(system, 41 if system.noise == "P" else 25)
    records = []
    for phase, count in [(1, 2048), (2, 512)]:
        distances = []
        for repeat in range(count):
            seed = [master, noise_stream, phase, repeat, n]
            samples = sample_noise(system, seed, n)
            result, _ = distance_upper(samples, grid)
            distances.append(result["upper"])
            if progress and (repeat + 1) % 128 == 0:
                progress(f"calibration phase {phase}: {repeat + 1}/{count}")
        records.append(np.asarray(distances))
    radius_rank = tolerance_rank(2048, 0.2, 0.01)
    failure = float(binom.sf(radius_rank - 1, 2048, 0.8))
    epsilon = float(np.sort(records[0])[radius_rank - 1])
    train = np.array([sample_noise(system, [master, noise_stream, 4, i, n], n) for i in range(256)])
    val = sample_noise(system, [master, noise_stream, 3], 8192)
    candidates = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    kde = calibrate_kde(train, val, g, candidates, training_control=-1.0)
    scores = np.asarray(kde["candidate_mean_scores"])
    index = int(np.flatnonzero(scores >= scores.max() - 1e-8)[0])
    return {
        "radius": {
            "epsilon": epsilon,
            "rank": radius_rank,
            "calibration_failure_bound": failure,
            "beta_inner": 0.2,
            "delta": 0.01,
            "joint_failure_union_bound": 0.2 + failure,
            "audit_certified_inside": int(np.sum(records[1] <= epsilon)),
            "audit_count": 512,
        },
        "kde_multiplier": candidates[index],
        "kde_candidate_mean_scores": scores.tolist(),
        "calibration_distances": records[0].tolist(),
        "audit_distances": records[1].tolist(),
        "quantization_upper": grid["rho_total"],
    }
