"""Versioned mean-zero/unit-covariance laws; truth parameters stay in the generator."""

import numpy as np
from scipy.special import logsumexp, gamma
from scipy.stats import multivariate_normal, uniform, triang, beta, gennorm

VERSION = "standardized_noise_v2"


class NoiseLaw:
    def __init__(self, name, shape=None, dimension=1):
        self.name, self.d = name, dimension
        self.shape = {} if shape is None else dict(shape)
        allowed = {
            "G": set(),
            "M": {"m_sigma"},
            "C": {"weight_small", "variance_small"},
            "S": {"weight_left", "means", "stds"},
            "U": set(),
            "T": set(),
            "B": {"alpha", "beta"},
            "E": {"power"},
        }
        if name not in allowed or set(self.shape) - allowed[name]:
            raise ValueError("Unknown noise law or shape field")
        if name == "M":
            self.sigma = float(self.shape.get("m_sigma", 0.6))
            if not 0 < self.sigma <= 1:
                raise ValueError("m_sigma must be in (0,1]")
        if name == "S":
            self.p = float(self.shape.get("weight_left", 0.3))
            self.means = np.asarray(self.shape.get("means", [-1.0, 2.0]), float)
            self.stds = np.asarray(self.shape.get("stds", [0.3, 1.0]), float)
            if (
                not 0 < self.p < 1
                or self.means.shape != (2,)
                or self.stds.shape != (2,)
                or not np.isfinite(np.r_[self.means, self.stds]).all()
                or np.min(self.stds) <= 0
            ):
                raise ValueError("Invalid mixture parameters")
            self.center = float(self.p * self.means[0] + (1 - self.p) * self.means[1])
            self.variance = float(
                self.p * (self.stds[0] ** 2 + (self.means[0] - self.center) ** 2)
                + (1 - self.p) * (self.stds[1] ** 2 + (self.means[1] - self.center) ** 2)
            )
            if not self.shape:
                self.center, self.variance = 1.1, 2.617  # legacy stream exactly
        if name == "C":
            self.p = float(self.shape.get("weight_small", 0.95))
            self.small = float(self.shape.get("variance_small", 0.2))
            if not 0 < self.p < 1 or not 0 < self.small < 1:
                raise ValueError("Invalid contamination")
            self.large = (1 - self.p * self.small) / (1 - self.p)
            if not self.shape:
                self.large = 16.2
        if name == "B":
            a = float(self.shape.get("alpha", 2))
            b = float(self.shape.get("beta", 5))
            if not np.isfinite([a, b]).all() or min(a, b) <= 0:
                raise ValueError("Invalid beta shapes")
            self.base = beta(a, b)
            self.center = a / (a + b)
            self.scale = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        elif name == "E":
            power = float(self.shape.get("power", 1.5))
            if not 1 < power <= 2:
                raise ValueError("Use 1<power<=2 for the light-tail study")
            self.base = gennorm(power)
            self.center = 0.0
            self.scale = np.sqrt(gamma(3 / power) / gamma(1 / power))
        elif name in ("U", "T"):
            radius = np.sqrt(3.0) if name == "U" else np.sqrt(6.0)
            self.base = (
                uniform(-radius, 2 * radius) if name == "U" else triang(0.5, -radius, 2 * radius)
            )
            self.center, self.scale = 0.0, 1.0

    def sample(self, rng):
        if self.name in ("U", "T", "B", "E"):
            return (self.base.rvs(size=self.d, random_state=rng) - self.center) / self.scale
        z = rng.normal(size=self.d)
        if self.name == "M":
            mu = 0.8 if self.sigma == 0.6 else np.sqrt(1 - self.sigma**2)
            z[0] = mu * rng.choice([-1.0, 1.0]) + self.sigma * z[0]
        elif self.name == "S":
            j = 0 if rng.random() < self.p else 1
            z[0] = (self.means[j] + self.stds[j] * z[0] - self.center) / np.sqrt(self.variance)
        elif self.name == "C":
            z *= np.sqrt(self.small if rng.random() < self.p else self.large)
        return z

    def logpdf(self, x):
        x = np.asarray(x, float).reshape(-1, self.d)
        if self.name in ("U", "T", "B", "E"):
            return np.sum(
                self.base.logpdf(x * self.scale + self.center) + np.log(self.scale), axis=1
            )
        if self.name == "G":
            return np.atleast_1d(multivariate_normal(np.zeros(self.d), np.eye(self.d)).logpdf(x))
        terms = []
        if self.name == "S":
            components = [
                (
                    self.p,
                    (self.means[0] - self.center) / np.sqrt(self.variance),
                    self.stds[0] ** 2 / self.variance,
                ),
                (
                    1 - self.p,
                    (self.means[1] - self.center) / np.sqrt(self.variance),
                    self.stds[1] ** 2 / self.variance,
                ),
            ]
        elif self.name == "M":
            mu = 0.8 if self.sigma == 0.6 else np.sqrt(1 - self.sigma**2)
            components = [(0.5, -mu, self.sigma**2), (0.5, mu, self.sigma**2)]
        else:
            return logsumexp(
                [
                    np.log(p) + multivariate_normal(np.zeros(self.d), v * np.eye(self.d)).logpdf(x)
                    for p, v in ((self.p, self.small), (1 - self.p, self.large))
                ],
                axis=0,
            )
        for p, mean, var in components:
            mu = np.zeros(self.d)
            mu[0] = mean
            cov = np.eye(self.d)
            cov[0, 0] = var
            terms.append(np.log(p) + multivariate_normal(mu, cov).logpdf(x))
        return np.atleast_1d(logsumexp(terms, axis=0))

    def description(self):
        result = {
            "version": VERSION,
            "family": self.name,
            "shape": self.shape,
            "mean": 0.0,
            "variance": 1.0,
            "dimension": self.d,
        }
        if self.name == "S":
            weights = np.array([self.p, 1 - self.p])
            offsets = self.means - self.center
            result.update(
                raw_center=self.center,
                raw_variance=self.variance,
                standardized_means=(offsets / np.sqrt(self.variance)).tolist(),
                standardized_stds=(self.stds / np.sqrt(self.variance)).tolist(),
                skewness=float(
                    weights @ (offsets**3 + 3 * offsets * self.stds**2) / self.variance**1.5
                ),
                separation_over_rms_width=float(
                    abs(np.diff(self.means)[0]) / np.sqrt(np.mean(self.stds**2))
                ),
            )
        return result


class PiecewiseUniformNoiseLaw:
    """Independent, standardized coordinates with disjoint uniform pieces.

    The cumulative thresholds define the probabilities shared by sampler,
    density, moments and exact-rational oracle quantization.
    """

    def __init__(self, shape, dimension=2):
        self.d = dimension
        self.shape = dict(shape)
        if set(shape) != {"intervals", "weights"}:
            raise ValueError("Piecewise uniforms require intervals and weights")
        self.intervals = np.asarray(shape["intervals"], float)
        weights = np.asarray(shape["weights"], float)
        if (self.intervals.ndim != 2 or self.intervals.shape[1] != 2
                or weights.shape != (len(self.intervals),)
                or not np.isfinite(self.intervals).all() or not np.isfinite(weights).all()
                or np.any(weights <= 0) or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-12)
                or np.any(self.intervals[:, 1] <= self.intervals[:, 0])
                or np.any(self.intervals[1:, 0] < self.intervals[:-1, 1])):
            raise ValueError("Use ordered disjoint intervals and positive unit-sum weights")
        self.cdf = np.cumsum(weights / weights.sum())
        self.cdf[-1] = 1.
        self.weights = np.diff(np.r_[0., self.cdf])
        lo, hi = self.intervals.T
        self.center = float(self.weights @ ((lo + hi) / 2))
        second = float(self.weights @ ((lo*lo + lo*hi + hi*hi) / 3))
        self.scale = float(np.sqrt(second - self.center*self.center))
        if self.scale <= 0:
            raise ValueError("Positive variance required")

    def sample(self, rng):
        indices = np.searchsorted(self.cdf, rng.random(self.d), side="right")
        raw = rng.uniform(self.intervals[indices, 0], self.intervals[indices, 1])
        return (raw - self.center) / self.scale

    def logpdf(self, x):
        x = np.asarray(x, float).reshape(-1, self.d)
        raw = x*self.scale + self.center
        density = np.zeros_like(raw)
        for weight, (lo, hi) in zip(self.weights, self.intervals):
            density += ((raw >= lo) & (raw <= hi)) * (weight*self.scale/(hi-lo))
        with np.errstate(divide="ignore"):
            return np.log(density).sum(axis=1)

    def description(self):
        lo, hi = self.intervals.T
        raw_second = float(self.weights @ ((lo*lo + lo*hi + hi*hi)/3))
        raw_third = float(self.weights @ ((lo**3 + lo*lo*hi + lo*hi*hi + hi**3)/4))
        third = raw_third - 3*self.center*raw_second + 2*self.center**3
        return dict(version="standardized_piecewise_uniform_v1", family="P", shape=self.shape,
                    dimension=self.d, mean=0., variance=1., raw_center=self.center,
                    scale=self.scale, skewness=third/self.scale**3)
