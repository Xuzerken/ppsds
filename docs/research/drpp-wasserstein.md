# Wasserstein DRPP

Wasserstein distributionally robust probabilistic prediction (W-DRPP) uses an empirical noise law
and an ambiguity radius to predict the next state of an additive-noise dynamical system. The
predictor returns a density. As in [conic-moment DRPP](drpp-conic.md), the quantity optimized is the
worst-case expected logarithmic score; this family retains information about the shape of the
noise distribution beyond its first two moments.

## Conditional ambiguity

At one stage, write the dynamics as

$$
x_+ = f(x,u)+w, \qquad z=(x,u).
$$

The noise law is independent of the state-control query. The unknown dynamics belong to a declared
class containing a known nominal function $\bar f$. For $N$ historical transitions, the nominal
residuals are $\tilde w_i=x_{+,i}-\bar f(z_i)$. The nominal next-state anchors at a query are
$a_i(z)=\bar f(z)+\tilde w_i$. A candidate dynamics function changes **both** the conditional
prediction and the historical residuals. Treating these errors as unrelated wherever the declared
class couples them discards useful information.

Four built-in classes provide bounds $R_i(z)$ on the norm of the displacement of each anchor:

| dynamics discrepancy class | bound $R_i(z)$ | parameter convention |
|---|---|---|
| Pointwise envelope | $\sqrt{\gamma(z)}+\sqrt{\gamma(z_i)}$ | `gamma_fn` returns squared error bounds; constant `g` is a norm bound |
| Parametric linear | $\rho\lVert\phi(z)-\phi(z_i)\rVert_2$ | parameter perturbation bounded in operator norm by `rho` |
| RKHS ball | $\rho\sqrt{k(z,z)+k(z_i,z_i)-2k(z,z_i)}$ | scalar kernel, vector-valued discrepancy norm bounded by `rho` |
| Lipschitz discrepancy | $L\lVert z-z_i\rVert_2$ | discrepancy Lipschitz constant `lipschitz_const` |

The last three bounds vanish at a historical query point paired with itself. The first,
uncoupled envelope is a conservative sum of pointwise radii. With a constant error bound
$\|f-\bar f\|\le g$, it returns $2g$ for every anchor. Optional uniform-domain bounds
(`gamma_max`, `phi_bound`, `k_max`, or `domain_diameter`) are caller-supplied assumptions.
They enable a query-independent conservative relaxation for the lower bound and the associated
offline solver cache.

### Confidence budget

If a certified dynamics class fails with probability at most $\beta_f$, reserve
$\beta_w=\beta-\beta_f>0$ for the noise law. The Wasserstein concentration inequality uses the
dimension, sample count and caller-supplied constants $C_1,C_2,a$ from a valid exponential-moment
bound. `calibrated_wasserstein_radius` implements the inverse of its four-branch rate function,
including the crossover in dimension two. Under the assumptions, the union bound requires no
independence between the two failure events and gives conditional coverage at least $1-\beta$
simultaneously over the query domain.

The API also accepts a radius directly, for calibration methods other than this concentration
inequality. A radius chosen from data without valid assumptions or a valid calibration procedure
has no automatic coverage guarantee.

## Upper and lower problems

Both tractable programs choose a dual multiplier $\lambda>0$ and per-anchor intercepts $s_i$.
Use

$$
h_i(y)=[\|y-\tilde w_i\|_2-r_i]_+,
\qquad y=x_+-\bar f(z).
$$

The upper program sets all $r_i=0$ by shrinking the dynamics class to the nominal map. The lower
program sets $r_i=R_i(z)$ and independently enlarges the allowed anchor shifts to balls. The
optimal one-stage values bracket the original conditional maximin value. Under uniform shift
bounds the stage values also give additive multistep bounds.

For finite $\tau>0$, the envelope is smoothed using the two log-sum-exp operators

$$
m^+_\tau(v)=\tau^{-1}\log\sum_i e^{\tau v_i},\qquad
m^-_\tau(v)=m^+_\tau(v)-\frac{\log N}{\tau}.
$$

The lower program uses $m^+$, and the upper program uses $m^-$. Smoothing preserves the direction
of the respective value bounds, with a one-stage gap of at most $\log N/\tau$ from the associated
unsmoothed optimum. The lower value is the conservative value guarantee; the upper value is a
bound on the optimal score, and its predictive density need not be robust to dynamics mismatch.
Numerical integrations, optimization and density recovery are subject to reported tolerances.
They do not provide exact certificates of the global optimum.

When $\tau=1$, the kernels separate in the normalization integral. Their mass
$H_d(\lambda,R)$ is a finite radial polynomial sum valid in any positive integer dimension. The
upper optimizer has $\lambda^*=d/\varepsilon$, and the lower optimizer solves

$$
\varepsilon = -\frac{1}{N}\sum_i
\frac{\partial_\lambda H_d(\lambda,R_i)}{H_d(\lambda,R_i)}.
$$

The resulting closed-form or one-dimensional-root expressions yield the analytical bounds without
an integration grid.

## Use a predictor

```python
import numpy as np
from ppsds import (
    AdditiveDriftWassersteinSet, PointwiseEnvelopeClass,
    WassersteinUpperDrpp, WassersteinLowerDrpp,
)

def f_bar(x, u):
    return x + u

prior = PointwiseEnvelopeClass(f_bar, g=0.3)
ambiguity = AdditiveDriftWassersteinSet(
    prior,
    residuals=np.array([[-0.2], [0.0], [0.3]]),
    z_hist=np.array([[0., 0.], [0.1, 0.], [0.2, 0.]]),
    epsilon=0.4,
)
upper = WassersteinUpperDrpp(ambiguity, tau=1)
lower = WassersteinLowerDrpp(ambiguity, tau=1)
for predictor in (upper, lower):
    predictor.update(np.array([1.0]), np.array([0.5]))
    distribution = predictor.predict()
    print(distribution.logpdf(np.array([1.5])))
    predictor.reset()
```

Here the radius is declared explicitly. If valid concentration constants and an overall failure
budget are available, construct the set with
`AdditiveDriftWassersteinSet.from_confidence_budget` instead. Raw transition histories
(`x_hist`, `u_hist`, `x_next_hist`) can be supplied in place of residuals and `z_hist`.
Each history array has one row per transition. Dynamics callbacks `gamma_fn`, `phi_fn` and
`kernel_fn` receive the concatenated one-dimensional query vector, while the nominal callback
receives (x,u) as separate vectors.

The upper predictor and the constant-radius lower predictor fit in residual coordinates once,
then translate the density at each `update`. Lower predictors with query-dependent radii
recompute the stage fit unless `use_uniform_bound=True` requests an available uniform bound.
The uniform-bound path still checks observable violations of the declared bound before
translating the cached density. In particular, a Lipschitz diameter restricts query-to-history
distances, and a custom dynamics class must return query radii dominated by its cached
uniform radii. These checks may require evaluating a feature, envelope or kernel callback,
or scanning the history; they do not require an online density fit. The checks do not
establish that the declared prior is valid over the full query domain.
Both expose `x_pred`, `Sigma_pred` and `lamb_pred` for compatibility with the structural
predictor protocol. The Wasserstein multiplier is exposed separately as `dual_lambda`;
`lamb_pred` contains covariance eigenvalues. Supply explicit state and control on each update;
implicit rollouts using `update(None, ...)` are not supported by these one-step predictors.
The upstream structural protocol is not runtime-checkable itself; the test suite applies
a runtime-checkable protocol inheriting the upstream contract, without changing that contract.

When migrating low-level research scripts, pass an explicit array of per-anchor physical radii
to `WassersteinStage`, even when all radii are equal. For example,
`WassersteinStage(residuals, epsilon, np.full(len(residuals), 2 * g))` represents a constant
pointwise norm bound `g`. The legacy keyword `drift_radius=g` still has that meaning (with a
deprecation warning). A bare third positional scalar is rejected to avoid silently confusing
the legacy norm bound with the physical shift radius.

## API and supported numerical methods

| object | module or entry point |
|---|---|
| four dynamics classes, ambiguity set, radius calibration | `ppsds.ambiguity.additive_drift.wasserstein` |
| upper and lower predictors | `ppsds.probabilistic_predictor.drpp.additive_drift.wasserstein` |
| finite-tau programs and numerical settings | `ppsds.numerics.wasserstein_smooth` |
| analytical values and kernel mass | `ppsds.numerics.wasserstein_tau1` |
| unsmoothed maximum-envelope solver and integration | `ppsds.numerics.wasserstein_exact`, `ppsds.numerics.wasserstein_exact2d` |
| finite-support Wasserstein attack | `ppsds.numerics.wasserstein_adversary` |
| two-dimensional highest-density regions | `ppsds.numerics.highest_density_region` |

The analytical path ($\tau=1$) supports arbitrary positive state dimension. The finite-tau
quadrature backends support one and two dimensions. For multiple anchors, finite positive
$\tau$ below binary64 machine precision is explicitly unsupported. The unsmoothed
max-envelope solver ($\tau=\infty$) supports one and two dimensions, using piecewise
exponential integration in one dimension and layer-cake disk-union quadrature in two
dimensions. With a single anchor, the max-envelope and both smoothing operators coincide,
so all positive smoothing parameters and infinity use the analytical solution in arbitrary
dimension. Covariance is computed in centered or scaled coordinates where necessary and
nonpositive or nonrepresentable covariance is rejected, not clipped. Reported numerical optimization gaps are
estimates, not certificates. An unsupported method or dimension is reported as an error instead
of silently substituting a different problem. The paper-scale two-dimensional experiments use
$\tau=128$ with the recovery solver.

The analytical numerical API includes the scalar functions
`upper_bound_tau1(epsilon, dimension)` and
`lower_bound_tau1(epsilon, radii, dimension)`. Their multistep counterparts accept a sequence of
stage radii or budgets as appropriate and return the sum, rather than its per-stage average.

## Next

- [Wasserstein DRPP experiments](../experiments/wdrpp.md): the paper-scale runner and its
  calibration, evaluation and adversarial settings.
- [Conic-moment DRPP](drpp-conic.md): a separate family of ambiguity sets.
- [A new family and its DRPP](../tutorials/developer-guide.md): the common library interface.
