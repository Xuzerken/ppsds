# Wasserstein DRPP experiments

This runner reproduces the experiment design of *Wasserstein Distributionally Robust Probabilistic
Prediction for Stochastic Dynamical Systems*. It includes the ordinary and adversarial score
comparisons, analytical bounds, contamination sweep, cumulative score curves and highest-density
regions. For the mathematical model, see [Wasserstein DRPP](../research/drpp-wasserstein.md).

## Run

Install the source package and experiment dependencies from the repository root:

```sh
pip install -e ".[experiments]"
python experiments/wdrpp/run.py --output results/wdrpp_quick --quick
```

The quick run is a smoke test with reduced sample counts and the inexpensive analytical
$\tau=1$ solver. Its score statistics are not comparable to the paper.
Alternatively, create the conda environment from `experiments/wdrpp/environment.yml`,
activate `ppsds-exp-wdrpp` and install the repository in editable mode before running this
command.

The full run uses the frozen paper design and its independently calibrated radius and bandwidth
inputs. It computes new fitted models, trajectories, attacks, scores and figures:

```sh
python experiments/wdrpp/run.py --output results/wdrpp_full
```

Use the following to rerun the calibration instead of reading the frozen calibration inputs:

```sh
python experiments/wdrpp/run.py --output results/wdrpp_recalibrated --recalibrate
```

The full and recalibration runs can take substantial CPU time. Use distinct new or empty output
directories. No research directories or local absolute paths are required, and results should
remain outside the source distribution. Use `--full` to explicitly select the full runner,
`--law` (repeatable) to select disturbance laws, or `--repeats` to limit the number of independent
historical pools (1 to 10). Use `--help` to list law names and options. Recalibration cannot be
combined with `--quick`.

## Experimental design

| setting | paper configuration |
|---|---|
| dynamics | two-dimensional additive system, nominal linear dynamics, bounded nonlinear control bias |
| prior drift norm bound | $g=0.3$, lower anchor-shift radius $2g=0.6$ |
| empirical residuals | $N=8$ independent historical transitions |
| smoothing and horizon | $\tau=128$, $T=32$ |
| evaluation | 10 independent historical pools, 8192 trajectories per pool |
| disturbances | Gaussian, skewed three-block law, Gaussian contamination with five contamination rates |
| calibration | 80% inner coverage target at 99% calibration confidence, 2048 calibration pools and 512 independent audit pools |
| methods | Nominal, KDE, Eig-DRPP, Noise-DRPP, W-Upper, W-Lower, and Oracle where applicable |

The ordinary evaluation uses the same trajectory samples for all predictors. Calculate each
trajectory's average log score first, then compute its pooled mean and 5th percentile across
the 81,920 trajectories. Do not average the ten individual pool quantiles.
The analytical $\tau=1$ bounds in Tables IV(a) and IV(b) are reported from the designated first
historical pool for each law, not averaged over the ten pools. Analytical results from all pools
are retained in the case-level audit files.

The adversarial evaluation uses the frozen expanded finite support and a W1-constrained
transport linear program for each of the six fitted methods. Each method faces its own
minimizer and independent trajectory sample. The Oracle is omitted from that comparison.
The attack budget is shared within a historical pool. The finite-support design does not claim
global optimization over all probability distributions on continuous space.

The calibration inputs come from independent simulations and are distinct from the eight
historical transitions used to fit each predictive density. The experiment uses the oracle-style
calibration procedure in the paper. The concentration-inequality API in the core package is a
separate method that requires valid concentration constants.

## Outputs and reproducibility

The output directory contains numerical tables (`table_iv_a.csv`, `table_iv_b.csv`,
`table_v.csv`, `tau1_bounds.csv`), stagewise and cumulative statistics (`prefix_scores.csv`),
`fig2.pdf`, `fig3.pdf`, highest-density metrics, and timings. Figure 3 uses the first Gaussian
contamination pool at rate 0.01 and fifth skewed-law pool in the full configuration.
The visualized highest-density regions target 90% predictive mass; their true coverage and area
are separate quantities. JSON and NPZ artifacts record the run settings, calibration, model
diagnostics, transport plans and attack audits for verification; the full and printed table
cell values are in `paper_cells.json`.

For runs with `audit_schema=1`, each case stores `ordinary_sha256.json` with the
shape and SHA-256 digests of the noise, residuals and per-method stage scores.
Digests use C-order little-endian float64 bytes. Each attack NPZ includes the
actual sampled support indices, so scores can be reconstructed as
`scores[indices]` without drawing again. Ordinary digests test bitwise identity;
report those comparisons separately from numerical tolerances and printed values.

When comparing full-run results to the paper, check the unrounded scores as well as their printed
three-decimal values. The historical two-dimensional fits used the independent-recovery solver,
and the adversarial LPs used CLARABEL. Changing the LP optimum or its probability vector can change
the empirical lower quantile even if the optimal expected score is close. Results may also vary
slightly across numerical library versions. A successful smoke test is not evidence of full
numerical reproduction.

## Next

- [Wasserstein DRPP](../research/drpp-wasserstein.md): the predictors and supported numerical
  methods.
- [Experiments](index.md): the library's other reproducible benchmarks.
