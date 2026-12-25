"""Recompute the W-DRPP paper's ordinary and finite-support adversarial scores.

Default: full paper settings with frozen independent calibration parameters.
Use --quick for a reduced smoke test, or --recalibrate for calibration itself.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import cvxpy
import matplotlib
import numpy as np
import scipy

from models import (
    G,
    MASTER,
    METHODS,
    MAIN_LAWS,
    N,
    NOISES,
    STREAMS,
    T,
    System,
    actual_residuals,
    fit_methods,
    sample_noise,
    support_set,
    tau1_bounds,
    training_data,
)
from regions import compute_regions, plot_prefix, plot_regions
from ppsds.numerics.wasserstein_adversary import transport_attack

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference_calibration.json"


def progress(message):
    print(message, flush=True)


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, default=json_default, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def logpdf(density, points):
    """Evaluate using bounded-size batches to avoid large temporary arrays."""
    values = np.concatenate(
        [
            np.asarray(density.logpdf(points[i : i + 8192])).reshape(-1)
            for i in range(0, len(points), 8192)
        ]
    )
    if not np.all(np.isfinite(values)):
        raise ArithmeticError("Nonfinite log score")
    return values


def array_digest(array):
    """Hash C-order little-endian binary64 values, independent of host layout."""
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def ordinary(system, stream, repeat, densities, paths, *, audit_path=None):
    noises = sample_noise(system, [MASTER, stream, 11, repeat], paths * T).reshape(paths, T, 2)
    residuals = actual_residuals(system, noises).reshape(-1, 2)
    values = {
        method: logpdf(density, residuals).reshape(paths, T)
        for method, density in densities.items()
    }
    values["Oracle"] = system.noise_logpdf(noises.reshape(-1, 2)).reshape(paths, T)
    if not np.all(np.isfinite(values["Oracle"])):
        raise ArithmeticError("Nonfinite oracle log score")
    if audit_path is not None:
        write_json(audit_path, {
            "shape": list(noises.shape),
            "noise": array_digest(noises),
            "residuals": array_digest(residuals),
            "scores": {name: array_digest(scores) for name, scores in values.items()},
        })
    return values


def attacks(samples, epsilon, stream, repeat, densities, paths, directory):
    """A distinct finite-support W1 optimizer per target, with split masses."""
    support = support_set(samples)
    scores = {m: logpdf(densities[m], support) for m in METHODS[:-1]}
    values, audits = {}, []
    directory.mkdir(parents=True, exist_ok=True)
    for index, method in enumerate(METHODS[:-1]):
        started = perf_counter()
        failures = []
        for guard, tolerance, iterations in ((1.0, 1e-10, 500), (0.001, 1e-12, 1000)):
            try:
                result = transport_attack(
                    samples,
                    support,
                    scores[method],
                    epsilon,
                    backend="clarabel",
                    interior_guard_scale=guard,
                    solver_tolerance=tolerance,
                    max_iterations=iterations,
                )
                break
            except (ArithmeticError, cvxpy.error.SolverError) as exc:
                failures.append(str(exc))
        else:
            raise ArithmeticError(f"CLARABEL attack failed for {method}: {failures}")
        prob = result["probabilities"]
        # Only the target's own scores enter the paper's worst-support row.
        rng = np.random.default_rng(
            np.random.SeedSequence([MASTER, stream, 13, repeat, 30, 2, index])
        )
        indices = rng.choice(len(prob), size=(paths, T), p=prob)
        values[method] = scores[method][indices]
        audit = {
            "method": method,
            "epsilon": epsilon,
            "support_size": len(support),
            "objective": float(result["objective"]),
            "transport_cost": float(result["transport_cost"]),
            "row_mass_error": float(result["row_mass_error"]),
            "failed_attempts": failures,
            "elapsed_seconds": perf_counter() - started,
            **result["w1_only_audit"],
        }
        audits.append(audit)
        np.savez_compressed(
            directory / f"{method}.npz",
            support=support,
            source=samples,
            scores=scores[method],
            transport=result["transport"],
            probabilities=prob,
            indices=indices,
        )
    return values, audits


def pool_prefix(law, scenario, data):
    """Pool trajectories first, not means/quantiles of pool-specific quantiles."""
    rows = []
    for method, matrices in data.items():
        prefix = np.cumsum(np.concatenate(matrices, axis=0), axis=1) / np.arange(1, T + 1)
        means = prefix.mean(axis=0)
        quantiles = np.quantile(prefix, 0.05, axis=0, method="linear")
        rows.extend(
            {
                "law": law,
                "scenario": scenario,
                "method": method,
                "horizon": k + 1,
                "mean": float(means[k]),
                "q05": float(quantiles[k]),
                "path_count": len(prefix),
            }
            for k in range(T)
        )
    return rows


def paper_tables(prefix, bounds, output):
    tables, cells = {"IVa": [], "IVb": [], "V": []}, []
    for row in prefix:
        if row["horizon"] != T:
            continue
        law, scenario = row["law"], row["scenario"]
        table_ids = []
        if law in MAIN_LAWS:
            table_ids.append("IVa" if scenario == "ordinary" else "IVb")
        if law.startswith("C_") and scenario == "ordinary":
            table_ids.append("V")
        condition = law + ("_g30_shifted" if scenario == "ordinary" else "_g30_matched")
        for table in table_ids:
            tables[table].append({**row, "condition": condition})
            for metric in ("mean", "q05"):
                raw = row[metric]
                cells.append(
                    {
                        "table": table,
                        "condition": condition,
                        "method": row["method"],
                        "metric": metric,
                        "raw": raw,
                        "printed": f"{raw:.3f}",
                    }
                )
    for law in MAIN_LAWS:
        if law not in bounds:
            continue
        for table in ("IVa", "IVb"):
            for metric in ("lower_average", "upper_average"):
                raw = bounds[law][metric]
                cells.append(
                    {
                        "table": table,
                        "condition": law,
                        "method": "tau1",
                        "metric": metric,
                        "raw": raw,
                        "printed": f"{raw:.3f}",
                    }
                )
            tables[table].append({"condition": law, "law": law, "method": "tau1", **bounds[law]})
    for table, filename in (
        ("IVa", "table_iv_a.csv"),
        ("IVb", "table_iv_b.csv"),
        ("V", "table_v.csv"),
    ):
        write_csv(
            output / filename,
            tables[table],
            [
                "condition",
                "law",
                "scenario",
                "method",
                "horizon",
                "mean",
                "q05",
                "path_count",
                "lower_average",
                "upper_average",
            ],
        )
    write_json(output / "paper_cells.json", cells)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick", action="store_true", help="Smoke test only, tau=1 and 128 paths.")
    modes.add_argument("--full", action="store_true", help="Full paper settings (default).")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/wdrpp"),
        help="An empty output directory, relative to the working directory.",
    )
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="Recompute the independent calibration instead of reading the frozen parameters.",
    )
    parser.add_argument(
        "--law", action="append", choices=tuple(NOISES), help="Restrict to selected laws."
    )
    parser.add_argument(
        "--repeats", type=int, help="Limit final training pools (development only)."
    )
    args = parser.parse_args(argv)

    laws = args.law or (["C_q01"] if args.quick else list(NOISES))
    if len(set(laws)) != len(laws):
        parser.error("--law must not contain duplicates")
    repeats = args.repeats if args.repeats is not None else (1 if args.quick else 10)
    if not 1 <= repeats <= 10:
        parser.error("--repeats must be between 1 and 10")
    if args.quick and args.recalibrate:
        parser.error(
            "--quick and --recalibrate cannot be combined: calibration is a full-sized task."
        )
    tau, paths, audit_count = (1, 128, 256) if args.quick else (128, 8192, 16384)
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Choose a new or empty output directory to avoid mixing runs.")
    output.mkdir(parents=True, exist_ok=True)
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    params = reference["parameters"]
    run_manifest = {
        "status": "running",
        "audit_schema": 1,
        "quick": args.quick,
        "paper_settings": not args.quick and repeats == 10 and set(laws) == set(NOISES),
        "master_seed": MASTER,
        "noise_streams": STREAMS,
        "laws": laws,
        "g": G,
        "N": N,
        "T": T,
        "tau": tau,
        "repeats": repeats,
        "paths_per_pool": paths,
        "hdr_draws_per_component": audit_count,
        "calibration": "recomputed" if args.recalibrate else "frozen_independent_parameters",
        "reference_calibration_provenance": reference["provenance"],
        "attack": "expanded_finite_support, per-target CLARABEL, W1 only, no global support claim",
        "score": "per-path cumulative prefix average; pooled across training draws before quantile",
        "tau1_reported_pool": 0,
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "cvxpy": cvxpy.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    write_json(output / "run_manifest.json", run_manifest)
    start = perf_counter()
    prefix, bounds, region_rows, figure_data, timing_rows, all_audits = [], {}, [], {}, [], []
    try:
        calibrated = {}
        for law in laws:
            progress(f"Starting {law}")
            system = System(law)
            stream = STREAMS[law]
            param = params[law]
            if args.recalibrate:
                from _calibration import recalibrate

                param = recalibrate(system, stream, MASTER, N, G, progress=progress)
            calibrated[law] = param
            write_json(output / "calibrated_parameters.json", calibrated)
            epsilon = param["radius"]["epsilon"]
            multiplier = param["kde_multiplier"]
            pooled = {m: [] for m in METHODS}
            pooled_attacks = {m: [] for m in METHODS[:-1]}
            reference_bound = None
            for repeat in range(repeats):
                progress(f"{law} pool {repeat + 1}/{repeats}")
                directory = output / "cases" / law / f"repeat_{repeat}"
                directory.mkdir(parents=True, exist_ok=True)
                samples = training_data(system, stream, repeat)
                np.save(directory / "training_residuals.npy", samples)
                densities, records, timings = fit_methods(
                    system, samples, epsilon, multiplier, tau, progress=progress
                )
                write_json(directory / "models.json", records)
                timing_rows.extend({"law": law, "repeat": repeat, **t} for t in timings)
                bound = tau1_bounds(samples, epsilon)
                if repeat == 0:
                    # The paper's analytical bounds use the designated first historical pool.
                    reference_bound = bound
                write_json(directory / "tau1.json", bound)
                vals = ordinary(system, stream, repeat, densities, paths,
                                audit_path=directory / "ordinary_sha256.json")
                for method, matrix in vals.items():
                    pooled[method].append(matrix)
                if law in MAIN_LAWS:
                    adversarial, audits = attacks(
                        samples, epsilon, stream, repeat, densities, paths, directory / "attacks"
                    )
                    for method, matrix in adversarial.items():
                        pooled_attacks[method].append(matrix)
                    all_audits.extend({"law": law, "repeat": repeat, **a} for a in audits)
                    write_json(directory / "attack_audit.json", audits)
                # Figure 3 uses the preselected paper pools (not a best-looking selection).
                selected = (law == "C_q01" and repeat == 0) or (
                    law == "S3_three_blocks_v1" and repeat == (0 if args.quick else 4)
                )
                if selected:
                    results, geometry = compute_regions(
                        system, law, repeat, densities, records, samples, audit_count
                    )
                    region_rows.extend(results.values())
                    figure_data[law] = geometry
                    write_json(directory / "hdr_audit.json", results)
            bounds[law] = reference_bound
            prefix.extend(pool_prefix(law, "ordinary", pooled))
            if law in MAIN_LAWS:
                prefix.extend(pool_prefix(law, "adversarial", pooled_attacks))
            # Checkpoint completed laws: do not discard costly completed fits on later failures.
            write_csv(
                output / "prefix_scores.csv",
                prefix,
                ["law", "scenario", "method", "horizon", "mean", "q05", "path_count"],
            )
            write_json(output / "attack_audit.json", all_audits)
            write_csv(
                output / "tau1_bounds.csv",
                [{"law": key, **b} for key, b in bounds.items()],
                ["law", "lower_average", "upper_average", "tau1_seconds"],
            )
            write_csv(
                output / "timings.csv",
                timing_rows,
                [
                    "law",
                    "repeat",
                    "method",
                    "offline_fit_seconds",
                    "online_update_median_seconds",
                    "online_score_median_seconds",
                ],
            )
            write_csv(
                output / "hdr_metrics.csv",
                region_rows,
                [
                    "law",
                    "repeat",
                    "predictor",
                    "method",
                    "region_mass",
                    "area",
                    "true_coverage",
                    "tail_box_bound",
                    "independent_region_mass",
                    "independent_area",
                    "resolution",
                ],
            )
            paper_tables(prefix, bounds, output)
        run_manifest["fig2_generated"] = plot_prefix(
            prefix, bounds, output / "fig2.pdf", args.quick
        )
        run_manifest["fig3_generated"] = plot_regions(figure_data, output / "fig3.pdf", args.quick)
        run_manifest["status"] = "complete"
        progress(f"Completed: {output}")
    except Exception as exc:
        run_manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        run_manifest["elapsed_seconds"] = perf_counter() - start
        write_json(output / "run_manifest.json", run_manifest)


if __name__ == "__main__":
    main()
