"""End-to-end smoke coverage; the paper-scale run is a separate acceptance task."""

import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ppsds.numerics.wasserstein_tau1 import lower_bound_tau1, upper_bound_tau1


@pytest.mark.parametrize(
    "law,reported_lower,reported_upper",
    [
        ("G", "-5.658", "-2.794"),
        ("S3_three_blocks_v1", "-5.219", "-2.131"),
        ("C_q01", "-4.180", "-0.210"),
    ],
)
def test_table_iv_tau1_reference(law, reported_lower, reported_upper, repo_root):
    """Recompute the analytical per-stage bounds against the printed paper cells."""
    path = repo_root / "experiments/wdrpp/reference_calibration.json"
    reference = json.loads(path.read_text(encoding="utf-8"))
    radius = reference["parameters"][law]["radius"]["epsilon"]
    assert f"{lower_bound_tau1(radius, [0.6] * 8, 2):.3f}" == reported_lower
    assert f"{upper_bound_tau1(radius, 2):.3f}" == reported_upper


def test_wdrpp_quick_runner(tmp_path):
    pytest.importorskip("matplotlib")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "wdrpp"
    proc = subprocess.run(
        [sys.executable, str(root / "experiments/wdrpp/run.py"), "--quick",
         "--output", str(output)],
        cwd=root,
        env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["quick"] and not manifest["paper_settings"]
    assert manifest["master_seed"] == 2026111701
    assert manifest["N"] == 8 and manifest["T"] == 32
    assert manifest["g"] == 0.3 and manifest["tau"] == 1
    assert manifest["tau1_reported_pool"] == 0
    assert manifest["audit_schema"] == 1
    case = output / "cases/C_q01/repeat_0"
    audit = json.loads((case / "ordinary_sha256.json").read_text(encoding="utf-8"))
    assert audit["shape"] == [128, 32, 2]
    assert len(audit["scores"]) == 7
    for digest in (audit["noise"], audit["residuals"], *audit["scores"].values()):
        assert len(bytes.fromhex(digest)) == 32
    attacks = list((case / "attacks").glob("*.npz"))
    assert len(attacks) == 6
    for artifact in attacks:
        with np.load(artifact, allow_pickle=False) as data:
            indices = data["indices"]
            assert indices.shape == (128, 32)
            assert indices.dtype.kind in "iu"
            assert indices.min() >= 0 and indices.max() < len(data["support"])
            assert np.isfinite(data["scores"][indices]).all()
    assert manifest["fig2_generated"] and manifest["fig3_generated"]
    for name in ("table_iv_a.csv", "table_iv_b.csv", "table_v.csv", "tau1_bounds.csv",
                 "hdr_metrics.csv", "timings.csv", "attack_audit.json", "fig2.pdf", "fig3.pdf"):
        assert (output / name).stat().st_size > 0
    cells = json.loads((output / "paper_cells.json").read_text(encoding="utf-8"))
    assert len(cells) == 44
    assert len({(c["table"], c["condition"], c["method"], c["metric"]) for c in cells}) == 44
    assert all(math.isfinite(c["raw"]) for c in cells)
    assert all(f'{c["raw"]:.3f}' == c["printed"] for c in cells)
    first_pool = json.loads(
        (output / "cases/C_q01/repeat_0/tau1.json").read_text(encoding="utf-8")
    )
    with (output / "tau1_bounds.csv").open(encoding="utf-8", newline="") as stream:
        bounds = list(csv.DictReader(stream))
    assert len(bounds) == 1 and bounds[0]["law"] == "C_q01"
    for metric in ("lower_average", "upper_average", "tau1_seconds"):
        assert float(bounds[0][metric]) == first_pool[metric]
    for table in ("IVa", "IVb"):
        table_bounds = {
            c["metric"]: c["raw"]
            for c in cells if c["table"] == table and c["method"] == "tau1"
        }
        assert table_bounds == {
            metric: first_pool[metric] for metric in ("lower_average", "upper_average")
        }
    with (output / "prefix_scores.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == (7 + 6) * 32
    assert all(int(row["path_count"]) == manifest["paths_per_pool"] for row in rows)
    assert {row["scenario"] for row in rows} == {"ordinary", "adversarial"}
