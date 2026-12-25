"""Independent HDR checks and reproducibility plots for Figures 2 and 3."""

from itertools import product

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2

from models import METHODS, MASTER, QUERY_BIAS, NOISES, STREAMS, stratified_noise
from ppsds.numerics.highest_density_region import hdr90


def analytic_oracle_region(system, noise):
    determinant = float(np.linalg.det(system.L))
    if noise["family"] != "P":
        shape = noise.get("shape", {})
        probabilities = np.array([1.0])
        scales = np.array([1.0])
        if noise["family"] == "C":
            p, v = shape.get("weight_small", 0.95), shape.get("variance_small", 0.2)
            probabilities = np.array([p, 1 - p])
            scales = np.array([v, (1 - p * v) / (1 - p)])
        squared_radius = brentq(
            lambda r: probabilities @ (-np.expm1(-r / (2 * scales))) - 0.9,
            0,
            100 * max(scales),
        )
        return {
            "region_mass": float(probabilities @ (-np.expm1(-squared_radius / (2 * scales)))),
            "area": float(np.pi * squared_radius * determinant),
            "tail_box_bound": 0.0,
            "method": "analytic_whitened_radial_mixture",
            "squared_radius": squared_radius,
        }, lambda x: np.square(np.linalg.solve(system.L, x.T)).sum(axis=0) <= squared_radius
    law = system.noise_law
    intervals = (law.intervals - law.center) / law.scale
    blocks = []
    for i, j in product(range(len(intervals)), repeat=2):
        left, right = intervals[i], intervals[j]
        probability = float(law.weights[i] * law.weights[j])
        area = float(np.ptp(left) * np.ptp(right) * determinant)
        blocks.append((left, right, probability, area, probability / area))
    levels = sorted({b[4] for b in blocks}, reverse=True)
    threshold = next(level for level in levels if sum(b[2] for b in blocks if b[4] >= level) >= 0.9)
    higher = sum(b[2] for b in blocks if b[4] > threshold)
    tied = [b for b in blocks if b[4] == threshold]

    # The physical first coordinate is L[0,0] times the whitened first coordinate.
    def fraction(b, cut):
        return float(np.clip((cut - b[0][0]) / np.ptp(b[0]), 0, 1))

    cut = brentq(
        lambda c: higher + sum(b[2] * fraction(b, c) for b in tied) - 0.9,
        min(b[0][0] for b in tied),
        max(b[0][1] for b in tied),
    )
    mass, area, selected = 0.0, 0.0, []
    for block in blocks:
        left, right, probability, block_area, height = block
        share = 1.0 if height > threshold else fraction(block, cut) if height == threshold else 0.0
        if share:
            clipped = np.array([left[0], left[0] + share * np.ptp(left)])
            selected.append((clipped, right))
            mass += share * probability
            area += share * block_area
    assert abs(mass - 0.9) < 1e-12 and higher < 0.9

    def contains(points):
        whitened = np.linalg.solve(system.L, points.T).T
        return np.logical_or.reduce(
            [
                (x[0] <= whitened[:, 0])
                & (whitened[:, 0] <= x[1])
                & (y[0] <= whitened[:, 1])
                & (whitened[:, 1] <= y[1])
                for x, y in selected
            ]
        )

    return {
        "region_mass": mass,
        "area": area,
        "tail_box_bound": 0.0,
        "method": "exact_piecewise_uniform_plateau_cut",
        "probability_above_threshold": higher,
        "plateau_probability": sum(b[2] for b in tied),
        "plateau_probability_taken": mass - higher,
        "physical_x1_cut": float(system.L[0, 0] * cut),
        "whitened_rectangles": [[x.tolist(), y.tolist()] for x, y in selected],
    }, contains


def ellipse(chol, radius, mean):
    angle = np.linspace(0, 2 * np.pi, 401)
    return np.column_stack([np.cos(angle), np.sin(angle)]) @ chol.T * np.sqrt(radius) + mean


def bounds_box(density, method):
    if method.startswith("W-"):
        lam = density.lambda_dual
        radii = density.radii
        offset = np.log(len(density.s)) / density.tau if density.mode == "minus" else 0.0
        for distance in range(16, 66, 4):
            margin = max(radii) + distance / lam
            tail = np.sum(
                np.exp(density.s - offset - density.log_normalizer - lam * (margin - radii))
                * 2
                * np.pi
                * (margin / lam + 1 / lam**2)
            )
            if tail < 1e-7:
                return (
                    density.centers.min(axis=0) - margin,
                    density.centers.max(axis=0) + margin,
                    tail,
                )
        raise ArithmeticError("Unable to bound omitted W-density mass")
    sd = np.sqrt(np.diag(density.covariance))
    return density.dataset.min(axis=1) - 6 * sd, density.dataset.max(axis=1) + 6 * sd, 4e-9


def compute_regions(system, law, repeat, densities, records, samples, audit_count):
    """Return tested mass, area, weighted true coverage, and plot geometry."""
    points, weights = stratified_noise(system, [MASTER, STREAMS[law], 14, repeat], audit_count)
    results, geometry = {}, {}
    for method in METHODS:
        if method == "Oracle":
            kind, shape = NOISES[law]
            region, contains = analytic_oracle_region(system, {"family": kind, "shape": shape})
            if kind == "P":
                polygons = []
                for x, y in region["whitened_rectangles"]:
                    corners = np.asarray(
                        [[x[0], y[0]], [x[1], y[0]], [x[1], y[1]], [x[0], y[1]], [x[0], y[0]]]
                    )
                    polygons.append(corners @ system.L.T + QUERY_BIAS)
            else:
                polygons = [ellipse(system.L, region["squared_radius"], QUERY_BIAS)]
            coverage = float(weights @ contains(points))
            geometry[method] = ("polygons", polygons)
        else:
            density, record = densities[method], records[method]
            if record["kind"] == "gaussian":
                covariance, mean = np.array(record["covariance"]), np.array(record["mean"])
                chol, radius = np.linalg.cholesky(covariance), chi2.ppf(0.9, 2)
                region = {
                    "method": "analytic_gaussian_ellipse",
                    "region_mass": 0.9,
                    "area": float(np.pi * radius * np.linalg.det(chol)),
                    "tail_box_bound": 0.0,
                }
                coverage = float(
                    weights
                    @ (
                        np.square(np.linalg.solve(chol, (points + QUERY_BIAS - mean).T)).sum(axis=0)
                        <= radius
                    )
                )
                geometry[method] = ("polygons", [ellipse(chol, radius, mean)])
            else:
                lo, hi, tail = bounds_box(density, method)
                region, (axes, logs, mask) = hdr90(density, lo, hi)
                region["tail_box_bound"] = float(tail)
                if (
                    tail > 1e-6
                    or abs(region["region_mass"] - region["independent_region_mass"]) > 0.005
                ):
                    raise ArithmeticError("HDR independent mass/tail checks failed.")
                coverage = float(
                    weights @ (density.logpdf(points + QUERY_BIAS) >= region["log_threshold"])
                )
                # Crop the grid to the entire computed set plus one-cell contour margin.
                rows, cols = np.where(mask)
                i, j = max(rows.min() - 1, 0), rows.max() + 2
                k, last_col = max(cols.min() - 1, 0), cols.max() + 2
                geometry[method] = (
                    "contour",
                    (
                        axes[0][k:last_col],
                        axes[1][i:j],
                        logs[i:j, k:last_col],
                        region["log_threshold"],
                    ),
                )
        results[method] = {
            **region,
            "law": law,
            "repeat": repeat,
            "predictor": method,
            "true_coverage": coverage,
        }
    # The plot receives the audited metrics, not rounded or historical table values.
    geometry["metrics"] = results
    return results, (system, samples, geometry)


# Shared palette for the paper score curves and the predictor HDR contours.
PALETTE = {
    "Nominal": "#3B6998",
    "Eig-DRPP": "#C88200",
    "Noise-DRPP": "#7D5BA6",
    "KDE": "#7A6800",
    "W-upper": "#008760",
    "W-lower": "#C65102",
    "Oracle": "#374151",
}
MARKERS = dict(zip(METHODS, ("o", "s", "P", "v", "^", "D", "*")))
PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9,
    "savefig.facecolor": "white",
}


def plot_prefix(rows, bounds, path, quick=False):
    """Figure 2: ordinary score summaries with isolated Nominal scales."""
    law = "C_q01"
    selected = [r for r in rows if r["law"] == law and r["scenario"] == "ordinary"]
    if not selected:
        return False
    with plt.rc_context(PLOT_STYLE):
        fig = plt.figure(figsize=(7.2, 3.85))
        gs = fig.add_gridspec(
            2,
            2,
            height_ratios=(3.10, 1.0),
            left=0.10,
            right=0.98,
            bottom=0.13,
            top=0.76,
            hspace=0.10,
            wspace=0.27,
        )
        legend_handles = {}
        bound_handles = []
        for col, (metric, label) in enumerate((("mean", "Mean"), ("q05", "5% quantile"))):
            ax = fig.add_subplot(gs[0, col])
            lower = fig.add_subplot(gs[1, col], sharex=ax)
            for method in METHODS:
                values = sorted(
                    (r for r in selected if r["method"] == method), key=lambda r: r["horizon"]
                )
                x = [r["horizon"] for r in values]
                y = np.asarray([r[metric] for r in values])
                target = lower if method == "Nominal" else ax
                legend_handles[method] = target.plot(
                    x,
                    y,
                    color=PALETTE[method],
                    marker=MARKERS[method],
                    markerfacecolor="white",
                    markeredgewidth=0.75,
                    ms=2.7,
                    markevery=3,
                    lw=1.0,
                    label=method.replace("upper", "Upper").replace("lower", "Lower"),
                )[0]
            # These are EXPECTED worst-case bounds. They are not quantile
            # bounds and appear only in the mean panel, as in the submitted figure.
            if metric == "mean":
                for field, color, name, dashes in (
                    ("lower_average", "#0096C7", r"$L_{0,1}/T$", (0, (2.2, 2.0))),
                    ("upper_average", "#B22A74", r"$U_{0,1}/T$", (0, (5.0, 2.8))),
                ):
                    value = bounds[law][field]
                    bound_handles.append(
                        ax.axhline(value, color=color, ls=dashes, lw=1.1, label=name)
                    )
            main_lo, main_hi = ax.get_ylim()
            low_lo, low_hi = lower.get_ylim()
            # Different y ranges are deliberately used for Nominal and all
            # other curves. Only indicate a genuine axis break if the visible
            # numerical ranges are disjoint (quick may have an overlap).
            if low_hi < main_lo:
                ax.spines["bottom"].set_visible(False)
                lower.spines["top"].set_visible(False)
                for a, y in ((ax, 0), (lower, 1)):
                    for x in (0, 1):
                        a.plot(
                            [x - 0.013, x + 0.013],
                            [y - 0.025, y + 0.025],
                            transform=a.transAxes,
                            clip_on=False,
                            color=".35",
                            lw=0.7,
                        )
                scale_label = "Nominal"
            else:
                scale_label = "Nominal (separate scale)"
            for a in (ax, lower):
                a.set_xlim(0.5, 32.5)
                a.set_xticks([1, 8, 16, 24, 32])
                a.grid(alpha=0.22, lw=0.5)
                a.tick_params(labelsize=8)
            ax.tick_params(bottom=False, labelbottom=False)
            ax.set_title(f"({'ab'[col]}) {label}")
            lower.text(
                0.98,
                0.10,
                scale_label,
                color=PALETTE["Nominal"],
                transform=lower.transAxes,
                ha="right",
                va="bottom",
                fontsize=7,
            )
            lower.set_xlabel(r"$t$")
        fig.supylabel("Log score (nat/step)", x=0.025, fontsize=10)
        fig.legend(
            [legend_handles[m] for m in METHODS],
            [legend_handles[m].get_label() for m in METHODS],
            loc="upper center",
            bbox_to_anchor=(0.53, 0.99),
            ncol=4,
            frameon=False,
            columnspacing=1.05,
            handlelength=1.7,
            fontsize=8,
        )
        fig.legend(
            handles=bound_handles,
            loc="upper center",
            bbox_to_anchor=(0.53, 0.86),
            ncol=2,
            frameon=False,
            fontsize=8,
            title=r"Analytical expected-score bounds ($\tau=1$; mean only)",
            title_fontsize=8,
        )
        if quick:
            fig.text(
                0.5,
                0.017,
                "Smoke test only: reduced sampling and smoothing",
                ha="center",
                fontsize=8,
            )
        fig.savefig(path, dpi=300)
        plt.close(fig)
    return True


def _geometry_points(item):
    typ, data = item
    if typ == "polygons":
        return np.concatenate(data)
    x, y, _, _ = data
    return np.array([[x.min(), y.min()], [x.max(), y.max()]])


def _true_blocks(system):
    """Piecewise-uniform true density as exact physical-coordinate blocks."""
    if system.noise != "P":
        return []
    law = system.noise_law
    intervals = (law.intervals - law.center) / law.scale
    determinant = np.linalg.det(system.L)
    blocks = []
    for i, j in product(range(len(intervals)), repeat=2):
        x, y = intervals[i], intervals[j]
        corners = (
            np.array([[x[0], y[0]], [x[1], y[0]], [x[1], y[1]], [x[0], y[1]]]) @ system.L.T
            + QUERY_BIAS
        )
        density = law.weights[i] * law.weights[j] / (np.ptp(x) * np.ptp(y) * determinant)
        blocks.append((corners, float(density)))
    return blocks


def _ruler(ax, span):
    """An L-shaped ruler, in the very same residual units as both axes."""
    target = span * 0.14
    exponent = 10.0 ** np.floor(np.log10(target))
    unit = max(v for v in (1, 2, 5, 10) if v * exponent <= target) * exponent
    length = unit / span
    x, y = 0.112, 0.100
    style = dict(transform=ax.transAxes, color="#263238", lw=0.65, zorder=5)
    ax.plot([x, x + length], [y, y], **style)
    ax.plot([x, x], [y, y + length], **style)
    for a in (x, x + length):
        ax.plot([a, a], [y - 0.012, y + 0.012], **style)
    ax.plot([x - 0.012, x + 0.012], [y + length, y + length], **style)
    ax.text(
        x + length / 2,
        y - 0.022,
        f"{unit:g}",
        ha="center",
        va="top",
        transform=ax.transAxes,
        fontsize=6.4,
        color="#263238",
        zorder=6,
    )
    ax.text(
        x - 0.022,
        y + length / 2,
        f"{unit:g}",
        ha="right",
        va="center",
        transform=ax.transAxes,
        fontsize=6.4,
        color="#263238",
        zorder=6,
    )


def plot_regions(figure_data, path, quick=False):
    """Figure 3: shared log-density shading, contours and 90% HDR metrics.

    Each disturbance has one square residual-coordinate scale; only KDE has
    its prescribed wider scale (S ninefold, C twofold). The density, geometry
    and metrics all come from this execution's models and numerical checks.
    """
    if not figure_data:
        return False
    cases = []
    for law, (system, samples, geometry) in figure_data.items():
        blocks = _true_blocks(system)
        peak = (
            max(d for _, d in blocks)
            if blocks
            else float(np.exp(system.noise_logpdf(np.zeros((2, 2)))[0]))
        )
        factor = 9 if law == "S3_three_blocks_v1" else 2
        common_points = [samples, np.zeros((1, 2)), *(p for p, _ in blocks)]
        common_points.extend(_geometry_points(geometry[m]) for m in METHODS if m != "KDE")
        half = 1.20 * max(
            np.max(np.abs(np.vstack(common_points))),
            np.max(np.abs(_geometry_points(geometry["KDE"]))) / factor,
        )
        cases.append((law, system, samples, geometry, blocks, peak, factor, half))
    cases.sort(key=lambda c: 0 if c[0] == "S3_three_blocks_v1" else 1)
    norm = LogNorm(vmin=min(c[5] for c in cases) * 1e-5, vmax=max(c[5] for c in cases))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_under("white")
    cmap.set_bad("white")

    with plt.rc_context(PLOT_STYLE):
        count = len(cases)
        fig = plt.figure(figsize=(7.2, 4.35 * count + 0.32))
        gs = fig.add_gridspec(
            2 * count,
            4,
            left=0.035,
            right=0.985,
            top=0.88 if count == 1 else (0.89 if quick else 0.93),
            bottom=0.19 if count == 1 else 0.106,
            hspace=0.28,
            wspace=0.15,
        )
        for row, (law, system, samples, geometry, blocks, _, factor, half) in enumerate(cases):
            metrics = geometry["metrics"]
            # Only two display grids are needed: base and widened KDE.
            grids = {}
            for span_factor in (1, factor):
                lim = half * span_factor
                if not blocks:
                    coords = np.linspace(-lim, lim, 321)
                    xx, yy = np.meshgrid(coords, coords)
                    truth = np.exp(
                        system.noise_logpdf(np.column_stack([xx.ravel(), yy.ravel()]) - QUERY_BIAS)
                    ).reshape(xx.shape)
                    grids[span_factor] = (xx, yy, np.ma.masked_less_equal(truth, 0.0))
            for index, method in enumerate(("True conditional density", *METHODS)):
                i, j = divmod(index, 4)
                ax = fig.add_subplot(gs[2 * row + i, j])
                expansion = factor if method == "KDE" else 1
                lim = half * expansion
                if blocks:
                    for polygon, density in blocks:
                        ax.add_patch(
                            Polygon(
                                polygon, facecolor=cmap(norm(density)), edgecolor="none", zorder=1
                            )
                        )
                else:
                    xx, yy, truth = grids[expansion]
                    ax.pcolormesh(
                        xx,
                        yy,
                        truth,
                        cmap=cmap,
                        norm=norm,
                        shading="auto",
                        rasterized=True,
                        zorder=1,
                    )
                if method != "True conditional density":
                    typ, data = geometry[method]
                    if typ == "polygons":
                        for poly in data:
                            ax.plot(
                                poly[:, 0], poly[:, 1], color=PALETTE[method], lw=1.05, zorder=3
                            )
                    else:
                        x, y, logs, level = data
                        ax.contour(
                            x,
                            y,
                            logs,
                            levels=[level],
                            colors=[PALETTE[method]],
                            linewidths=1.05,
                            linestyles="solid",
                            zorder=3,
                        )
                ax.scatter(
                    samples[:, 0],
                    samples[:, 1],
                    color="#B8334A",
                    marker="x",
                    linewidths=0.8,
                    s=13,
                    zorder=4,
                )
                ax.plot(0, 0, color="#7B8794", marker="+", ls="none", ms=5, mew=0.8, zorder=2)
                ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xticks=[], yticks=[])
                _ruler(ax, 2 * lim)
                if method == "True conditional density":
                    label = "S" if law == "S3_three_blocks_v1" else "C"
                    title = f"{label}: True conditional density"
                    color = "#1F2937"
                else:
                    title = method.replace("upper", "Upper").replace("lower", "Lower")
                    if expansion > 1:
                        title += rf" ($\times {expansion}$)"
                    color = PALETTE[method]
                    m = metrics[method]
                    # Place metrics outside the data rectangle to preserve contours.
                    ax.set_xlabel(
                        f"TC {100 * m['true_coverage']:.1f}%    A {m['area']:.2f}",
                        fontsize=8,
                        labelpad=3,
                    )
                ax.set_title(title, fontsize=8.7, color=color, pad=3)
                for spine in ax.spines.values():
                    spine.set_color("#52606D")
                    spine.set_linewidth(0.6)
        handles = [
            Patch(facecolor="#5B9BD5", edgecolor="none", label="True density"),
            Line2D([], [], color=PALETTE["W-upper"], lw=1.1, label="90% HDR"),
            Line2D([], [], marker="x", ls="none", color="#B8334A", label="Training residuals"),
            Line2D([], [], marker="+", ls="none", color="#7B8794", label="Origin"),
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=4,
            frameon=False,
            fontsize=8.5,
        )
        cax = fig.add_axes([0.28, 0.094 if count == 1 else 0.047, 0.47, 0.016])
        cbar = fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal"
        )
        cbar.set_label("True conditional density (log scale)", fontsize=8)
        cbar.ax.tick_params(labelsize=7)
        if quick:
            fig.text(
                0.5,
                0.94,
                "Smoke test only: reduced sampling and smoothing",
                ha="center",
                fontsize=8,
            )
        fig.savefig(path, dpi=300)
        plt.close(fig)
    return True
