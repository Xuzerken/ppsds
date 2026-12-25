"""Train-model-only 2D level-set quadrature with recorded refinement gates."""

import numpy as np
from scipy.ndimage import label


def grid_values(density, lo, hi, resolution):
    lo = np.asarray(lo)
    hi = np.asarray(hi)
    delta = (hi - lo) / resolution
    axes = [lo[j] + (np.arange(resolution) + 0.5) * delta[j] for j in range(2)]
    xx, yy = np.meshgrid(*axes, indexing="xy")
    points = np.column_stack([xx.ravel(), yy.ravel()])
    logs = np.empty(len(points))
    for start in range(0, len(points), 8192):
        logs[start : start + 8192] = density.logpdf(points[start : start + 8192])
    return axes, logs.reshape(xx.shape), float(np.prod(delta))


def hdr90(
    density,
    lo,
    hi,
    resolutions=(128, 256, 512, 1024, 2048),
    target=0.9,
    mass_tolerance=0.001,
    area_relative_tolerance=0.01,
):
    """No renormalization of truncated grid mass; all refinements retained."""
    history = []
    previous = None
    for size in resolutions:
        axes, logs, cell_area = grid_values(density, lo, hi, size)
        probabilities = np.exp(logs)
        ordered = np.sort(probabilities.ravel())[::-1]
        cumulative = np.cumsum(ordered) * cell_area
        if cumulative[-1] < target:
            history.append(
                {
                    "resolution": size,
                    "grid_mass": float(cumulative[-1]),
                    "status": "insufficient_grid_mass",
                }
            )
            continue
        index = int(np.searchsorted(cumulative, target))
        threshold = float(ordered[index])
        mask = probabilities >= threshold
        mass = float(probabilities[mask].sum() * cell_area)
        area = float(mask.sum() * cell_area)
        change = None if previous is None else abs(area - previous) / max(area, 1e-300)
        entry = {
            "resolution": size,
            "threshold": threshold,
            "log_threshold": float(np.log(threshold)),
            "grid_mass": float(probabilities.sum() * cell_area),
            "region_mass": mass,
            "area": area,
            "relative_area_change": change,
            "components_8_connected": int(label(mask, np.ones((3, 3)))[1]),
        }
        history.append(entry)
        if (
            change is not None
            and abs(entry["grid_mass"] - 1) <= mass_tolerance
            and abs(mass - target) <= 0.005
            and change <= area_relative_tolerance
        ):
            # A different, non-nested midpoint rule checks the selected threshold.
            _, check_logs, check_area = grid_values(density, lo, hi, size + 37)
            checked = np.exp(check_logs)
            checked_mask = check_logs >= np.log(threshold)
            check_mass = float(checked[checked_mask].sum() * check_area)
            checked_region_area = float(checked_mask.sum() * check_area)
            entry.update(
                independent_grid_mass=float(checked.sum() * check_area),
                independent_region_mass=check_mass,
                independent_area=checked_region_area,
            )
            if (
                abs(check_mass - target) <= 0.005
                and abs(checked_region_area - area) / area <= area_relative_tolerance
            ):
                return {
                    "status": "accepted",
                    "target_mass": target,
                    "lo": np.asarray(lo).tolist(),
                    "hi": np.asarray(hi).tolist(),
                    "history": history,
                    **entry,
                }, (axes, logs, mask)
            entry["independent_rule_rejected"] = True
        previous = area
    raise ArithmeticError("HDR refinement gates not met: " + str(history))
