"""Two-dimensional maximum-kernel integration by layer-cake geometry.

At log-density level l, the superlevel set is a union of disks
with radii R_i + (s_i-l)/lambda for s_i >= l. Its area and moments
are integrated over levels. This evaluates the unsmoothed kernel,
including flat-topped plateaus and exact positive-measure ties,
without replacing maxima with log-sum-exp.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad_vec

_TWO_PI = 2 * np.pi
_NODES, _WEIGHTS = leggauss(12)


class _DiskGeometry:
    def __init__(self, centers):
        self.centers = np.asarray(centers, float)
        diff = self.centers[None, :, :] - self.centers[:, None, :]
        self.distances = np.linalg.norm(diff, axis=2)
        self.angles = np.mod(np.arctan2(diff[:, :, 1], diff[:, :, 0]), _TWO_PI)

    def _arc_intervals(self, i, radii, active, priorities):
        r = radii[i]
        hidden = []
        for j in active:
            if i == j or radii[j] <= 0:
                continue
            R, d = radii[j], self.distances[i, j]
            # Identical boundaries select a deterministic winner consistent
            # with the plateau order, so a mass derivative is a subgradient.
            if d == 0:
                if R > r or (R == r and priorities[j] < priorities[i]):
                    return []
                continue
            if d + r <= R:
                return []
            if d >= r + R or d + R <= r:
                continue
            angle = self.angles[i, j]
            cosine = np.clip((d*d + (r-R)*(r+R)) / (2*d*r), -1.0, 1.0)
            span = np.arccos(cosine)
            lo, hi = angle - span, angle + span
            if lo < 0:
                hidden.extend(((0.0, hi), (lo + _TWO_PI, _TWO_PI)))
            elif hi > _TWO_PI:
                hidden.extend(((lo, _TWO_PI), (0.0, hi - _TWO_PI)))
            else:
                hidden.append((lo, hi))
        visible, end = [], 0.0
        for lo, hi in sorted(hidden):
            if lo > end:
                visible.append((end, lo))
            end = max(end, hi)
        if end < _TWO_PI:
            visible.append((end, _TWO_PI))
        return visible

    def fields(self, radii, active, priorities, moments=False):
        """Area, exposed circumferences, and optionally raw spatial moments."""
        exposed = np.zeros(len(self.centers))
        result = np.zeros(6 if moments else 1)
        for i in active:
            r = radii[i]
            if r <= 0:
                continue
            cx, cy = self.centers[i]
            for a, b in self._arc_intervals(i, radii, active, priorities):
                exposed[i] += r * (b-a)
                result[0] += 0.5 * r * (
                    r*(b-a) + cx*(np.sin(b)-np.sin(a)) - cy*(np.cos(b)-np.cos(a))
                )
                if not moments:
                    continue
                # Green's theorem on positively oriented exposed arcs.
                # Trigonometric polynomials up to degree four are integrated
                # on short panels with a 12-point Gaussian quadrature rule.
                cuts = np.linspace(a, b, max(2, int(np.ceil((b-a)/(np.pi/2)))+1))
                widths = np.diff(cuts) / 2
                theta = ((cuts[1:] + cuts[:-1])[:, None] / 2
                         + widths[:, None]*_NODES).ravel()
                weights = (widths[:, None]*_WEIGHTS).ravel()
                co, si = np.cos(theta), np.sin(theta)
                x, y = cx + r*co, cy + r*si
                dy, minus_dx = r*co, r*si
                result[1:] += np.array([
                    weights @ (x*x*dy/2), weights @ (y*y*minus_dx/2),
                    weights @ (x*x*x*dy/3), weights @ (x*x*y*dy/2),
                    weights @ (y*y*y*minus_dx/3),
                ])
        if result[0] < -1e-10:
            raise ArithmeticError("Invalid disk-union area.")
        result[0] = max(0.0, result[0])
        return result, exposed


def integrate_exact_2d(centers, radii, lam, s, *, moments=False, rtol=1e-8,
                       max_subdivisions=10000, alternate_rule=False):
    """Integrate the mass and a convex subgradient of the maximum envelope.

    Returned fields match the 1D exact integration and the smooth integrators:
    mass, lambda derivative, one derivative per intercept, and raw spatial
    moments when requested. A geometry-independent rescaling is caller-owned.
    """
    geometry = _DiskGeometry(centers)
    n = len(centers)
    shift = float(np.max(s))
    thresholds = shift-s
    priority_order = np.argsort(thresholds, kind="stable")
    priorities = np.empty(n, dtype=int)
    priorities[priority_order] = np.arange(n)
    # Endpoints where disks enter and pairwise external tangency occurs.
    # At these levels the area is continuous except for nonzero plateaus.
    cuts = list(np.unique(thresholds))
    for i in range(n):
        for j in range(i):
            q = (lam*(geometry.distances[i, j]-radii[i]-radii[j])
                 + thresholds[i]+thresholds[j])/2
            if q > max(thresholds[i], thresholds[j]):
                cuts.append(q)
    cuts = sorted(set(float(q) for q in cuts if q < 745))

    # Avoid evaluating the union twice just to preserve area when moments
    # are requested. Both gradient and moment fields are integrated jointly.
    def integrand(q):
        if q >= 745:
            return np.zeros(n+2+(6 if moments else 0))
        active = priority_order[thresholds[priority_order] <= q]
        rr = radii + (q-thresholds)/lam
        area_moments, exposed = geometry.fields(rr, active, priorities, moments)
        area = area_moments[0]
        dr_ds = exposed/lam
        dr_dlam = -exposed*np.maximum(q-thresholds, 0)/lam**2
        if moments:
            _, mx, my, mxx, mxy, myy = area_moments
            raw = np.r_[mx, my, mxx, mxy, mxy, myy]
        else:
            raw = []
        return np.exp(-q)*np.r_[area, dr_dlam.sum(), dr_ds, raw]

    # Scale the absolute tolerance by the mass of one normalized-height disk.
    i = int(np.argmax(s))
    mass_floor = np.pi*(radii[i]**2 + 2*radii[i]/lam + 2/lam**2)
    val, error, info = quad_vec(integrand, 0.0, np.inf, points=cuts,
                                epsabs=rtol*mass_floor*0.02, epsrel=rtol,
                                quadrature="gk21" if alternate_rule else "gk15",
                                limit=max_subdivisions, full_output=True)
    if not info.success:
        raise ArithmeticError(f"2D layer-cake quadrature failed: {info.message}")

    # A positive-radius plateau introduces a jump in superlevel-set area
    # at q_i; shifting the intercept differentiates that jump. For tied
    # plateaus the sequential area increments assign overlap deterministically.
    present = []
    for i in priority_order:
        if thresholds[i] >= 745:
            continue
        rr = radii + (thresholds[i]-thresholds)/lam
        if radii[i] > 0:
            before, _ = geometry.fields(rr, present, priorities)
            after, _ = geometry.fields(rr, present+[i], priorities)
            val[2+i] += np.exp(-thresholds[i])*max(0.0, after[0]-before[0])
        present.append(i)
    if not np.isfinite(val).all() or val[0] <= 0:
        raise ArithmeticError("Invalid layer-cake integral.")
    # Intercept derivatives must sum to the mass by shift invariance. This
    # is an independent check on the boundary and plateau contributions.
    if abs(val[2:n+2].sum()/val[0]-1) > 20*rtol:
        raise ArithmeticError("Layer-cake subgradient violates shift invariance.")
    return val, shift, float(error)