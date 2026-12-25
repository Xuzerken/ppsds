"""Finite-support W1 transport attacks with splittable source masses."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist


def _highs_attack(source, support, log_scores, epsilon):
    source, support, log_scores = map(np.asarray, (source, support, log_scores))
    n, j = len(source), len(support)
    if epsilon < 0 or not np.isfinite(log_scores).all():
        raise ValueError("Invalid attack budget or objective.")
    costs = cdist(source, support)
    rows = csr_matrix((np.ones(n*j), (np.repeat(np.arange(n), j), np.arange(n*j))), shape=(n, n*j))
    result = linprog(np.tile(log_scores, n), A_ub=csr_matrix(costs.reshape(1, -1)),
                     b_ub=[epsilon], A_eq=rows, b_eq=np.full(n, 1/n),
                     bounds=(0, None), method="highs")
    if not result.success:
        raise ArithmeticError(f"Transport LP failed: {result.message}")
    transport = result.x.reshape(n, j)
    probabilities = transport.sum(axis=0)
    cost = float(np.sum(transport * costs))
    row_error = float(np.max(np.abs(transport.sum(axis=1) - 1/n)))
    if transport.min() < -1e-10 or row_error > 1e-8 or cost > epsilon + 1e-8*max(1, epsilon):
        raise ArithmeticError("Transport feasibility check failed.")
    return {"support": support, "transport": transport, "probabilities": probabilities,
            "transport_cost": cost, "row_mass_error": row_error,
            "objective": float(probabilities @ log_scores), "epsilon_adv": epsilon,
            "status": "finite_support_optimal", "original_global_gap": None,
            "message": result.message}


def _clarabel_attack(source, support, log_scores, epsilon,
                     *, interior_guard_scale=1.0, solver_tolerance=1e-10,
           max_iterations=500):
    """Solve the guarded W1 transport LP used by the historical benchmark."""
    import cvxpy as cp

    source, support, score = map(lambda a: np.asarray(a, float),
                                 (source, support, log_scores))
    n, j = len(source), len(support)
    if score.shape != (j,):
        raise ValueError('Expected one finite score per support point')
    if epsilon <= 0 or not np.isfinite(np.r_[source.ravel(),support.ravel(),score]).all():
        raise ValueError('Finite inputs and positive budget required')
    costs = cdist(source, support)
    if not np.all(costs.min(axis=1) == 0):
        raise ValueError('Every empirical source must belong to the candidate set')
    if not (0 < interior_guard_scale <= 1 and 0 < solver_tolerance <= 1e-6):
        raise ValueError('Invalid frozen numerical policy')
    guard = min(epsilon/1000, 5e-8*max(1.0,epsilon))*interior_guard_scale
    t = cp.Variable((n,j), nonneg=True)
    if not np.isfinite(costs).all():
        raise ArithmeticError("Nonfinite transport cost matrix.")
    # Express the sums as linear maps. CVXPY 1.7 otherwise reduces
    # uninitialized arrays during symbolic shape inference.
    p = np.ones(n) @ t
    rows = t @ np.ones(j)
    total_cost = costs.ravel(order="F") @ cp.vec(t, order="F")
    constraints = [rows == 1/n, total_cost <= epsilon-guard]
    shift, scale = float(score.max()), max(1.0,float(np.ptp(score)))
    normalized = (score-shift)/scale
    problem = cp.Problem(cp.Minimize(p@normalized),constraints)
    problem.solve(solver='CLARABEL',tol_gap_abs=solver_tolerance,
                  tol_gap_rel=solver_tolerance,tol_feas=solver_tolerance,
                  max_iter=max_iterations)
    if problem.status not in ('optimal','optimal_inaccurate'):
        raise ArithmeticError(f'Finite W1 LP rejected: {problem.status}')
    raw = np.asarray(t.value,float)
    if not np.isfinite(raw).all() or raw.min() < -1e-9:
        raise ArithmeticError('Invalid raw transport')
    repaired = np.maximum(raw,0)
    if np.any(repaired.sum(axis=1)<=0):
        raise ArithmeticError('Zero source-row mass')
    repaired /= n*repaired.sum(axis=1,keepdims=True)
    q = repaired.sum(axis=0)
    eta = max(0.0,float(constraints[1].dual_value))
    # This independently reconstructed dual is feasible for the original budget.
    a = np.min(normalized[None,:]+eta*costs,axis=1)
    coefficient = normalized[None,:]+eta*costs-a[:,None]
    lower = float((a.mean()-eta*epsilon)*scale+shift)
    objective = float(q@score)
    raw_objective = float(problem.value)*scale+shift
    cost = float(np.sum(repaired*costs))
    row = float(np.max(abs(repaired.sum(axis=1)-1/n)))
    gap = objective-lower
    change = abs(objective-raw_objective)
    if not np.isfinite([lower,objective,cost,row,gap,change]).all() or (
        cost>epsilon+1e-8 or row>1e-10 or gap>1e-5 or gap< -1e-7
        or change>1e-5 or coefficient.min()< -1e-10
    ):
        raise ArithmeticError(f'W1 LP audit failed: cost={cost}, eps={epsilon}, gap={gap}, repair={change}')
    audit = dict(solver='CLARABEL',solver_status=problem.status,
                 original_class_primal_dual_gap=gap,
                 original_class_lp_dual_lower_bound=lower,
                 dual_eta=eta*scale,dual_a=(a*scale+shift).tolist(),
                 raw_solver_objective=raw_objective,repaired_objective=objective,
                 objective_shift=shift,positive_objective_scale=scale,
                 objective_roundoff_change=change,inner_budget_guard=guard,
                 row_mass_error=row,transport_cost=cost,
                 roundoff_transport_change_inf=float(abs(raw-repaired).max()),
                 empirical_zero_cost_feasible=True,moment_constraints=False,
                 solver_tolerance=solver_tolerance,max_iterations=max_iterations,
                 interior_guard_scale=interior_guard_scale,
                 iterations=int(problem.solver_stats.num_iters))
    return dict(support=support, transport=repaired,probabilities=q,objective=objective,
                transport_cost=cost,row_mass_error=row,
                w1_only_audit=audit,common_moment_audit=audit, epsilon_adv=epsilon,
                status="finite_support_optimal", original_global_gap=None, message=problem.status)


def transport_attack(source, support, log_scores, epsilon, *, backend="highs",
                     interior_guard_scale=1.0, solver_tolerance=1e-10,
                     max_iterations=500):
    """Minimize expected log score over an empirical W1 ball on finite support.

    Both backends allow each empirical atom to split mass. The default SciPy
    HiGHS solver has no interior budget guard. CLARABEL reproduces the guarded,
    scaled LP of the paper experiment and imports cvxpy only at call time.
    No claim of optimality over unrestricted support is made.
    """
    source, support, log_scores = map(lambda a: np.asarray(a, dtype=float),
                                      (source, support, log_scores))
    if (source.ndim != 2 or support.ndim != 2 or len(source) == 0
            or len(support) == 0 or source.shape[1] == 0
            or source.shape[1] != support.shape[1]
            or log_scores.shape != (len(support),)
            or not np.isfinite(source).all() or not np.isfinite(support).all()
            or not np.isfinite(log_scores).all()
            or not np.isfinite(epsilon) or epsilon < 0):
        raise ValueError("Finite, dimension-compatible source, support, scores and budget required.")
    if backend == "highs":
        return _highs_attack(source, support, log_scores, epsilon)
    if backend == "clarabel":
        return _clarabel_attack(source, support, log_scores, epsilon,
                                interior_guard_scale=interior_guard_scale,
                                solver_tolerance=solver_tolerance,
                                max_iterations=max_iterations)
    raise ValueError("Backend must be highs or clarabel.")
