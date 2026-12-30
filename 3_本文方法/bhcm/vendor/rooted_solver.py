# Source: 会议论文/ICCC2026/补充实验/动态补充_20261009/rooted_solver.py
# Original SHA-256: fa57e2dce9ebfad8357e94ff3b4be70c2600d5f836bb714b07c65b0b923aeb46
# Relocation only: imports made relative; source remains read-only.
"""Complete size-bounded, internally H-hop connected partition MILP.

The model has one membership, head and integer-depth variable per vertex and
cluster, and one parent variable per directed graph edge and cluster.  Every
vertex is eligible as a head.  A feasible cluster's induced BFS tree supplies a
witness, so this is a complete formulation, not a candidate-pool restriction.

SciPy's ``milp`` uses HiGHS and does not accept a MIP start.  ``previous`` sets a
Hamming-movement objective; it is not an incumbent or solver warm start.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from numbers import Integral
import re
from time import perf_counter
from typing import Iterable, Sequence
import warnings

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


@dataclass(frozen=True)
class RootedResult:
    """Outcome for this exact graph/domain, which may itself be a repair union.

    ``proven_infeasible`` only concerns the supplied graph and fixed ``k``. A
    restricted repair union cannot prove the enclosing graph infeasible.
    ``status`` is optimal, feasible, infeasible, timeout, or error.  A timeout
    without groups is unknown, never evidence of infeasibility.  Objective and
    heads are available only when a checked feasible incumbent is returned.
    """

    groups: list[list[int]] | None
    heads: list[int] | None
    status: str
    message: str
    wall_time: float
    build_time: float
    solve_time: float
    objective: float | None
    proven_infeasible: bool
    solver_status: int | None = None
    optimal: bool = False
    mip_gap: float | None = None
    mip_dual_bound: float | None = None
    mip_node_count: int | None = None
    n_variables: int = 0
    n_constraints: int = 0
    solver_attempts: int = 0
    presolve_retried: bool = False
    max_primal_violation: float | None = None
    diagnostics: tuple[str, ...] = ()
    solver: str = "scipy.optimize.milp/HiGHS"
    scipy_version: str = scipy.__version__


def _neighbors(adjacency: Sequence[Iterable[int]] | np.ndarray) -> list[list[int]]:
    """Normalize either a symmetric 0/1 matrix or neighbor lists over 0..n-1."""
    if isinstance(adjacency, np.ndarray) and adjacency.ndim != 2:
        raise ValueError("A numpy adjacency matrix must be two-dimensional")
    try:
        raw = list(adjacency)
        rows = [list(row) for row in raw]
    except TypeError as error:
        raise ValueError("adjacency must be a matrix or a sequence of neighbor lists") from error
    n = len(raw)
    is_matrix = all(len(row) == n for row in rows) and all(
        value in (0, 1, False, True) for row in rows for value in row
    )
    if isinstance(adjacency, np.ndarray) and (
        adjacency.ndim != 2 or adjacency.shape != (n, n) or not is_matrix
    ):
        raise ValueError("A numpy adjacency matrix must be square and contain only 0/1")
    if is_matrix:
        result = [{u for u, value in enumerate(row) if value} for row in rows]
    else:
        result = []
        for row in rows:
            if any(not isinstance(u, Integral) or not 0 <= u < n for u in row):
                raise ValueError("Neighbor IDs must be integers in 0..n-1")
            result.append(set(map(int, row)))
    for v, row in enumerate(result):
        if v in row:
            raise ValueError("Self-loops are not supported; clear the diagonal")
        if any(v not in result[u] for u in row):
            raise ValueError("The adjacency must describe an undirected symmetric graph")
    return [sorted(row) for row in result]


def _checked_groups(
    solution: np.ndarray,
    neighbors: list[list[int]],
    lo: int,
    hi: int,
    H: int,
    k: int,
) -> tuple[list[list[int]], list[int]] | None:
    """Induced BFS check independent of MILP parent and depth values."""
    n = len(neighbors)
    if solution.ndim != 1 or solution.size < 2 * n * k:
        return None
    memberships = solution[: n * k].reshape(n, k)
    roots = solution[n * k : 2 * n * k].reshape(n, k)
    if not np.isfinite(memberships).all() or not np.isfinite(roots).all():
        return None
    if not np.all(np.abs(memberships - np.round(memberships)) < 1e-5):
        return None
    if not np.all(np.abs(roots - np.round(roots)) < 1e-5):
        return None
    if not np.all(np.sum(memberships > 0.5, axis=1) == 1):
        return None
    groups, heads = [], []
    for c in range(k):
        members = np.flatnonzero(memberships[:, c] > 0.5).tolist()
        candidates = np.flatnonzero(roots[:, c] > 0.5).tolist()
        if not lo <= len(members) <= hi or len(candidates) != 1:
            return None
        head = candidates[0]
        allowed = set(members)
        if head not in allowed:
            return None
        depths = {head: 0}
        pending = deque([head])
        while pending:
            v = pending.popleft()
            for u in neighbors[v]:
                if u in allowed and u not in depths:
                    depths[u] = depths[v] + 1
                    pending.append(u)
        if len(depths) != len(members) or max(depths.values()) > H:
            return None
        groups.append(members)
        heads.append(head)
    return groups, heads


def _max_primal_violation(solution, matrix, lower, upper, bound_hi) -> float:
    """Check the original model, not only the solver's presolved model."""
    vector = np.asarray(solution)
    if vector.shape != (matrix.shape[1],) or not np.isfinite(vector).all():
        return float("inf")
    activity = matrix @ vector
    return max(
        0.0,
        float(np.max(np.asarray(lower) - activity)),
        float(np.max(activity - np.asarray(upper))),
        float(np.max(-vector)),
        float(np.max(vector - bound_hi)),
        float(np.max(np.abs(vector - np.round(vector)))),
    )


def solve_rooted(
    adjacency: Sequence[Iterable[int]] | np.ndarray,
    lo: int,
    hi: int,
    H: int,
    k: int,
    previous: Sequence[int] | None = None,
    timeout: float = 5.0,
) -> RootedResult:
    """Solve a complete rooted-forest MILP with fixed cluster count ``k``.

    Vertex IDs are local ``0..n-1``. ``previous``, if provided, is an n-entry
    label vector in ``0..k-1``; the objective is the number of changed labels.
    No head-order symmetry constraints are imposed in this case. Otherwise
    heads are ordered by vertex ID to break interchangeable-label symmetry.

    ``timeout`` is a total wall-clock budget: model construction is charged,
    and only remaining time is passed to HiGHS. Native solver setup and return
    processing can overrun a wall budget; this is not a hard process deadline.
    HiGHS is given one thread. If its incumbent violates the original model,
    a retry disables presolve and uses only the remaining wall-clock budget.
    Returned wall/build/solve times expose that overhead. Invalid arguments
    raise ValueError; a solver failure is an error result. SciPy/HiGHS must be
    installed, and no speed or feasibility guarantee is made under time limits.
    """
    started = perf_counter()
    for name, value in (("lo", lo), ("hi", hi), ("H", H), ("k", k)):
        if not isinstance(value, Integral):
            raise ValueError(f"{name} must be an integer")
    if lo < 1 or hi < lo or H < 0 or k < 1:
        raise ValueError("Require 1 <= lo <= hi, H >= 0, and k >= 1")
    if not np.isfinite(timeout) or timeout < 0:
        raise ValueError("timeout must be finite and nonnegative")
    deadline = started + timeout
    neighbors = _neighbors(adjacency)
    n = len(neighbors)
    old = None
    if previous is not None:
        old = list(previous)
        if len(old) != n or any(
            not isinstance(c, Integral) or not 0 <= c < k for c in old
        ):
            raise ValueError("previous must have n integer labels in 0..k-1")
    build_time = solve_time = 0.0
    n_variables = n_constraints = 0
    solver_attempts = 0
    diagnostics: list[str] = []

    def finish(status: str, message: str, **kwargs: object) -> RootedResult:
        return RootedResult(
            groups=kwargs.pop("groups", None),
            heads=kwargs.pop("heads", None),
            status=status,
            message=message,
            wall_time=perf_counter() - started,
            build_time=build_time,
            solve_time=solve_time,
            objective=kwargs.pop("objective", None),
            proven_infeasible=status == "infeasible",
            n_variables=n_variables,
            n_constraints=n_constraints,
            solver_attempts=solver_attempts,
            presolve_retried=solver_attempts > 1,
            diagnostics=tuple(diagnostics),
            **kwargs,
        )

    if k * lo > n or k * hi < n:
        build_time = perf_counter() - started
        return finish("infeasible", "Cardinality bounds exclude this fixed cluster count")
    if perf_counter() >= deadline:
        build_time = perf_counter() - started
        return finish("timeout", "Wall-clock budget exhausted before model construction")

    arcs = [(u, v) for v in range(n) for u in neighbors[v]]
    incoming: list[list[int]] = [[] for _ in range(n)]
    for a, (_, v) in enumerate(arcs):
        incoming[v].append(a)
    nk = n * k
    n_variables = 3 * nk + len(arcs) * k

    def x(v: int, c: int) -> int:
        return v * k + c

    def r(v: int, c: int) -> int:
        return nk + v * k + c

    def d(v: int, c: int) -> int:
        return 2 * nk + v * k + c

    def p(a: int, c: int) -> int:
        return 3 * nk + a * k + c

    row_indices: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    lower: list[float] = []
    upper: list[float] = []

    def add(terms: Iterable[tuple[int, float]], lb: float, ub: float) -> None:
        row = len(lower)
        for col, value in terms:
            if value:
                row_indices.append(row)
                columns.append(col)
                values.append(value)
        lower.append(lb)
        upper.append(ub)

    for v in range(n):
        add(((x(v, c), 1) for c in range(k)), 1, 1)
    for c in range(k):
        add(((x(v, c), 1) for v in range(n)), lo, hi)
        add(((r(v, c), 1) for v in range(n)), 1, 1)
        for v in range(n):
            add(((r(v, c), 1), (x(v, c), -1)), -np.inf, 0)
            add(
                [(p(a, c), 1) for a in incoming[v]]
                + [(x(v, c), -1), (r(v, c), 1)],
                0,
                0,
            )
            add(((d(v, c), 1), (x(v, c), -1), (r(v, c), 1)), 0, np.inf)
            add(((d(v, c), 1), (x(v, c), -H), (r(v, c), H)), -np.inf, 0)
        for a, (u, v) in enumerate(arcs):
            add(((p(a, c), 1), (x(u, c), -1)), -np.inf, 0)
            add(((p(a, c), 1), (x(v, c), -1)), -np.inf, 0)
            # p=1 => d[v] >= d[u]+1; M=H+1 suffices on depths 0..H.
            add(((p(a, c), H + 1), (d(u, c), 1), (d(v, c), -1)), -np.inf, H)
        if perf_counter() >= deadline:
            n_constraints = len(lower)
            build_time = perf_counter() - started
            return finish("timeout", "Wall-clock budget exhausted during model construction")
    if old is None:
        for c in range(k - 1):
            add(
                [(r(v, c), v) for v in range(n)]
                + [(r(v, c + 1), -v) for v in range(n)],
                -np.inf,
                -1,
            )

    n_constraints = len(lower)
    matrix = coo_matrix(
        (values, (row_indices, columns)), shape=(n_constraints, n_variables)
    ).tocsc()
    objective = np.zeros(n_variables)
    if old is not None:
        for v in range(n):
            for c in range(k):
                objective[x(v, c)] = c != old[v]
    bound_hi = np.ones(n_variables)
    bound_hi[2 * nk : 3 * nk] = H
    bounds = Bounds(np.zeros(n_variables), bound_hi)
    constraints = LinearConstraint(matrix, np.asarray(lower), np.asarray(upper))
    integrality = np.ones(n_variables, dtype=np.uint8)
    build_time = perf_counter() - started
    remaining = deadline - perf_counter()
    if remaining <= 0:
        return finish("timeout", "Wall-clock budget exhausted before solver invocation")
    details = {}
    backup = None
    for presolve in (True, False):
        remaining = deadline - perf_counter()
        if remaining <= 0:
            break
        solve_started = perf_counter()
        solver_attempts += 1
        try:
            # SciPy forwards threads to HiGHS, but warns because it is not a
            # public SciPy option. Suppress this one exact warning only.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=re.escape(
                        "Unrecognized options detected: {'threads'}. "
                        "These will be passed to HiGHS verbatim."
                    ) + "$",
                    category=RuntimeWarning,
                )
                result = milp(
                    c=objective,
                    integrality=integrality,
                    bounds=bounds,
                    constraints=constraints,
                    options={
                        "time_limit": remaining,
                        "mip_rel_gap": 0.0,
                        "presolve": presolve,
                        "threads": 1,
                    },
                )
        except Exception as error:
            solve_time += perf_counter() - solve_started
            diagnostics.append(f"MILP solver raised {type(error).__name__}: {error}")
            break
        solve_time += perf_counter() - solve_started
        details = {
            "solver_status": int(result.status),
            "mip_gap": getattr(result, "mip_gap", None),
            "mip_dual_bound": getattr(result, "mip_dual_bound", None),
            "mip_node_count": getattr(result, "mip_node_count", None),
        }
        if result.x is not None:
            violation = _max_primal_violation(result.x, matrix, lower, upper, bound_hi)
            details["max_primal_violation"] = violation
            checked = _checked_groups(np.asarray(result.x), neighbors, lo, hi, H, k)
            if checked is not None:
                groups, heads = checked
                movement = 0 if old is None else sum(old[v] != c for c, group in enumerate(groups) for v in group)
                backup = {"groups": groups, "heads": heads, "objective": float(movement)}
                if violation <= 1e-5:
                    return finish(
                        "optimal" if result.status == 0 else "feasible",
                        str(result.message),
                        optimal=result.status == 0,
                        **backup,
                        **details,
                    )
            diagnostics.append(
                f"Rejected solver certificate (presolve={presolve}): original-model "
                f"max violation={violation:g}; induced-BFS valid={checked is not None}"
            )
            continue
        if result.status == 2:
            if backup is not None:
                diagnostics.append("Solver infeasibility conflicts with independently valid memberships")
                break
            return finish("infeasible", str(result.message), **details)
        if result.status == 1:
            if backup is not None:
                break
            return finish("timeout", str(result.message), **details)
        diagnostics.append(f"No usable incumbent: {result.message}")
        break
    if backup is not None:
        # A rejected parent/depth certificate does not invalidate memberships
        # that independently have a valid induced BFS tree. Do not claim any
        # optimality or bound from the rejected solver result.
        details.update(mip_gap=None, mip_dual_bound=None)
        return finish(
            "feasible", "Induced-BFS validated membership; solver certificate not trusted",
            **backup, **details,
        )
    return finish(
        "error", "; ".join(diagnostics) or "No valid solver certificate before budget exhausted",
        **details,
    )
