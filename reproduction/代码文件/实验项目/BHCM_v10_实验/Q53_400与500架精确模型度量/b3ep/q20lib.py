"""Text copy from Q20_A4簇头统一分配/q20lib.py. Nodes unchanged; imports relocated."""
import math, time, warnings
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

from . import q14lib as lib
from bhcm import root_indexed as ri
from bhcm.maintenance2 import Model
from bhcm.vendor import internal_multistart as im


W = lib.W


NODE_LIMIT = 500


NEAR = 20


ROUNDS = 5


def cpu():
    return time.process_time()


class _WallStop:
    """alg1_a4._WallStop copied."""
    def __init__(self, phase, attempts):
        self.phase = phase; self.attempts = attempts; self.stopped = False

    def due(self, units):
        if units >= self.attempts or time.perf_counter() >= self.phase: self.stopped = True; return ['end']
        return []

    def done(self):
        return self.stopped


class Dist:
    """Whole-graph BFS distances, computed on first use and cached (counted in W['E'])."""
    def __init__(self, nb):
        self.nb = nb; self.n = len(nb); self.cache = {}

    def __call__(self, s):
        if s not in self.cache: self.cache[s] = lib.bfs_dist(self.nb, self.n, s)
        return self.cache[s]


def assign_rule(nb, centers, dist, L, U, H, node_limit=NODE_LIMIT):
    """min sum d(v, c_j) s.t. each UAV in one cluster, centre in its own, sizes in [L, U], d <= H, shortest-path rule."""
    n = len(nb); k = len(centers); ds = [dist(c) for c in centers]
    pairs = [(v, j) for j in range(k) for v in range(n) if 0 <= ds[j][v] <= H]
    covered = set(v for v, _ in pairs)
    if len(covered) < n: return dict(status='uncovered', uncovered=n - len(covered), nv=len(pairs), nnz=0, nodes=0)
    col = {p: i for i, p in enumerate(pairs)}; nv = len(pairs); rows, cols, vals = [], [], []
    for idx, (v, j) in enumerate(pairs):
        rows += [v, n + j]; cols += [idx, idx]; vals += [1., 1.]
    r = n + k; n_rule = 0
    for idx, (v, j) in enumerate(pairs):
        d = ds[j][v]
        if d == 0: continue
        rows.append(r); cols.append(idx); vals.append(1.)
        for u in nb[v]:
            if ds[j][u] == d - 1: rows.append(r); cols.append(col[(u, j)]); vals.append(-1.)
        r += 1; n_rule += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    lo = np.r_[np.ones(n), np.full(k, L), np.full(n_rule, -np.inf)]; hi = np.r_[np.ones(n), np.full(k, U), np.zeros(n_rule)]
    lb = np.zeros(nv); ub = np.ones(nv)
    for j, c in enumerate(centers): lb[col[(c, j)]] = 1
    cost = np.array([ds[j][v] for v, j in pairs], float)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected')
        res = milp(cost, integrality=np.ones(nv), bounds=Bounds(lb, ub), constraints=LinearConstraint(A, lo, hi),
                   options=dict(node_limit=node_limit, disp=False, presolve=True, mip_rel_gap=0., threads=1))
    # threads=1 as in Model.solve: HiGHS fixes its thread pool at the first call in a process, and a later call asking
    # for a different thread count fails with status 'Not Set' (found by test_q20 T3 after T1)
    nodes = int(getattr(res, 'mip_node_count', 0) or 0)
    W['M'] += A.nnz; W['Q'] += max(nodes, 1) * nv
    out = dict(status=int(res.status), nodes=nodes, nv=nv, nnz=int(A.nnz), rows=int(r))
    if res.x is None: return out
    x = res.x; v = A @ x
    if not (np.all(np.abs(x - np.rint(x)) <= 1e-6) and np.all(v >= lo - 1e-6) and np.all(v <= hi + 1e-6)):
        out['status'] = 'bad_x'; return out
    groups = [[] for _ in range(k)]
    for idx, (vv, j) in enumerate(pairs):
        if x[idx] > .5: groups[j].append(vv)
    out['groups'] = groups; out['objective'] = int(round(float(cost @ x)))
    return out


def s1(nb, centers, dist, L, U, H, t0, rounds=ROUNDS, floor=None, timeline=None, tag='S1'):
    """Assign, re-pick heads with center(), reassign with the new heads while they change (at most `rounds` assignments).
    Returns the best legal partition (or None) and a per-round log; timeline gets (cpu since t0, K, J) on improvement."""
    best = None; log = []; heads = list(centers)
    for rnd in range(rounds):
        res = assign_rule(nb, heads, dist, L, U, H)
        rec = {k: res[k] for k in ('status', 'nodes', 'nv', 'nnz', 'rows', 'uncovered', 'objective') if k in res}
        if 'groups' not in res:
            rec['cpu'] = round(cpu() - t0, 4); log.append(rec); break
        parts = [sorted(g) for g in res['groups']]; cs = [lib.center(nb, m, H) for m in parts]
        assert all(x is not None for x in cs), 'shortest-path rule produced an illegal cluster'
        J = sum(x[0] for x in cs); new = [x[1] for x in cs]; rec.update(J=J, heads_changed=sum(a != b for a, b in zip(heads, new)))
        if best is None or J < best['J']:
            best = dict(K=len(parts), J=J, partition=[dict(members=m, head=x[1]) for m, x in zip(parts, cs)], round=rnd)
            if timeline is not None: timeline.append(dict(cpu=round(cpu() - t0, 4), K=best['K'], J=J, source=tag))
        rec['cpu'] = round(cpu() - t0, 4); log.append(rec)
        if new == heads or (floor is not None and J <= floor(len(parts))): break
        heads = new
    return best, log


def near_centers(nb, miss, dist):
    """Heads of the legal blocks; for each bad block the UAV minimising (max, sum) whole-graph hops to the block, then id."""
    out = []
    for m, h in zip(miss['parts'], miss['heads']):
        if h is not None: out.append(h); continue
        best = None
        for v in m:
            d = dist(v); key = (max(d[u] for u in m), sum(d[u] for u in m), v)
            if min(d[u] for u in m) < 0: continue
            if best is None or key < best: best = key
        if best is None: best = (0, 0, min(m))         # block spans graph components: fall back to its smallest id
        out.append(best[2])
    return out


class _NodeLimitModel(Model):
    def solve(self, c, ub, deadline, integrality=None):
        """bhcm.maintenance2.Model.solve with options node_limit=NODE_LIMIT; time_limit only when the deadline is finite."""
        mat = self.matrix(); opts = {'node_limit': NODE_LIMIT, 'mip_rel_gap': 0., 'presolve': True, 'threads': 1}
        if math.isfinite(deadline):
            remain = deadline - time.perf_counter()
            if remain <= 0: return None
            opts['time_limit'] = remain
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Unrecognized options detected')
            r = milp(np.asarray(c, float), integrality=np.ones(self.n) if integrality is None else integrality,
                     bounds=Bounds(np.zeros(self.n), ub), constraints=LinearConstraint(mat, self.lo, self.hi), options=opts)
        if r.x is not None:
            v = mat @ r.x
            ints = np.ones(self.n, dtype=bool) if integrality is None else np.asarray(integrality, dtype=bool)
            good = np.isfinite(r.x).all() and np.all(r.x >= -1e-6) and np.all(r.x <= np.asarray(ub) + 1e-6) and np.all(v >= np.asarray(self.lo) - 1e-5) and np.all(v <= np.asarray(self.hi) + 1e-5) and np.all(np.abs(r.x[ints] - np.rint(r.x[ints])) <= 1e-5)
            if not good: r.x = None
        return r


def solve_rooted_nl(a, lo, hi, H, k, optimize_hops, timeout=None):
    """timeout (s, wall from the call start, covers build and solve) is None for no time limit."""
    saved = ri.Model; ri.Model = _NodeLimitModel
    try:
        return ri.solve_rooted(a, lo, hi, H, k, timeout, optimize_hops)
    finally:
        ri.Model = saved
