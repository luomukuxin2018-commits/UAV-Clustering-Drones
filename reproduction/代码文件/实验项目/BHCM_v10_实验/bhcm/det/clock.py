"""Q12 virtual clock: atomic-operation costs replace every wall-clock comparison of the frozen maintenance code.

依据：Q12_确定口径复现/00_实验规划.md §2（虚拟时钟、节点上限、M2 状态映射、测量模式）与 deviations.md D3–D5。

Two modes share one call path:
- 'det'      decisions read the virtual time v (sum of op costs since start()); costs=None freezes v at 0
             (the slow-clock equivalence test). milp gets a node_limit derived from the remaining virtual time.
- 'measure'  decisions read the wall clock (frozen semantics); every charge() records the wall lap since the
             previous charge, keyed by (op, size), for the G0 fit. milp keeps the frozen wall time_limit.
Nothing in 'det' mode reads time.perf_counter for a decision; wall times are recorded only as excluded fields.
"""
import math
import time
import warnings
from types import SimpleNamespace
import numpy as np
from scipy.optimize import milp as _milp

HIGHS_SOLUTION_LIMIT = 'HiGHS Status 16'
NODE_LIMIT_MAX = 2 ** 31 - 1   # HiGHS mip_max_nodes is a 32-bit int


class CostModel:
    """cost(op, size) = form(params[op], size); forms: 'lin' a+Σb·s, 'quad' a+Σ(b·s+c·s²), 'pow' a·Π s^b."""

    def __init__(self, form, params):
        self.form, self.params, self.memo = form, params, {}

    def cost(self, op, size):
        key = (op, size)
        c = self.memo.get(key)
        if c is None:
            c = self.memo[key] = evaluate(self.form, self.params[op], size)
        return c


def evaluate(form, p, size):
    s = [float(x) for x in size]
    if form == 'lin':
        c = p[0] + sum(b * x for b, x in zip(p[1:], s))
    elif form == 'quad':
        c = p[0] + sum(p[1 + 2 * i] * x + p[2 + 2 * i] * x * x for i, x in enumerate(s))
    elif form == 'pow':
        c = p[0] * math.prod(max(x, 1.) ** b for b, x in zip(p[1:], s))
    else:
        raise ValueError(form)
    return max(0., float(c))


class Clock:
    def __init__(self, mode='det', costs=None):
        if mode not in ('det', 'measure'):
            raise ValueError(mode)
        self.mode, self.costs = mode, costs
        self.start()

    # ---------------------------------------------------------------- window
    def start(self):
        self.v = 0.
        self.ops, self.opv, self.hits, self.milps = {}, {}, {}, []
        if self.mode == 'measure':
            self.origin = self.last = time.perf_counter()

    def now(self):
        if self.mode == 'det':
            return self.v
        return time.perf_counter() - self.origin

    def charge(self, op, *size):
        if self.mode == 'det':
            if self.costs is not None:
                c = self.costs.cost(op, size)
                self.v += c
                self.opv[op] = self.opv.get(op, 0.) + c   # E2: virtual time per op (proxy-share report)
            self.ops[op] = self.ops.get(op, 0) + 1
            return
        t = time.perf_counter()
        lap = t - self.last
        self.last = t
        key = (op, size)
        r = self.ops.get(key)
        if r is None:
            self.ops[key] = [1, lap, lap * lap]
        else:
            r[0] += 1; r[1] += lap; r[2] += lap * lap

    def hit(self, name):
        self.hits[name] = self.hits.get(name, 0) + 1

    # ---------------------------------------------------------------- solver
    def milp(self, c, *, integrality, bounds, constraints, options, nnz, site):
        """options['time_limit'] = remaining time computed by the caller with self.now(), as in the frozen code."""
        nv = len(c)
        opts = dict(options)
        remain = opts.pop('time_limit')
        rec = dict(site=site, nv=int(nv), nnz=int(nnz), remain=float(remain))
        # F3(ii): the glue before the solve (SciPy-side setup) is one op in both modes; it does not shrink the
        # solver's budget, as in the frozen code (time_limit is computed by the caller before it)
        self.charge('pre_milp', nv, nnz)
        if self.mode == 'measure':
            st = time.perf_counter()
            r = self._solve(c, integrality, bounds, constraints, dict(opts, time_limit=remain))
            self.last = time.perf_counter()
            rec.update(wall=self.last - st, nodes=int(getattr(r, 'mip_node_count', 0) or 0), status=int(r.status))
            self.milps.append(rec)
            return r
        if self.costs is None:
            r = self._solve(c, integrality, bounds, constraints, opts)
            rec.update(node_limit=None, nodes=int(getattr(r, 'mip_node_count', 0) or 0), status=int(r.status))
            self.milps.append(rec)
            return r
        # F1 (critic 10-25): solve first, price by the realised outcome class.
        #   class 0 = decided in presolve (mip_node_count 0): cost root0(nv, nnz)
        #   class 1 = everything else: cost root(nv, nnz) + (nodes-1)·node(nv)
        # node_limit comes from the class-1 root; if that root alone exceeds the window the limit is 1.
        remain = max(0., remain)
        root = self.costs.cost('milp_root', (nv, nnz))
        root0 = self.costs.cost('milp_root0', (nv, nnz))
        node = max(self.costs.cost('milp_node', (nv,)), 1e-9)
        limit = 1 if root > remain else min(1 + int(math.floor((remain - root) / node)), NODE_LIMIT_MAX)
        r = self._solve(c, integrality, bounds, constraints, dict(opts, node_limit=limit))
        nodes = int(getattr(r, 'mip_node_count', 0) or 0)
        cls = 0 if nodes == 0 and r.status != 1 else 1
        price = root0 if cls == 0 else root + max(0, nodes - 1) * node
        rec.update(node_limit=limit, nodes=nodes, solver_status=int(r.status), cls=cls)
        if price > remain:
            # the realised outcome does not fit the window: the wall-clock analogue is a time-out before any result
            self.v += remain
            self.hit(site + ':over_window')
            rec.update(status=1, charged=remain, discarded=True)
            self.milps.append(rec)
            return SimpleNamespace(x=None, status=1, fun=None, mip_node_count=nodes,
                                   message='virtual time limit before the outcome (Q12)', success=False)
        if r.status == 1:
            # node limit reached = the solver used the whole remaining window (the time-limit analogue, D5)
            charged = remain
            self.hit(site + ':node_limit')
        else:
            charged = price
        self.v += charged
        rec.update(status=int(r.status), charged=charged)
        self.milps.append(rec)
        return r

    @staticmethod
    def _solve(c, integrality, bounds, constraints, options):
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Unrecognized options detected')
            r = _milp(c, integrality=integrality, bounds=bounds, constraints=constraints, options=options)
        # M2: SciPy 1.17 reports HiGHS 16 (node/solution limit) as status 4; the frozen code expects 1 for a limit
        if r.status == 4 and HIGHS_SOLUTION_LIMIT in str(r.message):
            r.status = 1
        return r

    # ---------------------------------------------------------------- measurement overhead
    @staticmethod
    def charge_overhead(n=200000, reps=5):
        """F3(i): mean wall lap of back-to-back measure-mode charges = the per-charge overhead ε that every recorded
        lap contains. Median of `reps` repetitions; subtracted from the laps (and the window walls) by calibrate.py."""
        out = []
        for _ in range(reps):
            c = Clock('measure')
            for _ in range(n):
                c.charge('eps', 1)
            k = c.ops[('eps', (1,))]
            out.append(k[1] / k[0])
        out.sort()
        return out[len(out) // 2], out

    # ---------------------------------------------------------------- records
    def record(self):
        if self.mode == 'det':
            return dict(v_s=self.v, ops=dict(self.ops), ops_v=dict(self.opv), hits=dict(self.hits), milps=list(self.milps))
        return dict(wall_window_s=self.now(),
                    ops=[[op, list(size), r[0], r[1], r[2]] for (op, size), r in self.ops.items()],
                    hits=dict(self.hits), milps=list(self.milps))
