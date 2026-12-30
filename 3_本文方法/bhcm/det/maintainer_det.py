"""Q12 copy of bhcm/maintenance2.py (SHA-256 cbf75231…6d50): Model.solve, cover, atomic (gamma>0), BHCMMaintainer.

Changes as in gcf_det: clk.now() for every wall read, clk.charge after work, clk.hit at truncations, milp via clk.milp.
Scope (Q6 Repair/MS, D1 Full/Gate): tau=0 (asserted; the regional stage is skipped as in the frozen code) and
exact_matching=True (asserted). The cache semantics are unchanged: one instance keeps its cache across calls
(controller_q reuses it); multisite builds a new instance per region.
"""
import itertools, math, time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from .. import maintenance2
from ..vendor import maint
from ..vendor.validation import validate_partition
from ..metrics import migration
from . import gcf_det, maint_det
bits, members = maint.bits, maint.members


class Checker(maintenance2.Checker):
    """maintenance2.Checker; legal_cluster cache misses and best_head calls are charged to the clock."""
    def __init__(self, a, L, U, H, clk):
        super().__init__(a, L, U, H); self.clk = clk
    def legal_cluster(self, m):
        if m not in self.cache:
            self.cache[m] = self.L <= m.bit_count() <= self.U and any(self.ecc(m, h) <= self.H for h in members(m))
            self.clk.charge('legal_miss', m.bit_count())
        return self.cache[m]
    def best_head(self, g):
        r = super().best_head(g)
        self.clk.charge('bh_m2', len(g))
        return r


def critical(clk, a, g, H):
    out = maintenance2.critical(a, g, H)
    sub = a[np.ix_(g, g)]
    clk.charge('critical', len(g), int(np.count_nonzero(np.triu(sub, 1))))
    return out


class Model(maintenance2.Model):
    def solve(self, clk, c, ub, deadline, site, integrality=None):
        mat = self.matrix()
        clk.charge('cover_build', len(self.v))
        remain = deadline - clk.now()
        if remain <= 0:
            clk.hit(site + ':before_solve'); return None
        r = clk.milp(np.asarray(c, float), integrality=np.ones(self.n) if integrality is None else integrality,
                     bounds=Bounds(np.zeros(self.n), ub), constraints=LinearConstraint(mat, self.lo, self.hi),
                     options={'time_limit': remain, 'mip_rel_gap': 0., 'presolve': True, 'threads': 1}, nnz=len(self.v), site=site)
        if r.x is not None:
            v = mat @ r.x
            ints = np.ones(self.n, dtype=bool) if integrality is None else np.asarray(integrality, dtype=bool)
            good = np.isfinite(r.x).all() and np.all(r.x >= -1e-6) and np.all(r.x <= np.asarray(ub) + 1e-6) and np.all(v >= np.asarray(self.lo) - 1e-5) and np.all(v <= np.asarray(self.hi) + 1e-5) and np.all(np.abs(r.x[ints] - np.rint(r.x[ints])) <= 1e-5)
            if not good: r.x = None
        return r


def cover(clk, a, cols, current, deadline, kmin, kmax, lam=1., gamma=0., H=3, U=12, site='cover'):
    if not cols or clk.now() >= deadline:
        if cols: clk.hit(site + ':entry')
        return None
    n = len(a); items = list(cols.items()); m = len(items); cur = [set(g) for g in current or []]
    pairs = [(i, j, len(g & set(v))) for i, g in enumerate(cur) for j, (v, _) in enumerate(items) if g & set(v)]
    clk.charge('cover_pairs', len(cur) * m)
    model = Model(m + len(pairs)); cost = np.zeros(model.n); ub = np.ones(model.n)
    inc = [[] for _ in range(n)]
    for j, (g, (hop, head)) in enumerate(items):
        for v in g: inc[v].append((j, 1))
        cost[j] = hop + gamma * critical(clk, a, g, H) if gamma else hop
        clk.charge('cover_col', len(g))
        if clk.now() >= deadline:
            clk.hit(site + ':columns'); return None
    for terms in inc: model.row(terms, 1, 1)
    model.row([(j, 1) for j in range(m)], kmin, kmax)
    oldrows = [[] for _ in cur]; newrows = [[(j, -1)] for j in range(m)]
    weight = 1 + n * H + gamma * n * (U - 1) / 2 if lam == 'inf' else float(lam)
    for p, (i, j, ov) in enumerate(pairs):
        q = m + p; cost[q] = -weight * ov; oldrows[i].append((q, 1)); newrows[j].append((q, 1))
    for terms in oldrows: model.row(terms, hi=1)
    for terms in newrows: model.row(terms, hi=0)
    r = model.solve(clk, cost, ub, deadline, site)
    if r is None or r.x is None: return None
    return [list(g) for j, (g, _) in enumerate(items) if r.x[j] > .5]


def atomic(clk, a, chk, groups, deadline, gamma=0., cap=50000):
    stop = min(deadline, clk.now() + .5); seen = set(); tried = 0; best = None; bestval = math.inf
    stack = [[bits(g) for g in groups]]
    k, n = len(groups), len(a)
    while stack and tried < cap and clk.now() < stop:
        cur = stack.pop(); key = tuple(sorted(cur))
        if key in seen:
            clk.charge('atomic_pop', k, n)
            continue
        seen.add(key)
        bad = {i for i, m in enumerate(cur) if not chk.legal_cluster(m)}
        if not bad:
            gs = [members(m) for m in cur]
            if not gamma: return gs
            val = gamma * sum(critical(clk, a, g, chk.H) for g in gs) + migration(groups, gs, len(a))
            if val < bestval: bestval = val; best = gs
            clk.charge('atomic_pop', k, n)
            continue
        pairs = [(i, j) for i in range(len(cur)) for j in range(i + 1, len(cur)) if (i in bad or j in bad) and any(chk.nb[v] & cur[j] for v in members(cur[i]))]
        pairs.sort(key=lambda x: (-sum(i in bad for i in x), x))
        clk.charge('atomic_iter', k, n)
        continuations = []
        for mv in range(1, 5):
            for i, j in pairs:
                left, right = members(cur[i]), members(cur[j]); union = cur[i] | cur[j]
                for p in range(3):
                    q = mv - p
                    if not 0 <= q <= 2 or not (chk.L <= len(left) - p + q <= chk.U and chk.L <= len(right) - q + p <= chk.U): continue
                    for rem in itertools.combinations(left, p):
                        keep = cur[i] ^ bits(rem)
                        for add in itertools.combinations(right, q):
                            tried += 1
                            clk.charge('atomic_try', k, n)
                            if clk.now() >= stop:
                                clk.hit('atomic:stop'); return best
                            if tried > cap:
                                clk.hit('atomic:cap'); return best
                            nl = keep | bits(add); nr = union ^ nl
                            if chk.legal_cluster(nl) and chk.legal_cluster(nr):
                                nxt = cur[:]; nxt[i] = nl; nxt[j] = nr
                                if not gamma:
                                    stack = [nxt]; break
                                if len(bad - set((i, j))) == 0:
                                    gs = [members(m) for m in nxt]
                                    val = gamma * sum(critical(clk, a, g, chk.H) for g in gs) + migration(groups, gs, len(a))
                                    if val < bestval: best = gs; bestval = val
                                else: continuations.append(nxt)
                        else: continue
                        break
                    else: continue
                    break
                else: continue
                break
            else: continue
            break
        if gamma: stack.extend(reversed(continuations))
    if stack and tried < cap and not clk.now() < stop: clk.hit('atomic:stop')
    if stack and tried >= cap: clk.hit('atomic:cap')
    return best


class BHCMMaintainer(maint.BHCMMaintainer):
    def __init__(self, clk, tau=0., lam=1., gamma=0., exact_matching=False, regional_mode='single', relative_cutoff=False, L=8, U=12, H=3, budget=30.):
        if tau != 0:
            raise ValueError('Q12 covers tau=0 only (the regional stage is skipped)')
        if not exact_matching or relative_cutoff:
            raise ValueError('Q12 covers exact_matching=True, relative_cutoff=False only')
        super().__init__(tau); self.lam = lam; self.gamma = gamma; self.exact_matching = exact_matching; self.regional_mode = regional_mode; self.relative_cutoff = relative_cutoff
        self.L = L; self.U = U; self.H = H; self.budget = budget; self.last_stage_wall_s = {}; self.last_stage_v_s = {}; self.last_regional = None
        self.clk = clk

    def __call__(self, a, xy, groups, seed):
        clk = self.clk
        t0 = clk.now(); deadline = t0 + self.budget; n = len(a); chk = Checker(a, self.L, self.U, self.H, clk)
        clk.charge('setup', n)
        self.last_stage_wall_s = {}; self.last_stage_v_s = {}; self.last_regional = None
        def timed(name, fn, *args):
            st = time.perf_counter(); sv = clk.now()
            try: return fn(*args)
            finally:
                self.last_stage_wall_s[name] = time.perf_counter() - st
                self.last_stage_v_s[name] = clk.now() - sv
        def finish(gs, stage):
            hs = [chk.best_head(g)[1] for g in gs]
            ok = validate_partition(a, [{'members': g, 'head': h} for g, h in zip(gs, hs)], self.L, self.U, self.H).valid
            clk.charge('validate', n)
            if ok and not clk.now() <= deadline: clk.hit('finish:deadline')
            return (gs, hs, stage) if ok and clk.now() <= deadline else (None, None, stage + '_invalid')
        def legal(sets, tag):
            out = {}
            for g in sets:
                if clk.now() >= deadline:
                    clk.hit(tag + ':deadline'); break
                m = tuple(sorted(g))
                if chk.legal_cluster(bits(m)): out[m] = chk.best_head(m)
                clk.charge('legal_item', len(m))
            return out
        def solve(cols, sec, site):
            stop = min(deadline, clk.now() + sec)
            return cover(clk, a, cols, groups, stop, math.ceil(n / self.U), n // self.L, self.lam, self.gamma, self.H, self.U, site)
        if groups:
            if self.gamma == 0 and (self.L, self.U, self.H) == (8, 12, 3): gs = timed('atomic', maint_det.atomic, clk, a, chk, groups, deadline)
            else: gs = timed('atomic', atomic, clk, a, chk, groups, deadline, self.gamma)
            if gs: return finish(gs, 'atomic')
        cols = timed('cached_validation', legal, [tuple(g) for g in groups or []] + list(self.cache), 'cached_validation')
        gs = timed('cached_cover', solve, cols, 1., 'cached_cover')
        if gs: return finish(gs, 'cached')
        st = clk.now(); pool = timed('fresh_growth', gcf_det._pool, clk, a, xy, self.L, self.U, self.H, seed, st, 2.75 / .55, deadline, 'fresh_pool')
        cols.update(timed('fresh_validation', legal, pool, 'fresh_validation')); gs = timed('fresh_cover', solve, cols, 1., 'fresh_cover')
        if gs: return finish(gs, 'fresh')
        assert not (groups and self.tau > 0)
        st = t0
        budget = self.budget
        pool = timed('full_growth', gcf_det._pool, clk, a, xy, self.L, self.U, self.H, seed + 1, st, budget, deadline, 'full_pool')
        self._add_cache(pool); cols.update(timed('full_validation', legal, pool, 'full_validation')); gs = timed('full_cover', solve, cols, 8., 'full_cover')
        if gs: return finish(gs, 'full')
        return None, None, 'failed'
