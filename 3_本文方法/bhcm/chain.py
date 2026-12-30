"""Instrumented v9 maintenance chain; all budgets keep their original semantics."""
import math
import time
import numpy as np
from .vendor import gcf, maint
from .vendor.rooted_solver import solve_rooted
from .vendor.validation import validate_partition
from .metrics import zones

Checker, bits, members = maint.Checker, maint.bits, maint.members
initial = maint.initial
rebuild = maint.rebuild

def regional(a, chk, groups, deadline, tau):
    start = time.perf_counter()
    end = deadline if tau is None else min(deadline, start + tau)
    bad = [i for i, g in enumerate(groups) if not chk.legal_cluster(bits(g))]
    diag = {'n_bad': len(bad), 'n_zones': len(zones(a, groups, bad)),
            'bad_covered_by_some_union': False, 'bad_covered_within_cap': False,
            'regions_tried': 0, 'regions_solved': 0, 'complete': 0}
    if not bad:
        return None, diag
    i0 = bad[0]
    adjacent = lambda i, j: any(chk.nb[u] & bits(groups[j]) for u in groups[i])
    regions = [(i0, j) for j in range(len(groups)) if j != i0 and adjacent(i0, j)]
    triples = set()
    for i, j in regions:
        for k in range(len(groups)):
            if k not in (i, j) and (adjacent(i, k) or adjacent(j, k)):
                triples.add(tuple(sorted((i, j, k))))
    cand = [tuple(sorted(r)) for r in regions] + sorted(triples)
    cand.sort(key=lambda r: (sum(len(groups[x]) for x in r), -sum(x in bad for x in r), r))
    diag['candidate_regions'] = len(cand)
    diag['bad_covered_by_some_union'] = any(set(bad) <= set(r) for r in cand)
    diag['bad_covered_within_cap'] = any(set(bad) <= set(r) for r in cand[:8])
    for r in cand[:8]:
        rem = end - time.perf_counter()
        if rem <= 0:
            break
        nodes = sorted(v for x in r for v in groups[x])
        sub = a[np.ix_(nodes, nodes)]
        prev = [next(q for q, x in enumerate(r) if v in groups[x]) for v in nodes]
        diag['regions_tried'] += 1
        res = solve_rooted(sub, 8, 12, 3, len(r), previous=prev, timeout=min(2., rem))
        if time.perf_counter() > end:
            diag['late_solver_return'] = True
            break
        if res.groups is None:
            continue
        diag['regions_solved'] += 1
        merged = [list(g) for x, g in enumerate(groups) if x not in r] + [[nodes[q] for q in g] for g in res.groups]
        if chk.structural(merged, len(a)):
            diag['complete'] = 1
            diag['wall_s'] = time.perf_counter() - start
            return merged, diag
    diag['wall_s'] = time.perf_counter() - start
    return None, diag

class BHCMMaintainer(maint.BHCMMaintainer):
    def __init__(self, tau=0.):
        super().__init__(tau)
        self.last_stage_wall_s = {}
        self.last_regional = None

    def __call__(self, a, xy, groups, seed):
        t0 = time.perf_counter()
        deadline = t0 + 30.
        n, chk = len(a), Checker(a)
        kmin, kmax = math.ceil(n / 12), n // 8
        self.last_stage_wall_s, self.last_regional = {}, None

        def timed(name, fn, *args):
            start = time.perf_counter()
            try:
                return fn(*args)
            finally:
                self.last_stage_wall_s[name] = time.perf_counter() - start

        def finish(parts, stage):
            if parts is None:
                return None, None, stage
            gs = [sorted(int(v) for v in g) for g in parts]
            hs = [chk.best_head(g)[1] for g in gs]
            ok = validate_partition(a.astype(int), [{'members': g, 'head': h} for g, h in zip(gs, hs)], 8, 12, 3).valid
            return (gs, hs, stage) if ok and time.perf_counter() <= deadline else (None, None, stage + '_invalid')

        def legal_cols(sets):
            out = {}
            for m in sets:
                best = chk.best_head(list(m)) if chk.legal_cluster(bits(m)) else None
                if best:
                    out[tuple(sorted(m))] = best
            return out

        if groups:
            result = timed('atomic', maint.atomic, a, chk, groups, deadline)
            if result is not None:
                return finish(result, 'atomic')
        cols = timed('cached_validation', legal_cols, [tuple(sorted(g)) for g in groups or []] + list(self.cache))
        sol = timed('cached_cover', maint.cover, n, cols, groups, min(deadline, time.perf_counter() + 1.), kmin, kmax)
        if sol:
            return finish([m for m, h in sol], 'cached')
        now = time.perf_counter()
        pool = timed('fresh_growth', gcf._pool, a, xy, 8, 12, 3, seed, now, 2.75 / .55, deadline)
        cols.update(timed('fresh_validation', legal_cols, pool))
        sol = timed('fresh_cover', maint.cover, n, cols, groups, min(deadline, time.perf_counter() + 1.), kmin, kmax)
        if sol:
            return finish([m for m, h in sol], 'fresh')
        if groups and (self.tau is None or self.tau > 0):
            result, self.last_regional = timed('regional', regional, a, chk, groups, deadline, self.tau)
            if result is not None:
                return finish(result, 'regional')
        pool = timed('full_growth', gcf._pool, a, xy, 8, 12, 3, seed + 1, t0, 30., deadline)
        self._add_cache(pool)
        cols.update(timed('full_validation', legal_cols, pool))
        sol = timed('full_cover', maint.cover, n, cols, groups, min(deadline, time.perf_counter() + 8.), kmin, kmax)
        if sol:
            return finish([m for m, h in sol], 'full')
        return None, None, 'failed'
