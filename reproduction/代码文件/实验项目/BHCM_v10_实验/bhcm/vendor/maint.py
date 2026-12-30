# Source: 会议论文/ICCC2026/补充实验/动态补充_20261009/maint.py
# Original SHA-256: 2bfe08f68512bdbecbe2357cdb26e27e9e7e2c8acad712fc1fb61bb8c4c5c94c
# Relocation only: imports made relative; source remains read-only.
"""Membership-repair policies for the v10 dynamic study (re-implementation).

bhcm_chain   BHCM maintenance with tau=0: atomic pair repair (0.5 s) -> cached
             cover (1 s) -> fresh growth (2.75 s) + cover (1 s) -> full growth
             (until t0+0.55B) + cover (<=8 s), all under one deadline t0+B.
recluster    Multistart from scratch under the same budget (classical re-run).
Every exported proposal is a complete partition checked by the common validator.
"""
import math, sys, time, importlib.util
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from . import gcf
from .validation import validate_partition
from . import internal_multistart as ims

L, U, H, B = 8, 12, 3, 30.0


# ------------------------------------------------------------------ bitset helpers
def bits(group):
    v = 0
    for u in group: v |= 1 << int(u)
    return v


def members(mask):
    out = []
    while mask:
        low = mask & -mask; mask -= low; out.append(low.bit_length() - 1)
    return out


class Checker:
    """Fast legality checks on one snapshot (sizes, induced radius, heads)."""
    def __init__(self, a):
        self.nb = [bits(np.flatnonzero(r)) for r in a]; self.cache = {}

    def ecc(self, mask, h):
        reached = front = 1 << h; d = 0
        while front:
            if reached == mask: return d
            nxt = 0
            while front:
                low = front & -front; front -= low; nxt |= self.nb[low.bit_length() - 1]
            front = nxt & mask & ~reached; reached |= front; d += 1
        return d if reached == mask else math.inf

    def head_ok(self, group, h):
        return h in group and L <= len(group) <= U and self.ecc(bits(group), h) <= H

    def legal_cluster(self, mask):
        if mask in self.cache: return self.cache[mask]
        ok = L <= mask.bit_count() <= U and any(self.ecc(mask, h) <= H for h in members(mask))
        self.cache[mask] = ok; return ok

    def best_head(self, group):
        """Min (hop sum, id) legal head, or None."""
        mask = bits(group); best = None
        for h in sorted(group):
            if self.ecc(mask, h) > H: continue
            dist = {h: 0}; front = [h]; m = set(group)
            while front:
                nxt = []
                for v in front:
                    for w in members(self.nb[v] & mask):
                        if w not in dist: dist[w] = dist[v] + 1; nxt.append(w)
                front = nxt
            c = (sum(dist.values()), h)
            if best is None or c < best: best = c
        return best

    def structural(self, groups, n):
        if not groups or sorted(u for g in groups for u in g) != list(range(n)): return False
        if not math.ceil(n / U) <= len(groups) <= n // L: return False
        return all(self.legal_cluster(bits(g)) for g in groups)

    def deployment(self, groups, heads, n):
        return self.structural(groups, n) and all(self.ecc(bits(g), h) <= H for g, h in zip(groups, heads))


# ------------------------------------------------------------------ cover master
def cover(n, columns, current, deadline, kmin, kmax):
    """Exact cover over columns; cost = hop sum + nodes moved from best-overlap current group."""
    if not columns or time.perf_counter() >= deadline: return None
    cols = list(columns.items())     # (sorted tuple members, (cost, head))
    cur = [set(g) for g in current or []]
    cost = []
    for m, (c, h) in cols:
        ov = max((len(set(m) & g) for g in cur), default=0)
        cost.append(c + (len(m) - ov))
    rr, cc = [], []
    for j, (m, _) in enumerate(cols):
        rr += list(m); cc += [j] * len(m)
    rr += [n] * len(cols); cc += list(range(len(cols)))
    A = coo_array((np.ones(len(rr)), (np.array(rr), np.array(cc))), shape=(n + 1, len(cols))).tocsc()
    lo = np.r_[np.ones(n), kmin]; hi = np.r_[np.ones(n), kmax]
    res = milp(np.array(cost, float), integrality=np.ones(len(cols)), bounds=Bounds(0, 1),
               constraints=LinearConstraint(A, lo, hi),
               options={'time_limit': max(1e-3, deadline - time.perf_counter()), 'mip_rel_gap': 0.0, 'presolve': True})
    if res.x is None: return None
    x = np.rint(res.x)
    if np.max(np.abs(res.x - x)) > 1e-6: return None
    return [(list(m), h) for (m, (c, h)), z in zip(cols, x) if z == 1]


# ------------------------------------------------------------------ atomic pair repair
def atomic(a, chk, groups, deadline, max_removed=2, cap=50000):
    stop = min(deadline, time.perf_counter() + 0.5)
    cur = [bits(g) for g in groups]; tried = 0
    while time.perf_counter() < stop:
        bad = {i for i, m in enumerate(cur) if not chk.legal_cluster(m)}
        if not bad: return [members(m) for m in cur]
        pairs = [(i, j) for i in range(len(cur)) for j in range(i + 1, len(cur))
                 if (i in bad or j in bad) and any(chk.nb[u] & cur[j] for u in members(cur[i]))]
        pairs.sort(key=lambda r: (-sum(i in bad for i in r), r))
        fixed = False
        for mv in range(1, 2 * max_removed + 1):
            for i, j in pairs:
                Lm, Rm = members(cur[i]), members(cur[j]); union = cur[i] | cur[j]
                for p in range(max_removed + 1):
                    q = mv - p
                    if not 0 <= q <= max_removed: continue
                    if not (L <= len(Lm) - p + q <= U and L <= len(Rm) - q + p <= U): continue
                    for rem in combinations(Lm, p):
                        keep = cur[i] ^ bits(rem)
                        for add in combinations(Rm, q):
                            tried += 1
                            if tried > cap or time.perf_counter() >= stop: return None
                            nl = keep | bits(add); nr = union ^ nl
                            if chk.legal_cluster(nl) and chk.legal_cluster(nr):
                                cur[i], cur[j] = nl, nr; fixed = True; break
                        if fixed: break
                    if fixed: break
                if fixed: break
            if fixed: break
        if not fixed: return None
    return None


# ------------------------------------------------------------------ policies
def regional(a, chk, groups, deadline, tau, stats):
    """Rooted regional MILP (legacy solve_rooted) inside the shared window tau.

    tau=None means no shared window (each solve <=2 s, at most eight regions,
    bounded only by the outer deadline). Returns a complete legal partition or None.
    """
    from .rooted_solver import solve_rooted
    t_l = time.perf_counter()
    D_l = deadline if tau is None else min(deadline, t_l + tau)
    n = len(a)
    bad = [i for i, g in enumerate(groups) if not chk.legal_cluster(bits(g))]
    if not bad: return None
    stats['entries'] = stats.get('entries', 0) + 1
    i0 = bad[0]
    adj = lambda i, j: any(chk.nb[u] & bits(groups[j]) for u in groups[i])
    regions = [(i0, j) for j in range(len(groups)) if j != i0 and adj(i0, j)]
    triples = set()
    for (i, j) in regions:
        for k in range(len(groups)):
            if k not in (i, j) and (adj(i, k) or adj(j, k)): triples.add(tuple(sorted((i, j, k))))
    cand = [tuple(sorted(r)) for r in regions] + sorted(triples)
    cand.sort(key=lambda r: (sum(len(groups[x]) for x in r), -sum(x in bad for x in r), r))
    for r in cand[:8]:
        rem = D_l - time.perf_counter()
        if rem <= 0: return None
        nodes = sorted(v for x in r for v in groups[x]); loc = {v: q for q, v in enumerate(nodes)}
        sub = a[np.ix_(nodes, nodes)]
        prev = [next(q for q, x in enumerate(r) if v in groups[x]) for v in nodes]
        res = solve_rooted(sub, L, U, H, len(r), previous=prev, timeout=min(2.0, rem))
        if time.perf_counter() > D_l: return None
        if res.groups is None: continue
        stats['regions_solved'] = stats.get('regions_solved', 0) + 1
        merged = [list(g) for x, g in enumerate(groups) if x not in r] + [[nodes[q] for q in g] for g in res.groups]
        if chk.structural(merged, n):
            stats['complete'] = stats.get('complete', 0) + 1; return merged
    return None


class BHCMMaintainer:
    def __init__(self, tau=0.0):
        self.cache = {}          # sorted tuple -> insertion order
        self.order = 0
        self.tau = tau           # 0 skips the regional stage; None = no shared window
        self.regional_stats = {}

    def _add_cache(self, cols):
        for m in cols:
            if m not in self.cache: self.order += 1; self.cache[m] = self.order
        if len(self.cache) > 4096:
            for m, _ in sorted(self.cache.items(), key=lambda kv: kv[1])[:len(self.cache) - 4096]: del self.cache[m]

    def __call__(self, a, xy, groups, seed):
        t0 = time.perf_counter(); D = t0 + B; n = len(a); chk = Checker(a)
        kmin, kmax = math.ceil(n / U), n // L
        stage = 'none'

        def finish(parts, st):
            if parts is None: return None, None, st
            gs = [sorted(int(v) for v in g) for g in parts]
            hs = [chk.best_head(g)[1] for g in gs]
            ok = validate_partition(a.astype(int), [{'members': g, 'head': h} for g, h in zip(gs, hs)], L, U, H).valid
            return (gs, hs, st) if ok and time.perf_counter() <= D else (None, None, st + '_invalid')

        def legal_cols(sets):
            out = {}
            for m in sets:
                bh = chk.best_head(list(m)) if chk.legal_cluster(bits(m)) else None
                if bh: out[tuple(sorted(m))] = bh
            return out

        # 1 atomic pair repair
        if groups:
            res = atomic(a, chk, groups, D)
            if res is not None: return finish(res, 'atomic')
        cur_legal = legal_cols([tuple(sorted(g)) for g in groups or []])
        # 2 cached cover
        cols = dict(cur_legal); cols.update(legal_cols(list(self.cache)))
        sol = cover(n, cols, groups, min(D, time.perf_counter() + 1.0), kmin, kmax)
        if sol: return finish([m for m, h in sol], 'cached')
        # 3 fresh growth + cover
        now = time.perf_counter()
        pool = gcf._pool(a, xy, L, U, H, seed, now, 2.75 / 0.55, D)
        cols.update(legal_cols(pool))
        sol = cover(n, cols, groups, min(D, time.perf_counter() + 1.0), kmin, kmax)
        if sol: return finish([m for m, h in sol], 'fresh')
        # 3b optional regional MILP inside the shared window tau
        if groups and (self.tau is None or self.tau > 0):
            res = regional(a, chk, groups, D, self.tau, self.regional_stats)
            if res is not None: return finish(res, 'regional')
        # 4 full growth (original deadline t0+0.55B) + cover
        pool = gcf._pool(a, xy, L, U, H, seed + 1, t0, B, D)
        self._add_cache(pool)
        cols.update(legal_cols(pool))
        sol = cover(n, cols, groups, min(D, time.perf_counter() + 8.0), kmin, kmax)
        if sol: return finish([m for m, h in sol], 'full')
        return None, None, 'failed'


def recluster(a, xy, groups, seed):
    t0 = time.perf_counter(); n = len(a)
    data = {'adjacency': a, 'positions': xy, 'constraints': {'L': L, 'U': U, 'H': H,
            'Kmin': math.ceil(n / U), 'Kmax': n // L, 'Kstar': n // 10}}
    out = ims.run(data, seed, t0 + B)
    if out.get('status') != 'success': return None, None, 'failed'
    gs = [c['members'] for c in out['partition']]; hs = [c['head'] for c in out['partition']]
    return gs, hs, 'recluster'


def initial(method, a, xy, seed):
    n = len(a); t0 = time.perf_counter()
    if method == 'BHCM':
        out = gcf.quality(a, xy, L, U, H, n // 10, seed, B, origin=t0)
    else:
        data = {'adjacency': a, 'positions': xy, 'constraints': {'L': L, 'U': U, 'H': H,
                'Kmin': math.ceil(n / U), 'Kmax': n // L, 'Kstar': n // 10}}
        out = ims.run(data, seed, t0 + B)
    wall = time.perf_counter() - t0
    if out.get('status') != 'success' or wall > B: return None, None, wall
    return [list(c['members']) for c in out['partition']], [c['head'] for c in out['partition']], wall


def rebuild(a, xy, groups, seed):
    """Re-cluster from scratch with the BHCM initial module under the same budget."""
    g, h, w = initial('BHCM', a, xy, seed)
    return (g, h, 'rebuild') if g is not None else (None, None, 'failed')
