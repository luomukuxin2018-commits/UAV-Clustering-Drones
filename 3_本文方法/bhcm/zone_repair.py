"""Zone-restricted repair stage for large-N maintenance (new module, 2026-10-16).

依据：
- 区域修复（区域修复阶段的冻结设计：
  受损簇集合 -> 簇邻接图 H_t -> 第 r 圈区域 V_r -> G_t[V_r] 各连通分量的引理 1 筛选 -> 候选簇
  （缓存 + gcf._pool 在 G_t[V_r] 上生长）-> 区域覆盖（式 (7) 目标 c(C)+γφ(C)，λ=0，
  簇数范围 [ceil(|V_r|/U), floor(|V_r|/L)]）-> 与区域外簇合并并验证；V_r=V 时退出本阶段）、
  §五（测试要求 (a)-(d)）。
- 引理 1 = bhcm.graphs.certified_infeasible（会议稿 C1 证书）；覆盖目标与求解器 = maintenance2.cover。
- 阶段插入位置：修复阶段 (i) 成对交换（atomic）之后、阶段 (ii) 缓存覆盖之前（ZoneRepairMaintainer）。

controller12.py、maintenance2.py、root_indexed.py 与 vendor/ 未被修改；本模块只导入它们。
"""
import math
import time
import numpy as np
from .vendor import gcf, maint
from .vendor.validation import validate_partition
from .graphs import certified_infeasible
from . import maintenance2
from .maintenance2 import Checker, cover

bits, members = maint.bits, maint.members


def damaged_clusters(chk, groups):
    """Indices of clusters that are infeasible on the current graph (18 §2.3 受损簇集合 B)."""
    return [i for i, g in enumerate(groups) if not chk.legal_cluster(bits(g))]


def cluster_adjacency(chk, groups):
    """Cluster adjacency graph H_t: clusters are adjacent when G_t has an edge between them."""
    masks = [bits(g) for g in groups]
    out = []
    for i, g in enumerate(groups):
        reach = 0
        for v in g:
            reach |= chk.nb[v]
        out.append({j for j, m in enumerate(masks) if j != i and reach & m})
    return out


def zone_clusters(adjacency, bad, r):
    """Clusters within H_t-distance <= r of the damaged set (the r-th ring Z_r), sorted."""
    dist = {i: 0 for i in bad}
    front = list(bad)
    for d in range(1, r + 1):
        nxt = []
        for i in front:
            for j in sorted(adjacency[i]):
                if j not in dist:
                    dist[j] = d
                    nxt.append(j)
        front = nxt
    return sorted(dist)


def zone_nodes(groups, zone):
    return sorted(v for i in zone for v in groups[i])


def zone_screen(a, nodes, L=8, U=12):
    """Lemma 1 on G_t[V_r]: True when no connected component of the induced subgraph is certified infeasible.

    With the outside clusters fixed, V_r can only be re-partitioned inside V_r, so this is a necessary
    condition for zone repairability (18 §2.3 step 2).
    """
    sub = a[np.ix_(nodes, nodes)]
    return not certified_infeasible(sub, L, U)


def ring_budgets(ring_budget_s, r_max):
    """Normalise the per-ring (growth, cover) time limits to a list with one pair per ring."""
    if isinstance(ring_budget_s, (list, tuple)) and ring_budget_s and isinstance(ring_budget_s[0], (list, tuple)):
        pairs = [tuple(float(x) for x in p) for p in ring_budget_s]
        if len(pairs) < r_max:
            pairs += [pairs[-1]] * (r_max - len(pairs))
        return pairs[:r_max]
    grow, cov = ring_budget_s
    return [(float(grow), float(cov))] * r_max


def zone_repair(a, xy, groups, seed, deadline, r_max=1, ring_budget_s=(2., 4.), cache=(),
                gamma=0., lam=0., L=8, U=12, H=3, chk=None):
    """Zone repair (18 §2.3). Returns (groups, heads, diag); groups is None when the stage yields nothing.

    diag['stage'] is 'zone_<r>' on success. diag['reason'] explains an early exit:
    'no_damaged_clusters' (the stage must not be entered), 'zone_is_whole_graph' (V_r = V, hand over to
    the full-graph stages), 'deadline', or 'exhausted' (every ring screened out or failed).
    """
    t_start = time.perf_counter()
    a = np.asarray(a, bool)
    n = len(a)
    chk = chk if chk is not None else Checker(a, L, U, H)
    diag = dict(entered=False, reason=None, stage=None, rings=[], wall_s=0.)
    bad = damaged_clusters(chk, groups)
    if not bad:
        diag.update(reason='no_damaged_clusters', wall_s=time.perf_counter() - t_start)
        return None, None, diag
    diag.update(entered=True, n_bad=len(bad))
    adjacency = cluster_adjacency(chk, groups)
    budgets = ring_budgets(ring_budget_s, r_max)
    xy = np.asarray(xy, float)
    for r in range(1, r_max + 1):
        grow_s, cover_s = budgets[r - 1]
        ring = dict(r=r, grow_limit_s=grow_s, cover_limit_s=cover_s)
        diag['rings'].append(ring)
        zone = zone_clusters(adjacency, bad, r)
        nodes = zone_nodes(groups, zone)
        ring.update(n_zone_clusters=len(zone), zone_size=len(nodes), zone_fraction=len(nodes) / n)
        if len(nodes) == n:
            ring['result'] = 'zone_is_whole_graph'
            diag.update(reason='zone_is_whole_graph', wall_s=time.perf_counter() - t_start)
            return None, None, diag
        if time.perf_counter() >= deadline:
            ring['result'] = 'deadline'
            diag.update(reason='deadline', wall_s=time.perf_counter() - t_start)
            return None, None, diag
        sub = a[np.ix_(nodes, nodes)]
        ring['screen_passed'] = bool(zone_screen(a, nodes, L, U))
        if not ring['screen_passed']:
            ring['result'] = 'screened_out'
            continue
        # Candidate clusters in zone-local indices: current zone clusters, cached clusters inside V_r, grown clusters.
        loc = {v: i for i, v in enumerate(nodes)}
        nodeset = set(nodes)
        subchk = Checker(sub, L, U, H)
        cols = {}

        def add_local(lm):
            lm = tuple(sorted(lm))
            if lm in cols or not L <= len(lm) <= U:
                return 0
            if subchk.legal_cluster(bits(lm)):
                cols[lm] = subchk.best_head(lm)
                return 1
            return 0

        def add_global(m):
            if not set(m) <= nodeset:
                return 0
            return add_local(loc[v] for v in m)

        n_current = sum(add_global(groups[i]) for i in zone)
        n_cache = 0
        for m in cache:
            if time.perf_counter() >= deadline:
                break
            n_cache += add_global(m)
        st = time.perf_counter()
        grow_deadline = min(deadline, st + grow_s)
        # gcf._pool stops at min(deadline, t0 + 0.55 B); B is chosen so that 0.55 B equals the ring growth limit.
        pool = gcf._pool(sub, xy[nodes], L, U, H, int(seed + r) % 2147483647, st, grow_s / .55, grow_deadline)
        ring['grow_wall_s'] = time.perf_counter() - st
        n_grown = sum(add_local(m) for m in pool)
        ring.update(candidates=dict(current=n_current, cache=n_cache, grown=n_grown, total=len(cols), pool_size=len(pool)))
        kmin, kmax = math.ceil(len(nodes) / U), len(nodes) // L
        ring.update(kmin=kmin, kmax=kmax)
        st = time.perf_counter()
        stop = min(deadline, st + cover_s)
        current_local = [[loc[v] for v in groups[i]] for i in zone] if lam else None
        sol = cover(sub, cols, current_local, stop, kmin, kmax, lam, gamma, H, U)
        ring['cover_wall_s'] = time.perf_counter() - st
        if sol is None:
            ring['result'] = 'cover_timeout' if time.perf_counter() >= stop else 'cover_infeasible'
            if time.perf_counter() >= deadline:
                diag.update(reason='deadline', wall_s=time.perf_counter() - t_start)
                return None, None, diag
            continue
        zone_set = set(zone)
        merged = [list(g) for i, g in enumerate(groups) if i not in zone_set]
        merged += [[nodes[v] for v in g] for g in sol]
        heads = []
        for g in merged:
            best = chk.best_head(g)
            heads.append(best[1] if best else None)
        ok = all(h is not None for h in heads) and validate_partition(
            a, [{'members': [int(v) for v in g], 'head': int(h)} for g, h in zip(merged, heads)], L, U, H).valid
        ring['result'] = 'repaired' if ok else 'merge_invalid'
        if ok:
            diag.update(stage=f'zone_{r}', reason=None, wall_s=time.perf_counter() - t_start,
                        outside_clusters=len(groups) - len(zone), zone_clusters_out=len(sol))
            return merged, heads, diag
    diag.update(reason='exhausted', wall_s=time.perf_counter() - t_start)
    return None, None, diag


class ZoneRepairMaintainer(maintenance2.BHCMMaintainer):
    """maintenance2.BHCMMaintainer with the zone stage inserted after atomic and before cached cover.

    `zone=None` reproduces the frozen stage chain exactly (controller_q then uses the frozen class directly).
    `zone=dict(r_max=..., ring_budget_s=(grow, cover))` enables the stage; the zone cover always uses λ=0
    and the maintainer's γ (18 §2.3 step 4).
    """
    def __init__(self, tau=0., lam=1., gamma=0., exact_matching=False, regional_mode='single', relative_cutoff=False,
                 L=8, U=12, H=3, budget=30., zone=None):
        super().__init__(tau, lam, gamma, exact_matching, regional_mode, relative_cutoff, L, U, H, budget)
        self.zone = dict(zone) if zone else None
        self.last_zone = None

    def __call__(self, a, xy, groups, seed):
        t0 = time.perf_counter(); deadline = t0 + self.budget; n = len(a); chk = Checker(a, self.L, self.U, self.H)
        self.last_stage_wall_s = {}; self.last_regional = None; self.last_zone = None

        def timed(name, fn, *args):
            st = time.perf_counter()
            try:
                return fn(*args)
            finally:
                self.last_stage_wall_s[name] = time.perf_counter() - st

        def finish(gs, stage):
            hs = [chk.best_head(g)[1] for g in gs]
            ok = validate_partition(a, [{'members': g, 'head': h} for g, h in zip(gs, hs)], self.L, self.U, self.H).valid
            return (gs, hs, stage) if ok and time.perf_counter() <= deadline else (None, None, stage + '_invalid')

        def legal(sets):
            out = {}
            for g in sets:
                if time.perf_counter() >= deadline:
                    break
                m = tuple(sorted(g))
                if chk.legal_cluster(bits(m)):
                    out[m] = chk.best_head(m)
            return out

        def solve(cols, sec):
            stop = min(deadline, time.perf_counter() + sec)
            if self.exact_matching:
                return cover(a, cols, groups, stop, math.ceil(n / self.U), n // self.L, self.lam, self.gamma, self.H, self.U)
            return maintenance2.approximate_cover(n, cols, groups, stop, math.ceil(n / self.U), n // self.L)

        if groups:
            if self.gamma == 0 and (self.L, self.U, self.H) == (8, 12, 3):
                gs = timed('atomic', maint.atomic, a, chk, groups, deadline)
            else:
                gs = timed('atomic', maintenance2.atomic, a, chk, groups, deadline, self.gamma)
            if gs:
                return finish(gs, 'atomic')
            if self.zone is not None:
                gs, _, self.last_zone = timed('zone', zone_repair, a, xy, groups, seed, deadline, self.zone['r_max'],
                                              self.zone['ring_budget_s'], list(self.cache), self.gamma, 0.,
                                              self.L, self.U, self.H, chk)
                if gs:
                    return finish(gs, self.last_zone['stage'])
        cols = timed('cached_validation', legal, [tuple(g) for g in groups or []] + list(self.cache))
        gs = timed('cached_cover', solve, cols, 1.)
        if gs:
            return finish(gs, 'cached')
        st = time.perf_counter(); pool = timed('fresh_growth', gcf._pool, a, xy, self.L, self.U, self.H, seed, st, 2.75 / .55, deadline)
        cols.update(timed('fresh_validation', legal, pool)); gs = timed('fresh_cover', solve, cols, 1.)
        if gs:
            return finish(gs, 'fresh')
        if groups and self.tau > 0:
            fn = maintenance2.joint_zones if self.regional_mode == 'joint' else maintenance2.regional
            gs, self.last_regional = timed('regional', fn, a, chk, groups, deadline, self.tau)
            if gs:
                return finish(gs, 'regional')
        st = time.perf_counter() if self.relative_cutoff else t0
        budget = max(0., deadline - st) if self.relative_cutoff else self.budget
        pool = timed('full_growth', gcf._pool, a, xy, self.L, self.U, self.H, seed + 1, st, budget, deadline)
        self._add_cache(pool); cols.update(timed('full_validation', legal, pool)); gs = timed('full_cover', solve, cols, 8.)
        if gs:
            return finish(gs, 'full')
        return None, None, 'failed'
