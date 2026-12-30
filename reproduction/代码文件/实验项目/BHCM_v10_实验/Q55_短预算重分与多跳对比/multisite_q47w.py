"""Q41 controller (plan Q41_链路寿命维护检验_开发集/00_实验方案.md section 2): a text copy of multisite_q38.py (Q38 locked,
SHA-256 22035a04...) with run_q38 renamed run_q41 and one keyword `life` added. life=None is the Q38 controller exactly
(arm G when rule_g=True). life=dict(positions=P, r=radius, horizon=h) is arm G+L (L3): at a launch, the repair chain gets
the persistent graph of the region's induced graph (lifelib.region_graph: edges predicted by P[t] - P[t-1] to leave the
radius within h ticks removed, local restore) instead of the induced graph itself; when that graph lost no edge the call is
exactly G's; when the chain returns no proposal on it, a fresh maintainer of the same chain runs on the actual induced
graph with the same seed and the budget left (region_budget minus the virtual seconds of the first attempt; no fallback
when nothing is left), the virtual clock running on, so both attempts together keep G's budget (coordinator 10-31 item 3;
the first attempt keeps the full budget and therefore G's internal schedule). Plan d6 rev 3 (review 07 S1): the first
attempt's budget is region_budget minus clk.now() when its maintainer is made, after L3 builds the persistent graph, in
both arms; under the virtual clock nothing is charged between clk.start() and that moment, so the budget stays 30.0 and
every run is bit-identical to the copy sources/multisite_q41_d5.py (check C13); under the wall clock the whole call,
persistent-graph build and fallback included, keeps one budget. Regions, gate, rule G, head re-election,
the release check and every reading stay on the actual graph. The B3E+ start (L2) is made outside (run.py).

Original Q38 docstring follows.
Q38 controller (plan Q38_掉队无人机移出区域_开发集/00_实验方案.md d3, section 2): a text copy of bhcm/det/multisite_q36.py
(SHA-256 02237cb8...; imports made absolute) with rule G added to the controller (run_q38, the
copied run_q36 renamed, unchanged in behaviour when rule_g is False). Rule G, per tick, at the head of step 4 (after the record):
  X_t = UAVs whose component of the whole graph G_t has fewer than L UAVs (not priced, as the gate; no random number);
  every unlocked cluster with members in and out of X_t is split at once into (cluster minus X_t) and one-UAV clusters
  of its X_t members (no repair, no queue, no lock); ids by next_id, first the trimmed clusters by old id, then the
  one-UAV clusters by UAV id; trimmed head = old head if it stays and head_ok, else best_head (deviation D1 when
  best_head finds none); one-UAV clusters (straggler singletons) form their own set, archived as real clusters;
  clusters whose members are all in X_t are left as they are and are not region starts (nor kept in a 2-ring region).
The split's migration and head changes count the one-UAV clusters on the new side (plan A3). Counters for every arm.

Original Q36 docstring follows.
Q36 controller (plan Q36_修复链简化与换用B3E筛选_开发集/00_实验方案.md, version 2): a copy of multisite_q33.run_multisite
with every Q33 switch removed except the repair chain and the zero-latency release, and three repair chains after the pair
moves (chain 1):
  'B'    maintainer_det.BHCMMaintainer unchanged (chains 2, 3, 4), through BMaintainer which only makes L, U, H mandatory
  'S'    SMaintainer: the old clusters still legal go into the pool without a selection of their own; one random stream
         (the chain-3 seed) grows as gcf_det._pool, a selection after 2.75 s from the stage start (as chain 3), then the
         same stream grows on to 16.5 s after the launch or 16 rounds in total, then a last selection (min(8 s, rest))
  'P'    PMaintainer: the injected stage-2 function (the Q35 b3ep count-version start on the region, Q36 b3price.py);
         heads by Checker.best_head and validate_partition as the other chains; the B3E+ part is priced by the injected
         `price` (frozen G0 constants, V and Z alike), and a priced total over 30 virtual s is a failure at 30 s
  'off'  no repair launched (check 10.1 items 1, 2 only)
L, U, H have no defaults anywhere in this module (plan section 10). Ticks t_first..t_last; per tick (plan section 5):
settle due proposals, head changes, record (on_tick), regions / gate / locks / launches (none at t_last).
UAVs that the start leaves in no cluster enter as one-UAV placeholder clusters (illegal, so damaged; see deviations.md);
on_tick receives only the real clusters, so the archive marks placeholder UAVs as in no cluster.
reelect_now (check 10.1 item 1 only): every legal cluster whose head fails is re-elected at once, also right after the
start is installed (as Q35 r0.R0), instead of one tick later.
"""
import math
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from bhcm.maintenance2 import Checker
from bhcm.vendor.maint import bits
from bhcm.vendor.validation import validate_partition
from bhcm.metrics import migration, zones
from bhcm.det import maintainer_det, maint_det, gcf_det
from bhcm.zone_repair import damaged_clusters, cluster_adjacency, zone_clusters, zone_nodes, zone_screen
from bhcm.vendor.primitives import induced_distances
from bhcm.vendor.gcf import _center
import lifelib as LL


def checker(a, L, U, H):
    return Checker(a, L, U, H)


def head_change_count(old_groups, old_heads, new_groups, new_heads):
    """multisite_q33.head_change_count: optimal matching as metrics.migration; a matched new cluster with another head,
    or an unmatched new cluster, counts once."""
    if not new_groups: return 0
    if not old_groups: return len(new_groups)
    ov = np.array([[len(set(g) & set(h)) for h in new_groups] for g in old_groups], dtype=int)
    r, c = linear_sum_assignment(-ov)
    match = {int(j): int(i) for i, j in zip(r, c)}
    return sum(1 for j, h in enumerate(new_heads) if j not in match or ov[match[j], j] == 0 or old_heads[match[j]] != h)


# ---------------------------------------------------------------------------------------------- repair chains

class BMaintainer(maintainer_det.BHCMMaintainer):
    """Q47 plan 2: cached validation stays; only cached_cover can be skipped."""
    def __init__(self, clk, *, L, U, H, gamma, budget, skip_cached):
        super().__init__(clk, tau=0., lam=0., gamma=gamma, exact_matching=True, budget=budget, L=L, U=U, H=H)
        self.skip_cached = skip_cached

    @property
    def last_trials(self):
        return [k for k in ('cached_cover', 'fresh_cover', 'full_cover') if k in self.last_stage_v_s]

    def __call__(self, a, xy, groups, seed):
        clk = self.clk
        t0 = clk.now(); deadline = t0 + self.budget; n = len(a); chk = maintainer_det.Checker(a, self.L, self.U, self.H, clk)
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
            return maintainer_det.cover(clk, a, cols, groups, stop, math.ceil(n / self.U), n // self.L, self.lam, self.gamma, self.H, self.U, site)
        if groups:
            if self.gamma == 0 and (self.L, self.U, self.H) == (8, 12, 3): gs = timed('atomic', maint_det.atomic, clk, a, chk, groups, deadline)
            else: gs = timed('atomic', maintainer_det.atomic, clk, a, chk, groups, deadline, self.gamma)
            if gs: return finish(gs, 'atomic')
        cols = timed('cached_validation', legal, [tuple(g) for g in groups or []] + list(self.cache), 'cached_validation')
        if not self.skip_cached:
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

class Grower:
    """gcf_det._pool as a resumable grower on one random stream. grow(phase, rounds, tag) runs the _pool loop (same
    permutation, jitter, growth rule, scores, clk.charge and clk.hit as gcf_det._pool) until clk.now() >= phase (checked
    before each root, as _pool) or until `rounds` rounds are complete, and returns the clusters first found during this
    call, in first-found order. A later call continues at the root where the previous one stopped (check 10.1 item 5).
    `stop_after` (tests only) pauses after that many roots of this call, as if the phase had been reached."""

    def __init__(self, clk, a, positions, L, U, H, seed):
        self.clk, self.a, self.L, self.U, self.H = clk, a, L, U, H
        self.n = len(a); self.rng = np.random.default_rng(seed); self.pool = {}
        self.xy = np.asarray(positions, float)[:, :2]
        self.round_id = 0; self.order = None; self.pos = 0; self.roots = 0

    def grow(self, phase, rounds, tag, stop_after=None):
        clk, a, n, L, U, H = self.clk, self.a, self.n, self.L, self.U, self.H
        start = len(self.pool); done = 0
        while self.round_id < rounds:
            if self.order is None: self.order = self.rng.permutation(n); self.pos = 0
            while self.pos < n:
                if clk.now() >= phase:
                    clk.hit(tag + ':phase')
                    return list(self.pool)[start:]
                if stop_after is not None and done >= stop_after:
                    return list(self.pool)[start:]
                root0 = self.order[self.pos]; self.pos += 1
                round_id = self.round_id
                root = int(root0); jitter = np.zeros(n) if round_id == 0 else self.rng.uniform(0, .65, n)
                scores = np.sum((self.xy - self.xy[root]) ** 2, axis=1) / (500.0 ** 2) + jitter
                members = [root]
                while len(members) < U:
                    d = induced_distances(a, members, root)
                    frontier = set()
                    for v in members:
                        if d[v] < H: frontier.update(map(int, np.flatnonzero(a[v])))
                    frontier.difference_update(members)
                    if not frontier: break
                    members.append(min(frontier, key=lambda v: (scores[v], v)))
                    if len(members) >= L:
                        m = tuple(sorted(members))
                        if _center(a, m, H) is not None: self.pool.setdefault(m, None)
                clk.charge('pool_root', n)
                done += 1; self.roots += 1
            self.order = None; self.round_id += 1
        return list(self.pool)[start:]


class SMaintainer(maintainer_det.BHCMMaintainer):
    """Plan 2.1. Chain 1 and every single-step rule as maintainer_det.BHCMMaintainer.__call__ (copied below); chain 2's
    selection is dropped (the old clusters still legal only enter the pool), and one grower replaces the two _pool runs."""
    ROUNDS_FIRST, ROUNDS_TOTAL = 8, 16

    def __init__(self, clk, *, L, U, H, gamma, budget):
        super().__init__(clk, tau=0., lam=0., gamma=gamma, exact_matching=True, budget=budget, L=L, U=U, H=H)
        self.last_trials = None; self.last_grow = None

    def __call__(self, a, xy, groups, seed):
        clk = self.clk
        t0 = clk.now(); deadline = t0 + self.budget; n = len(a); chk = maintainer_det.Checker(a, self.L, self.U, self.H, clk)
        clk.charge('setup', n)
        self.last_stage_wall_s = {}; self.last_stage_v_s = {}; self.last_regional = None; self.last_trials = []; self.last_grow = None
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
            self.last_trials.append(site)
            stop = min(deadline, clk.now() + sec)
            return maintainer_det.cover(clk, a, cols, groups, stop, math.ceil(n / self.U), n // self.L, self.lam, self.gamma, self.H, self.U, site)
        if groups:
            if self.gamma == 0 and (self.L, self.U, self.H) == (8, 12, 3): gs = timed('atomic', maint_det.atomic, clk, a, chk, groups, deadline)
            else: gs = timed('atomic', maintainer_det.atomic, clk, a, chk, groups, deadline, self.gamma)
            if gs: return finish(gs, 'atomic')
        cols = timed('old_validation', legal, [tuple(g) for g in groups or []], 'old_validation')
        st = clk.now(); grower = Grower(clk, a, xy, self.L, self.U, self.H, seed)
        pool = timed('fresh_growth', grower.grow, min(deadline, st + .55 * (2.75 / .55)), self.ROUNDS_FIRST, 'fresh_pool')   # _pool's phase
        cols.update(timed('fresh_validation', legal, pool, 'fresh_validation')); gs = timed('fresh_cover', solve, cols, 1., 'fresh_cover')
        first = dict(round_id=grower.round_id, pos=grower.pos, roots=grower.roots, pool=len(grower.pool))
        if gs:
            self.last_grow = dict(first=first)
            return finish(gs, 'fresh')
        pool = timed('more_growth', grower.grow, min(deadline, t0 + .55 * self.budget), self.ROUNDS_TOTAL, 'more_pool')
        cols.update(timed('more_validation', legal, pool, 'more_validation')); gs = timed('last_cover', solve, cols, 8., 'last_cover')
        self.last_grow = dict(first=first, last=dict(round_id=grower.round_id, pos=grower.pos, roots=grower.roots, pool=len(grower.pool)))
        if gs: return finish(gs, 'more')
        return None, None, 'failed'


class PMaintainer(maintainer_det.BHCMMaintainer):
    """Plan 2.2. Chain 1 as maintainer_det.BHCMMaintainer (the setup charge, atomic and finish statements copied, as
    multisite_q33.B3Maintainer); if it fails, stage2(a, xy, groups, seed) -> dict(gs or None, counts, info) on the region.
    The B3E+ virtual time is price(counts) when `price` is given (V and Z runs), else 0 (unit tests only); a priced total
    over GIVE_UP is a failure at GIVE_UP. A partition gets heads by Checker.best_head and the validate_partition check of finish()."""
    GIVE_UP = 30.

    def __init__(self, clk, *, L, U, H, gamma, budget, stage2, price):
        super().__init__(clk, tau=0., lam=0., gamma=gamma, exact_matching=True, budget=budget, L=L, U=U, H=H)
        self.stage2, self.price = stage2, price; self.last_b3 = None; self.last_trials = None

    def __call__(self, a, xy, groups, seed):
        clk = self.clk
        t0 = clk.now(); deadline = t0 + self.budget; n = len(a); chk = maintainer_det.Checker(a, self.L, self.U, self.H, clk)
        clk.charge('setup', n)
        self.last_stage_wall_s = {}; self.last_stage_v_s = {}; self.last_regional = None; self.last_b3 = None; self.last_trials = []
        def finish(gs, stage):
            hs = [chk.best_head(g)[1] for g in gs]
            ok = validate_partition(a, [{'members': g, 'head': h} for g, h in zip(gs, hs)], self.L, self.U, self.H).valid
            clk.charge('validate', n)
            if ok and not clk.now() <= deadline: clk.hit('finish:deadline')
            return (gs, hs, stage) if ok and clk.now() <= deadline else (None, None, stage + '_invalid')
        st = time.perf_counter(); sv = clk.now()
        if self.gamma == 0 and (self.L, self.U, self.H) == (8, 12, 3): gs = maint_det.atomic(clk, a, chk, groups, deadline)
        else: gs = maintainer_det.atomic(clk, a, chk, groups, deadline, self.gamma)
        self.last_stage_wall_s['atomic'] = time.perf_counter() - st; self.last_stage_v_s['atomic'] = clk.now() - sv
        if gs: return finish(gs, 'atomic')
        v1 = clk.now(); st = time.perf_counter()
        r = self.stage2(a, xy, groups, seed)
        assert tuple(r['info']['LUH']) == (self.L, self.U, self.H)
        vb = self.price(r['counts']) if self.price is not None else 0.
        v = v1 + vb; gave_up = self.price is not None and v > self.GIVE_UP
        self.last_stage_wall_s['b3'] = time.perf_counter() - st; self.last_stage_v_s['b3'] = vb
        self.last_b3 = dict(r['info'], v1=v1, v_b3=vb, priced=self.price is not None, gave_up=gave_up, legal=r['gs'] is not None,
                            counts=[[op, list(size), c] for (op, size), c in sorted(r['counts'].items())])
        if gave_up:
            clk.v = self.GIVE_UP; clk.opv['b3_priced'] = self.GIVE_UP - v1; clk.ops['b3_priced'] = 1
            return None, None, 'b3_gave_up'
        clk.v = v; clk.opv['b3_priced'] = vb; clk.ops['b3_priced'] = 1
        if r['gs'] is None: return None, None, 'b3_failed'
        return finish([sorted(int(x) for x in g) for g in r['gs']], 'b3')



# ---------------------------------------------------------------------------------------------- rule G (Q38)

def small_components(a, L, U):
    """X_t: UAVs whose component of the whole graph has fewer than L UAVs; and the UAVs of the gap blocks (L or more UAVs,
    Lemma 1 fails). scipy connected_components on G_t; no clock charge and no random number (plan section 2, A4)."""
    ncomp, lab = connected_components(csr_matrix(np.asarray(a, bool)), directed=False)
    sz = np.bincount(lab, minlength=ncomp)[lab]
    gap = (sz >= L) & (-(-sz // U) > sz // L)
    return {int(v) for v in np.flatnonzero(sz < L)}, {int(v) for v in np.flatnonzero(gap)}


def split_head(chk, g, h):
    """Plan R3: the old head if it stays in g and head_ok holds, else best_head. When best_head finds no member that
    reaches all of g within H hops, the old head if it stays, else the smallest member (deviation D1)."""
    if h in g and chk.head_ok(g, h): return h
    b = chk.best_head(g)
    if b is not None: return b[1]
    return h if h in g else min(g)


# ---------------------------------------------------------------------------------------------- controller

DAMAGES = ('input_straggler', 'trim_straggler', 'delay_install', 'split_small', 'singleton_placeholder', 'keep_mixed', 'small_start', 'lock_split')


def run_q47(adjacency, positions, n, init_groups, init_heads, seed, *, L, U, H, gamma, clk, repair, zero_latency, w_scale=1.0,
            t_first, t_last, on_tick=None, region_log=None, reelect_now=False, stage2=None, price=None, region_budget=30.,
            rule_g=False, hook=None, damage=None, life=None, skip_cached, trig, restart):
    """multisite_q36.run_q36 with rule G (rule_g=True; arms G and GP). adjacency(t), positions(t): graph and positions at
    tick t. init_groups / init_heads: the start's clusters; UAVs in none of them become one-UAV placeholders.
    on_tick(t, a, chk, clusters) records a tick (clusters = [(members, head)] of the real clusters in id order, straggler
    singletons included). region_log(dict) receives the input of every call that passed chain 1. hook (verification,
    q38check.Verifier): hook.split, hook.starts, hook.launch are called on rule-G runs. damage (unit tests only): one of
    DAMAGES, a deliberate fault the checks must catch (plan check 11). Returns (result, calls, ticks)."""
    assert repair in ('B', 'S', 'P', 'off')
    assert repair != 'P' or stage2 is not None
    assert damage is None or (damage in DAMAGES and rule_g)
    groups = {i: sorted(int(v) for v in g) for i, g in enumerate(init_groups)}
    heads = {i: int(h) for i, h in enumerate(init_heads)}
    covered = {v for g in groups.values() for v in g}
    placeholders = set()
    for v in range(n):
        if v not in covered:
            groups[len(groups)] = [v]; heads[len(heads)] = v; placeholders.add(len(groups) - 1)
    assert sorted(v for g in groups.values() for v in g) == list(range(n))
    placeholders_start = len(placeholders)
    next_id = len(groups)
    pending, head_due, calls, ticks = [], {}, [], []
    busy_until = 0
    k = 0
    rb_log = []
    M_rebuild = 0
    M, installs, failed, reject_illegal, gated_regions, gated_placeholder = 0, 0, 0, 0, 0, 0
    hc_install, hc_reelect = 0, 0
    luh_seen = set()
    # rule G state: straggler singletons (own set, archived as real clusters), their life, split totals
    singletons, single_info, singleton_log = set(), {}, []
    M_split, hc_split, n_splits, n_splits_legal, singletons_made = 0, 0, 0, 0, 0
    deferred, dmg = None, dict(input=False, trim=False, delayed=False)
    assert life is None or t_first >= 1, 'link lifetimes need the previous tick'
    life_calls_cut, life_fallbacks, life_fallback_proposals, life_fallback_skipped = 0, 0, 0, 0

    def real_clusters():
        return [(groups[i], heads[i]) for i in groups if i not in placeholders]

    def plan_split(chk, X, cids):
        out = []
        for cid in cids:
            g = groups[cid]; tg = [v for v in g if v not in X]; sg = [v for v in g if v in X]
            if damage == 'trim_straggler' and not dmg['trim'] and tg and sg:
                tg = sorted(tg + sg[:1]); sg = sg[1:]; dmg['trim'] = True
            hh = split_head(chk, tg, heads[cid]) if tg else None
            out.append(dict(old_id=cid, old=list(g), old_head=heads[cid], trimmed=tg, trimmed_head=hh, singles=sg,
                            legal=bool(tg) and chk.legal_cluster(bits(tg))))
        return out

    def apply_split(log, t):
        nonlocal next_id, M_split, hc_split, n_splits, n_splits_legal, singletons_made
        for e in log:
            cid = e['old_id']
            del groups[cid]
            del heads[cid]
            head_due.pop(cid, None)
            new_g = ([e['trimmed']] if e['trimmed'] else []) + [[v] for v in e['singles']]
            new_h = ([e['trimmed_head']] if e['trimmed'] else []) + list(e['singles'])
            e['migration'] = migration([e['old']], new_g, len(e['old']))       # plan A3: singletons on the new side
            e['head_changes'] = head_change_count([e['old']], [e['old_head']], new_g, new_h)
            M_split += e['migration']; hc_split += e['head_changes']; n_splits += 1; n_splits_legal += e['legal']
        for e in log:                                                          # ids: trimmed clusters by old id ...
            e['trimmed_id'] = None
            if e['trimmed']:
                groups[next_id] = e['trimmed']; heads[next_id] = e['trimmed_head']; e['trimmed_id'] = next_id; next_id += 1
        for v in sorted(v for e in log for v in e['singles']):                 # ... then singletons by UAV id
            groups[next_id] = [v]; heads[next_id] = v
            (placeholders if damage == 'singleton_placeholder' else singletons).add(next_id)
            single_info[next_id] = dict(v=v, t_made=t, t_back=None); singletons_made += 1
            next_id += 1
        assert sorted(v for g in groups.values() for v in g) == list(range(n))

    for t in range(t_first, t_last + 1):
        a, xy = adjacency(t), positions(t)
        ell = None                                                             # G+L: lifetimes of a(t), made at the first launch
        chk = checker(a, L, U, H)
        luh_seen.add(('checker', chk.L, chk.U, chk.H))
        X, gap = small_components(a, L, U)
        if deferred is not None:                                               # damage 'lock_split' only
            apply_split(deferred, t); deferred = None
        # 1 settle due proposals (as multisite_q33 with every switch off)
        due = [j for j in pending if j['rel'] <= t]
        if damage == 'delay_install' and due and not dmg['delayed']:
            due[0]['rel'] = t + 1; dmg['delayed'] = True; due = due[1:]
        for job in due:
            call = job['call']
            call['resolved_at'] = t
            if call['kind'] == 'rebuild':
                assert set(job['ids']) == set(groups)
                ok_r = [chk.legal_cluster(bits(g)) for g in job['new_groups']]
                bad_r = [g for g, ok in zip(job['new_groups'], ok_r) if not ok]
                call.update(n_rejected_clusters=len(bad_r), n_rejected_uavs=sum(map(len, bad_r)))
                job['rest'] = sorted(job['rest'] + [v for g in bad_r for v in g])
                job['new_groups'] = [g for g, ok in zip(job['new_groups'], ok_r) if ok]
                rb_log[-1].update(t_install=t, n_rejected_uavs=call['n_rejected_uavs'])
            ok_new = None if job['new_groups'] is None else [chk.legal_cluster(bits(g)) for g in job['new_groups']]
            call.update(n_new_illegal=None if ok_new is None else ok_new.count(False))
            if job['new_groups'] is None:
                failed += 1
                call['outcome'] = 'failed'
            elif not all(ok_new):
                reject_illegal += 1
                call['outcome'] = 'reject_illegal'
                call['n_new_illegal_with_x'] = sum(1 for g, ok in zip(job['new_groups'], ok_new) if not ok and any(v in X for v in g))  # S1
            else:
                old = [groups[i] for i in job['ids']]
                old_h = [heads[i] for i in job['ids']]
                singles = [[v] for v in job['rest']] if call['kind'] == 'rebuild' else []
                dm = migration(old, job['new_groups'] + singles, len(job['nodes']))
                if call['kind'] == 'rebuild': M_rebuild += dm
                else: M += dm
                for cid in job['ids']:
                    if cid in singletons:
                        info = single_info.pop(cid)
                        singleton_log.append(dict(info, t_merged=t, call=job['k'], region_nodes=len(job['nodes'])))
                    del groups[cid]
                    del heads[cid]
                    head_due.pop(cid, None)
                    placeholders.discard(cid)
                    singletons.discard(cid)
                new_h = []
                for g in job['new_groups']:
                    groups[next_id] = g
                    heads[next_id] = chk.best_head(g)[1]
                    new_h.append(heads[next_id])
                    next_id += 1
                for g in singles:
                    groups[next_id] = g; heads[next_id] = g[0]; placeholders.add(next_id); next_id += 1
                installs += 1
                hc = head_change_count(old, old_h, job['new_groups'] + singles, new_h + [g[0] for g in singles])
                hc_install += hc
                call.update(outcome='installed', migration=dm, head_changes=hc)
                assert sorted(v for g in groups.values() for v in g) == list(range(n))
            pending.remove(job)
        # 2 head changes
        n_reelect = 0
        if reelect_now:
            for cid in list(groups):
                if chk.legal_cluster(bits(groups[cid])) and not chk.head_ok(groups[cid], heads[cid]):
                    heads[cid] = chk.best_head(groups[cid])[1]; n_reelect += 1
        else:
            for cid in [i for i, rel in head_due.items() if rel <= t]:
                if chk.legal_cluster(bits(groups[cid])) and not chk.head_ok(groups[cid], heads[cid]):
                    heads[cid] = chk.best_head(groups[cid])[1]
                    n_reelect += 1
                del head_due[cid]
        hc_reelect += n_reelect
        n_stale_head = sum(chk.legal_cluster(bits(groups[cid])) and not chk.head_ok(groups[cid], heads[cid]) for cid in groups)
        for cid in singletons:                                                 # S2: first tick back in a large block
            if single_info[cid]['t_back'] is None and single_info[cid]['v'] not in X: single_info[cid]['t_back'] = t
        # 3 record
        if on_tick is not None: on_tick(t, a, chk, real_clusters())
        ids = list(groups)
        gs_now = [groups[i] for i in ids]
        bad = damaged_clusters(chk, gs_now)
        bad_ids = {ids[i] for i in bad}
        served = [chk.head_ok(groups[i], heads[i]) for i in ids]
        available = sum(len(groups[i]) for i, ok in zip(ids, served) if ok)
        rb_inflight = any(job['call']['kind'] == 'rebuild' for job in pending)
        if trig is not None:
            k = k + 1 if not rb_inflight and available / n < trig['frac'] else 0
        if not reelect_now:
            for cid in ids:
                if chk.legal_cluster(bits(groups[cid])) and not chk.head_ok(groups[cid], heads[cid]) and cid not in head_due:
                    head_due[cid] = t + 1
        locked = {cid for job in pending for cid in job['ids']}
        locked_before = bad_ids & locked
        tick = dict(t=t, n_damaged=len(bad_ids), n_damaged_locked=len(locked_before), available_nodes=available,
                    reelect=n_reelect, placeholders=len(placeholders), placeholder_uavs=sum(len(groups[i]) for i in placeholders),
                    idle=bool(busy_until <= t), k=k, rb_inflight=rb_inflight, n_cancelled=0, n_stale_head=n_stale_head)
        withx = {cid for cid in ids if any(v in X for v in groups[cid])}
        g_tick = dict(n_x=len(X), x=sorted(X), n_gap_uavs=len(gap), n_unlocked_with_x=len(withx - locked), n_locked_with_x=len(withx & locked),
                      singletons=len(singletons), n_split=0, n_split_legal=0, split=[],
                      n_small_not_start=0, n_small_dropped=0, n_skip_locked=0, n_gated_gap=0)
        # 4 regions, gate, locks, launches (none at the last tick: its proposal could not take effect in the horizon)
        n_launch, n_gate = 0, 0
        if trig is not None and k == trig['ticks'] and not rb_inflight and t < t_last:
            k = 0
            for job in pending:
                job['call'].update(outcome='cancelled', cancelled_at=t)
            tick['n_cancelled'] = len(pending)
            pending.clear(); locked.clear(); busy_until = t
            if rb_log and rb_log[-1]['t_install'] is not None:
                rb_log[-1]['next_trigger'] = t
            rids = set(groups)
            start = time.perf_counter(); c0 = time.process_time()
            clk.start()
            out = restart(a, xy, t)
            v = clk.now()
            wall = time.perf_counter() - start; cpu = time.process_time() - c0
            new_groups = [sorted(int(x) for x in g) for g, _ in out['groups']]
            covered_r = {x for g in new_groups for x in g}
            delay = max(1, math.ceil(w_scale * v)); rel = t + delay; busy_until = rel
            rec = clk.record()
            call = dict(t_launch=t, t_release=rel, returned_stage='restart', outcome='censored', resolved_at=None, migration=None,
                        proposal_returned=True, region_nodes=n, region_clusters=len(rids), n_damaged=len(rids & bad_ids),
                        n_placeholders=len(rids & placeholders), region_ids=sorted(rids), seed=None, v_s=v, delay=delay,
                        queue_wait=rel - delay - t, stage_v_s={}, trials=[], milp_v=0., clock=rec, wall_s=wall, cpu_s=cpu, b3=None,
                        grow=None, n_straggler_singletons=0, n_x_in_input=len(X), life=None, kind='rebuild', cancelled_at=None,
                        n_rejected_clusters=None, n_rejected_uavs=None,
                        restart=dict(status=out['info']['status'], K=len(new_groups), uncovered=n - len(covered_r)))
            calls.append(call)
            pending.append(dict(rel=rel, ids=sorted(rids), nodes=list(range(n)), new_groups=new_groups,
                                rest=[x for x in range(n) if x not in covered_r], call=call, k=len(calls) - 1))
            rb_log.append(dict(t_launch=t, t_install=None, v_s=v, n_rejected_uavs=None, next_trigger=None))
            n_launch = 1
        elif not rb_inflight and repair != 'off' and t < t_last:
            small_ids = set()
            if rule_g:
                # 4a rule G: split every unlocked mixed cluster at once; clusters wholly in small blocks stay as they are
                before = {cid: list(g) for cid, g in groups.items()} if hook is not None else None
                cand = [cid for cid in sorted(groups) if cid not in locked and 0 < sum(v in X for v in groups[cid]) < len(groups[cid])]
                small_only = [cid for cid in sorted(groups) if cid not in locked and all(v in X for v in groups[cid])]
                if damage == 'keep_mixed' and cand: cand = cand[1:]
                if damage == 'split_small' and small_only: cand = sorted(cand + small_only[:1])
                log = plan_split(chk, X, cand)
                if damage == 'lock_split':
                    deferred = log; locked.update(e['old_id'] for e in log)
                else:
                    apply_split(log, t)
                if hook is not None: hook.split(t, a, X, before, groups, heads, locked, placeholders, singletons, log)
                g_tick.update(n_split=len(log), n_split_legal=sum(e['legal'] for e in log),
                              split=[dict(old_id=e['old_id'], trimmed_id=e.get('trimmed_id'), singles=e['singles'], legal=e['legal']) for e in log])
                ids = list(groups)
                gs_now = [groups[i] for i in ids]
                bad = damaged_clusters(chk, gs_now)
                bad_ids = {ids[i] for i in bad}
                small_ids = {cid for cid in ids if all(v in X for v in groups[cid])}
            free_bad = [i for i in bad if ids[i] not in locked]
            if rule_g:
                g_tick['n_small_not_start'] = sum(ids[i] in small_ids for i in free_bad)
                if damage != 'small_start': free_bad = [i for i in free_bad if ids[i] not in small_ids]
                if hook is not None: hook.starts(t, groups, [ids[i] for i in free_bad])
            regions = zones(a, gs_now, free_bad) if free_bad else []
            for rindex, region in enumerate(regions):
                rids = {ids[i] for i in region}
                if rids & locked:
                    g_tick['n_skip_locked'] += 1
                    continue
                nodes = zone_nodes(gs_now, region)
                luh_seen.add(('gate', L, U))
                if not zone_screen(a, nodes, L, U):
                    seeds = [i for i in region if i in free_bad]
                    region = zone_clusters(cluster_adjacency(chk, gs_now), seeds, 2)
                    region = [i for i in region if ids[i] not in locked]
                    if rule_g:                                                 # plan R2: not kept in a 2-ring region either
                        k0 = len(region); region = [i for i in region if ids[i] not in small_ids]; g_tick['n_small_dropped'] += k0 - len(region)
                    rids = {ids[i] for i in region}
                    nodes = zone_nodes(gs_now, region)
                    if not zone_screen(a, nodes, L, U):
                        n_gate += 1
                        gated_regions += 1
                        gated_placeholder += bool(rids & placeholders)
                        g_tick['n_gated_gap'] += bool(gap.intersection(nodes))
                        continue
                assert rids & bad_ids, 'every region holds a damaged cluster'
                if damage == 'input_straggler' and X and not dmg['input']:             # one straggler pushed into the input
                    x0 = min(X); nodes = sorted(nodes + [x0]); gs_now[region[0]] = sorted(gs_now[region[0]] + [x0]); dmg['input'] = True
                loc = {v: i for i, v in enumerate(nodes)}
                a_sub, xy_sub = a[np.ix_(nodes, nodes)], xy[nodes]
                groups_local = [[loc[v] for v in gs_now[i]] for i in region]
                if hook is not None and rule_g: hook.launch(t, nodes, groups_local, rids)
                seed_r = (seed + t * 7919 + rindex) % 2147483647
                start = time.perf_counter(); c0 = time.process_time()
                clk.start()
                kw = dict(L=L, U=U, H=H, gamma=gamma, budget=region_budget)
                def make(**over):
                    k2 = dict(kw, **over)
                    if repair == 'B': return BMaintainer(clk, skip_cached=skip_cached, **k2)
                    if repair == 'S': return SMaintainer(clk, **k2)
                    return PMaintainer(clk, stage2=stage2, price=price, **k2)
                a_in, lrec = a_sub, None
                if life is not None:                                           # L3
                    if ell is None: ell = LL.lifetimes(life['positions'], t, life['r'], a, life['horizon'])
                    a_life, lrec = LL.region_graph(a_sub, ell[np.ix_(nodes, nodes)], L, U, life['horizon'])
                    if lrec['cut']: a_in = a_life
                    lrec.update(used=lrec['cut'] > 0, fallback=False)
                maintainer = make(budget=region_budget - clk.now())            # S1: the build above counts in the budget
                luh_seen.add(('maintainer', maintainer.L, maintainer.U, maintainer.H))
                assert not maintainer.cache
                gs, hs, stage = maintainer(a_in, xy_sub, groups_local, seed_r)
                if lrec is not None and lrec['used']:
                    life_calls_cut += 1
                    lrec.update(first_stage=stage, first_v=clk.now(), first_stage_v_s=dict(maintainer.last_stage_v_s),
                                first_trials=list(maintainer.last_trials or []))
                    rest = region_budget - clk.now()                           # shared budget: what the first attempt left
                    if gs is None and rest > 0:                                # no legal proposal on the persistent graph
                        maintainer = make(budget=rest); assert not maintainer.cache
                        gs, hs, stage = maintainer(a_sub, xy_sub, groups_local, seed_r)
                        life_fallbacks += 1; life_fallback_proposals += gs is not None
                        lrec.update(fallback=True, fallback_stage=stage, fallback_budget=rest)
                    elif gs is None:
                        life_fallback_skipped += 1; lrec.update(fallback_skipped=True)
                v = clk.now()
                wall = time.perf_counter() - start; cpu = time.process_time() - c0
                new_groups = [sorted(nodes[i] for i in g) for g in gs] if gs is not None else None
                delay = max(1, math.ceil(w_scale * v))
                if zero_latency:
                    delay = 1
                    rel = t + 1
                else:
                    rel = max(t, busy_until) + delay
                    busy_until = rel
                rec = clk.record()
                call = dict(kind='local', cancelled_at=None, t_launch=t, t_release=rel, returned_stage=stage, outcome='censored', resolved_at=None, migration=None,
                            proposal_returned=gs is not None, region_nodes=len(nodes), region_clusters=len(region),
                            n_damaged=len(rids & bad_ids), n_placeholders=len(rids & placeholders), region_ids=sorted(rids),
                            seed=seed_r, v_s=v, delay=delay, queue_wait=rel - delay - t, stage_v_s=dict(maintainer.last_stage_v_s),
                            trials=list(maintainer.last_trials or []), milp_v=sum(m.get('charged', 0.) for m in rec['milps']),
                            clock=rec, wall_s=wall, cpu_s=cpu, b3=getattr(maintainer, 'last_b3', None),
                            grow=getattr(maintainer, 'last_grow', None),
                            n_straggler_singletons=len(rids & singletons), n_x_in_input=len(X.intersection(nodes)), life=lrec)
                calls.append(call)
                if region_log is not None and stage != 'atomic':
                    region_log(dict(k=len(calls) - 1, t=t, rindex=rindex, nodes=[int(v) for v in nodes], a=a_sub, xy=xy_sub,
                                    groups=groups_local, seed=seed_r, gamma=float(gamma), L=L, U=U, H=H, stage=stage, v=float(v),
                                    stage_v=dict(maintainer.last_stage_v_s)))
                pending.append(dict(rel=rel, ids=sorted(rids), nodes=nodes, new_groups=new_groups, call=call, k=len(calls) - 1))
                locked.update(rids)
                n_launch += 1
        locks = [cid for job in pending for cid in job['ids']]
        assert len(locks) == len(set(locks))
        tick.update(n_launched_regions=n_launch, n_gated_regions=n_gate)
        g_tick.update(locked_uavs=sum(len(groups[c]) for c in locks), singletons_after=len(singletons))
        tick.update(g_tick)
        tick['rb_inflight'] = any(job['call']['kind'] == 'rebuild' for job in pending)
        ticks.append(tick)
    assert luh_seen <= {('checker', L, U, H), ('gate', L, U), ('maintainer', L, U, H)}, luh_seen
    result = dict(M=M + M_split + M_rebuild, V=sum(c['v_s'] for c in calls), N=n, calls=len(calls), installs=installs, reject_illegal=reject_illegal,
                  failed=failed, failed_calls=sum(not c['proposal_returned'] for c in calls), gated_regions=gated_regions,
                  gated_regions_with_placeholders=gated_placeholder, calls_with_placeholders=sum(c['n_placeholders'] > 0 for c in calls),
                  censored=sum(c['outcome'] == 'censored' for c in calls), head_changes_install=hc_install,
                  head_changes_reelect=hc_reelect, luh_seen=sorted(luh_seen), placeholders_start=placeholders_start)
    result.update(rule_g=rule_g, damage=damage, M_install=M, M_split=M_split, head_changes_split=hc_split, splits=n_splits,
                  splits_legal=n_splits_legal, singletons_made=singletons_made,
                  singleton_log=singleton_log + [dict(info, t_merged=None, call=None, region_nodes=None) for _, info in sorted(single_info.items())])
    result.update(life=life is not None, life_horizon=None if life is None else life['horizon'], life_calls_cut=life_calls_cut,
                  life_fallbacks=life_fallbacks, life_fallback_proposals=life_fallback_proposals, life_fallback_skipped=life_fallback_skipped)
    result.update(skip_cached=skip_cached, reelect_now=reelect_now, trig=trig, triggers=len(rb_log),
                  rebuilds=dict(launched=len(rb_log), installed=sum(e['t_install'] is not None for e in rb_log),
                                censored=sum(e['t_install'] is None for e in rb_log)), rb_log=rb_log,
                  cancelled=sum(c['outcome'] == 'cancelled' for c in calls),
                  cancelled_wall_s=sum(c['wall_s'] for c in calls if c['outcome'] == 'cancelled'), M_rebuild=M_rebuild)
    return result, calls, ticks
