"""Q35 comparison methods (plan section 3.3): DSWCA (O1, O1n), CWCA (O2, O2n), FWCA (O3, O3n), each with its own
construction at tick 0 and its maintenance rules applied once per tick (1 tick = 1 Hello period). With maintain=False the
same classes give R0-1..R0-3 (own construction, members and heads never change afterwards).

Every method object has
  init(ctx)      construction on the tick-0 snapshot
  step(ctx)      one tick of maintenance on the current snapshot (no-op for R0-x)
  clusters()     [(members, head)] of the current clusters; pending / off-cluster UAVs are in no cluster
  ev             counters of the last call (F6 events and the computation counts of plan 4.4)

ctx = Ctx(...) holds the tick, adjacency, positions, per-tick velocity v(t) = x(t) - x(t-1) and acceleration
a(t) = v(t) - v(t-1) (zero at tick 0), the trace radius and (L, U, H). Energy is 1 and the interference term 0 (plan 3.3
neutral inputs). The bhcm modules are only called, never changed; where a rule needs a change (the "not above U" checks
of the aligned versions, and the maintenance rules that bhcm does not have) the code is written here and every choice
not fixed by the paper is listed in deviations.md (items marked D-xx in the comments).
"""
import math
from dataclasses import dataclass
import numpy as np
from bhcm import baselines_bounded as bb
from bhcm import baselines_native as bn


@dataclass
class Ctx:
    t: int
    a: np.ndarray
    xy: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    R: float
    L: int
    U: int
    H: int

    def __post_init__(self):
        self.n = len(self.a); self.nb = bn.neighbor_lists(self.a); self.nbset = [set(x) for x in self.nb]


def _ev(**kw):
    base = dict(checks=0, blocked_U=0, requests=0, reelect=0)
    base.update(kw); return base


# ================================================================================================= DSWCA
class DSWCA:
    """Wang et al. 2021. Construction = Algorithm 1 with the member window [L-1, U-1] (Q4, bb.dswca). Maintenance per tick:
    rule 2 (member out of its head's one-hop range -> pending), rule 3 (two heads closer than merge_f * R and adjacent:
    the lower-score head becomes a member of the higher one, the other members of its cluster become pending), the
    small-cluster option (D-03), then every pending UAV re-runs Algorithm 1 (D-02). The energy rule (H = 0.6) never fires.
    aligned: rule 3 only when the merged size stays <= U (plan 3.3). O1n differs only there (D-01)."""
    name = 'DSWCA'

    def __init__(self, L, U, aligned=True, merge_f=0.5, small='none', maintain=True):
        self.L, self.U, self.aligned, self.merge_f, self.small, self.maintain = L, U, aligned, merge_f, small, maintain
        self.m_lo, self.m_hi = L - 1, U - 1; self.c_take = int(math.floor((self.m_lo + self.m_hi) / 2. + 0.5))

    def scores(self, ctx):
        return bb.dswca_scores(bb.dswca_indicators(ctx.a, ctx.xy, ctx.vel))[0]

    def init(self, ctx):
        score = self.scores(ctx)
        part, log, _ = bb.dswca_cluster(ctx.a, ctx.xy, score, self.m_lo, self.m_hi, self.c_take)
        self.cl = {p['head']: set(p['members']) for p in part if not p['off_cluster']}
        self.pending = {p['head'] for p in part if p['off_cluster']}
        self.ev = _ev(heads=len(self.cl), pending=len(self.pending), **{k: v for k, v in log.items() if k != 'off'})

    def step(self, ctx):
        if not self.maintain:
            self.ev = _ev(pending=len(self.pending)); return
        score = self.scores(ctx); key = lambda i: (score[i], -i)
        ev = _ev(left=0, merged=0, dissolved=0, joined=0, new_heads=0)
        for h in sorted(self.cl):                                              # rule 2
            for v in sorted(self.cl[h] - {h}):
                if v not in ctx.nbset[h]:
                    self.cl[h].discard(v); self.pending.add(v); ev['left'] += 1
        if self.merge_f is not None:                                           # rule 3
            gone = set()
            for hi in sorted(self.cl, key=key, reverse=True):
                if hi in gone: continue
                for lo in sorted((j for j in ctx.nb[hi] if j in self.cl and j not in gone and key(j) < key(hi)), key=key, reverse=True):
                    if float(np.hypot(*(ctx.xy[hi] - ctx.xy[lo]))) >= self.merge_f * ctx.R: continue
                    if self.aligned:
                        ev['checks'] += 1
                        if len(self.cl[hi]) + 1 > self.U: ev['blocked_U'] += 1; continue
                    rest = self.cl.pop(lo) - {lo}; gone.add(lo); self.cl[hi].add(lo); self.pending |= rest; ev['merged'] += 1
        if self.small == 'dissolve':                                           # D-03: "M_i < c - delta: no head" branch
            for h in sorted(self.cl):
                if len(self.cl[h]) - 1 < self.m_lo:
                    self.pending |= self.cl.pop(h); ev['dissolved'] += 1
        if self.pending:                                                       # D-02: Algorithm 1 on the pending UAVs
            self.recluster(ctx, score, ev)
        ev.update(heads=len(self.cl), pending=len(self.pending)); self.ev = ev

    def recluster(self, ctx, score, ev):
        """Text copy of bb.dswca_cluster's two steps with the current clusters as the starting state: unassigned = the
        pending UAVs, members = the existing clusters (existing heads can take pending UAVs while |C| < U)."""
        nb = ctx.nb; xy = ctx.xy; m_lo, m_hi, c_take = self.m_lo, self.m_hi, self.c_take
        unassigned = set(self.pending); members = self.cl; deferred = set()

        def key(i):
            return (score[i], -i)

        def try_join(i):
            ev['requests'] += 1; ev['checks'] += 1
            cands = [y for y in nb[i] if y in members and len(members[y]) - 1 < m_hi]
            if not cands:
                return False
            y = max(cands, key=key)
            members[y].add(i)
            unassigned.discard(i)
            return True

        while True:
            cand = [i for i in unassigned if i not in deferred]
            if not cand:
                break
            i = max(cand, key=key)
            M = [j for j in nb[i] if j in unassigned and j != i]
            if len(M) >= m_lo:
                if len(M) <= m_hi:
                    take = M
                else:
                    take = sorted(M, key=lambda j: (float(np.hypot(*(xy[j] - xy[i]))), j))[:c_take]
                members[i] = {i, *take}
                unassigned.difference_update(members[i])
                deferred.difference_update(members[i]); ev['new_heads'] += 1
            elif try_join(i):
                ev['joined'] += 1
            else:
                deferred.add(i)
        for i in sorted(deferred, key=key, reverse=True):
            if i in unassigned and try_join(i):
                ev['joined'] += 1
        self.pending = unassigned

    def clusters(self):
        return [(sorted(ms), h) for h, ms in sorted(self.cl.items())]


# ================================================================================================= CWCA
class CWCA:
    """Li et al. 2025. Construction = capacity-constrained K-means++ (K = K*, Nmax = U, Q3 #1/#2) + Algorithm 2 (head and
    backup). Maintenance (section 4.3), with a Hello every tick:
      rule 2  a head that misses a member's Hello 3 times in a row removes it (the member becomes off-cluster)
      rule 3  a backup that misses the head's Hello 3 times in a row takes over; the old cluster's UAVs re-join (D-07)
      rule 1  an off-cluster UAV applies to the nearest head it hears (D-05); aligned: accepted only if the size stays
              <= U, else the next nearest heard head; none -> stays off-cluster. No new clusters are made.
    Links are symmetric, so rule 2 removes the backup in the same tick in which rule 3 would fire; rule_order picks
    which rule runs first (D-06, counted as ev['conflict_2_3']). A missing backup is re-elected by Algorithm 2 (D-08).
    small='dissolve' (D-25, review 08 must-fix 1): after rules 2 and 3, every cluster with fewer than L UAVs is dissolved
    and all its UAVs (head included) become off-cluster, so rule 1 of the same tick lets them join the nearest heard head."""
    name = 'CWCA'

    def __init__(self, L, U, K, seed, aligned=True, eta1=0.5, max_relaxation=None, rule_order='2first', maintain=True, misses=3,
                 small='none'):
        self.L, self.U, self.K, self.seed, self.aligned = L, U, K, seed, aligned
        self.eta = (eta1, 1. - eta1); self.max_relaxation = max_relaxation; self.rule_order = rule_order
        self.maintain = maintain; self.misses = misses; self.small = small

    def factors(self, ctx, nodes):
        vmax = float(np.linalg.norm(ctx.vel, axis=1).max()); amax = float(np.linalg.norm(ctx.acc, axis=1).max())   # D-09
        return bn.cwca_factors(ctx.a, ctx.xy, nodes, inrange=None, energy=None, velocities=ctx.vel, accelerations=ctx.acc,
                               vmax=vmax or None, amax=amax or None, eta=self.eta)

    def init(self, ctx):
        out = bn.cwca(ctx.a, ctx.xy, dict(K=self.K, Nmax=self.U, seed=self.seed, max_relaxation=self.max_relaxation,
                                          velocities=ctx.vel, accelerations=ctx.acc, eta=self.eta))
        self.cl = {i: dict(head=p['head'], members=set(p['members']), backup=p['backup']) for i, p in enumerate(out['partition'])}
        self.next_id = len(self.cl); self.off = set(); self.mmiss = {}; self.hmiss = {}
        self.ev = _ev(heads=len(self.cl), off=0, partition_info=out['meta']['partition_info'])

    def elect_backup(self, ctx, c, ev):
        others = sorted(c['members'] - {c['head']})
        if not others: c['backup'] = None; return
        f = self.factors(ctx, sorted(c['members'])); ev['reelect'] += 1
        c['backup'] = min(others, key=lambda i: (bn.cwca_weight(f[i]), -f[i]['n'], i))

    def step(self, ctx):
        if not self.maintain:
            self.ev = _ev(off=len(self.off)); return
        a = ctx.a; ev = _ev(removed=0, takeover=0, joined=0, conflict_2_3=0, rejected=0, dissolved=0)
        for cid, c in self.cl.items():                                          # Hello bookkeeping of this tick
            h = c['head']
            for v in c['members'] - {h}: self.mmiss[v] = 0 if a[h, v] else self.mmiss.get(v, 0) + 1
            b = c['backup']
            if b is not None: self.hmiss[cid] = 0 if a[h, b] else self.hmiss.get(cid, 0) + 1
            if b is not None and self.mmiss.get(b, 0) >= self.misses and self.hmiss[cid] >= self.misses: ev['conflict_2_3'] += 1
        for rule in (('2', '3') if self.rule_order == '2first' else ('3', '2')):
            self.rule2(ctx, ev) if rule == '2' else self.rule3(ctx, ev)
        if self.small == 'dissolve':                                           # D-25
            for cid in sorted(self.cl):
                c = self.cl[cid]
                if len(c['members']) < self.L:
                    del self.cl[cid]; self.hmiss.pop(cid, None); ev['dissolved'] += 1
                    for v in c['members']: self.off.add(v); self.mmiss.pop(v, None)
        self.rule1(ctx, ev)
        for c in self.cl.values():
            if c['backup'] is None or c['backup'] not in c['members']: self.elect_backup(ctx, c, ev)
        ev.update(heads=len(self.cl), off=len(self.off)); self.ev = ev

    def rule2(self, ctx, ev):
        for cid in sorted(self.cl):
            c = self.cl[cid]
            for v in sorted(c['members'] - {c['head']}):
                if self.mmiss.get(v, 0) >= self.misses:
                    c['members'].discard(v); self.off.add(v); self.mmiss.pop(v, None); ev['removed'] += 1
                    if c['backup'] == v: c['backup'] = None; self.hmiss.pop(cid, None)

    def rule3(self, ctx, ev):
        for cid in sorted(self.cl):
            c = self.cl[cid]; b = c['backup']
            if b is None or b not in c['members'] or self.hmiss.get(cid, 0) < self.misses: continue
            old = c['members'] - {b}; del self.cl[cid]; self.hmiss.pop(cid, None)
            nid = self.next_id; self.next_id += 1
            self.cl[nid] = dict(head=b, members={b}, backup=None); self.mmiss.pop(b, None)
            for v in old: self.off.add(v); self.mmiss.pop(v, None)
            ev['takeover'] += 1

    def rule1(self, ctx, ev):
        heads = {c['head']: cid for cid, c in self.cl.items()}
        for v in sorted(self.off):
            heard = sorted((h for h in ctx.nb[v] if h in heads), key=lambda h: (float(np.hypot(*(ctx.xy[h] - ctx.xy[v]))), h))
            if not heard: continue
            ev['requests'] += 1
            for h in heard:
                c = self.cl[heads[h]]
                if self.aligned:
                    ev['checks'] += 1
                    if len(c['members']) + 1 > self.U: ev['rejected'] += 1; continue
                c['members'].add(v); self.off.discard(v); self.mmiss[v] = 0; ev['joined'] += 1
                break

    def clusters(self):
        return [(sorted(c['members']), c['head']) for _, c in sorted(self.cl.items())]


# ================================================================================================= FWCA
def fwca_cluster_u(nb, score, unclustered, ch, cm, sizes, U, ev, max_rounds=None):
    """Text copy of bn.fwca_cluster (steps 2-7) with the aligned check: a UAV joins a CH only while the CH's cluster has
    fewer than U UAVs (steps 5 and 7); otherwise it stays unclustered and becomes a CH itself in a later round (step 4)."""
    key = bn._key(score)
    unclustered = set(unclustered)
    rounds = 0
    while unclustered:
        rounds += 1
        if max_rounds is not None and rounds > max_rounds:
            raise RuntimeError('FWCA clustering did not converge')
        cand = {i: [j for j in nb[i] if j in unclustered] for i in unclustered}
        new_ch = sorted(i for i in unclustered if all(key(i) > key(j) for j in cand[i]))      # step 4 (empty list -> CH)
        for i in new_ch:
            ch.add(i); sizes[i] = 1
            unclustered.discard(i)
        for i in sorted(unclustered):                                                           # step 5
            if cand[i]:
                top = max(cand[i], key=key)
                if top in ch:
                    ev['checks'] += 1
                    if sizes[top] < U:
                        cm[i] = top; sizes[top] += 1
                        unclustered.discard(i)
                    else: ev['blocked_U'] += 1
        for i in sorted(unclustered):                                                           # step 7
            chs = [j for j in nb[i] if j in ch]
            if chs:
                ev['checks'] += 1; ok = [j for j in chs if sizes[j] < U]
                if ok:
                    top = max(ok, key=key); cm[i] = top; sizes[top] += 1
                    unclustered.discard(i)
                else: ev['blocked_U'] += 1
    return rounds


class FWCA:
    """Wang et al. 2024. Construction = the seven-step clustering (section II-B), maintenance = rules 1-3 of II-C once per
    tick. Native (O3n) = bn.fwca / bn.fwca_maintain unchanged (merge size threshold sqrt(N)). Aligned (O3): construction
    and every join with the "not above U" check, merge threshold U, and a merge only when the merged size stays <= U
    (bn.fwca_maintain line 471 compares only the low cluster's size). let_threshold (ticks) and recluster_period are the
    grid parameters (plan 4.3); the period counts from tick 0.
    small='dissolve' (D-25, review 08 must-fix 1): after the tick's rules 1-3, every cluster with fewer than L UAVs is
    dissolved, its UAVs (head included) become off-cluster and try rule 1 at once (join the best-score head in range, with
    the U check in the aligned version); the ones left off-cluster go through rules 1 and 2 in the next tick."""
    name = 'FWCA'

    def __init__(self, L, U, N, aligned=True, let_threshold=30., recluster_period=None, maintain=True, small='none'):
        self.L, self.U, self.N, self.aligned, self.maintain = L, U, N, aligned, maintain
        self.let_threshold, self.period = float(let_threshold), recluster_period; self.small = small

    def params(self, ctx):
        return dict(N=self.N, R=ctx.R, let_threshold=self.let_threshold, recluster_period=self.period, t=ctx.t, t0=0)

    def score(self, ctx):
        return bn.fwca_scores(bn.fwca_indicators(ctx.a, ctx.xy, ctx.vel, self.N, ctx.R))

    def init(self, ctx):
        if not self.aligned:
            out = bn.fwca(ctx.a, ctx.xy, ctx.vel, self.params(ctx)); self.st = out['state']
            self.ev = _ev(heads=len(self.st['ch']), off=0); return
        ch, cm = set(), {}; sizes = {}; ev = _ev()
        fwca_cluster_u(ctx.nb, self.score(ctx), range(ctx.n), ch, cm, sizes, self.U, ev)
        self.st = dict(ch=ch, cm=cm, off=set()); ev.update(heads=len(ch), off=0); self.ev = ev

    def step(self, ctx):
        if not self.maintain:
            self.ev = _ev(off=len(self.st['off'])); return
        if not self.aligned:
            e = bn.fwca_maintain(ctx.a, ctx.xy, ctx.vel, self.st, self.params(ctx))
            self.ev = _ev(**e, heads=len(self.st['ch']), off=len(self.st['off']))
            self.ev['requests'] = e['switched'] + e['rejoined'] + e['merge_members_switched']
        else:
            self.ev = self.maintain_u(ctx)
        if self.small == 'dissolve': self.dissolve_small(ctx, self.ev)

    def dissolve_small(self, ctx, ev):
        """D-25: dissolve clusters with fewer than L UAVs; their UAVs apply rule 1 (join_best of bn.fwca_maintain, with the
        [U] check in the aligned version) in UAV index order, as rule 1 does."""
        ch, cm, off = self.st['ch'], self.st['cm'], self.st['off']; key = bn._key(self.score(ctx))
        sizes = {h: 1 for h in ch}
        for v, h in cm.items(): sizes[h] += 1
        gone = {h for h in ch if sizes[h] < self.L}; freed = set(gone)
        for v, h in list(cm.items()):
            if h in gone: del cm[v]; freed.add(v)
        ch.difference_update(gone); off.update(freed)
        for h in gone: del sizes[h]
        joined = 0
        for i in sorted(freed):
            chs = [j for j in ctx.nb[i] if j in ch]
            if self.aligned: chs = [j for j in chs if sizes[j] < self.U]                              # [U]
            if chs:
                cm[i] = max(chs, key=key); sizes[cm[i]] += 1; off.discard(i); joined += 1
        ev.update(dissolved=len(gone), dissolved_joined=joined, heads=len(ch), off=len(off))

    def maintain_u(self, ctx):
        """Text copy of bn.fwca_maintain with the aligned checks (marked [U])."""
        a = ctx.a; n = ctx.n; R = ctx.R; xy = ctx.xy; vel = ctx.vel; nb = ctx.nb; nbset = ctx.nbset
        let_threshold = self.let_threshold; size_threshold = self.U; period = self.period; U = self.U   # [U] threshold U
        score = self.score(ctx); key = bn._key(score)
        ch, cm, off = self.st['ch'], self.st['cm'], self.st['off']
        ev = _ev(detached=0, switched=0, rejoined=0, merged=0, merge_members_joined=0, merge_members_switched=0,
                 merge_members_off=0, elected=0, re_clustered_nodes=0, full_recluster=False, off_after=0, merge_blocked_U=0)
        if period is not None and ctx.t > 0 and ctx.t % int(period) == 0:
            ch.clear()
            cm.clear()
            off.clear()
            fwca_cluster_u(nb, score, range(n), ch, cm, {}, U, ev)                                   # [U]
            ev['full_recluster'] = True
            ev['off_after'] = 0; ev['heads'] = len(ch); ev['off'] = 0
            return ev
        sizes = {h: 1 for h in ch}                                                                   # [U] sizes kept current
        for v, h in cm.items():
            sizes[h] += 1

        def join_best(i, exclude=None):
            ev['requests'] += 1
            chs = [j for j in nb[i] if j in ch and j != exclude]
            ev['checks'] += bool(chs); ok = [j for j in chs if sizes[j] < U]                        # [U]
            if len(ok) < len(chs) and not ok: ev['blocked_U'] += 1
            if ok:
                cm[i] = max(ok, key=key); sizes[cm[i]] += 1
                return True
            return False

        for i in sorted(cm):                                                                         # rule 1
            h = cm[i]
            if h not in ch or h not in nbset[i]:
                del cm[i]
                off.add(i)
                if h in sizes: sizes[h] -= 1                                                         # [U]
                ev['detached'] += 1
        for i in sorted(off):
            if join_best(i):
                off.discard(i)
                ev['switched'] += 1
        for hi in sorted(ch, key=key, reverse=True):                                                 # rule 3
            if hi not in ch:
                continue
            for lo in sorted((j for j in nb[hi] if j in ch and key(j) < key(hi)), key=key, reverse=True):
                if lo not in ch:
                    continue
                if len(nb[hi]) == 0 or len(nb[lo]) == 0:
                    continue
                if bn.link_expiration_time(xy[hi], xy[lo], vel[hi], vel[lo], R) <= let_threshold:
                    continue
                if sizes[lo] >= size_threshold:
                    continue
                former = [v for v, h in cm.items() if h == lo]
                ev['checks'] += 1
                if sizes[hi] + 1 + sum(1 for v in former if hi in nbset[v]) > U:                    # [U] merged size <= U
                    ev['merge_blocked_U'] += 1; ev['blocked_U'] += 1
                    continue
                ch.discard(lo)
                ev['merged'] += 1
                cm[lo] = hi
                sizes[hi] += 1
                for v in sorted(former):
                    if hi in nbset[v]:
                        cm[v] = hi
                        sizes[hi] += 1
                        ev['merge_members_joined'] += 1
                    elif join_best(v, exclude=lo):
                        ev['merge_members_switched'] += 1
                    else:
                        del cm[v]
                        off.add(v)
                        ev['merge_members_off'] += 1
                del sizes[lo]
        for i in sorted(off):                                                                        # rule 1 again
            if join_best(i):
                off.discard(i)
                ev['rejoined'] += 1
        participants = {i for i in off if any(j in off for j in nb[i])}                              # rule 2
        if participants:
            before = set(ch)
            sub_nb = [[j for j in nb[i] if j in participants or j in ch] for i in range(n)]
            fwca_cluster_u(sub_nb, score, participants, ch, cm, sizes, U, ev)                        # [U]
            off.difference_update(participants)
            ev['elected'] = len(ch - before)
            ev['re_clustered_nodes'] = len(participants)
        ev['off_after'] = len(off); ev['heads'] = len(ch); ev['off'] = len(off)
        return ev

    def clusters(self):
        members = {h: [h] for h in sorted(self.st['ch'])}
        for v, h in self.st['cm'].items(): members[h].append(v)
        return [(sorted(ms), h) for h, ms in sorted(members.items())]
