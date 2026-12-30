"""Q35 per-tick readings (plan section 6). The checks are the Q33/Q34 ones: bhcm.maintenance2.Checker.head_ok for
A_node (cluster legal and the method's own head reaches all members within H hops inside the cluster) and
Checker.legal_cluster for A_node' (some member does). UAVs in no cluster count as unserved.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from bhcm.maintenance2 import Checker
from bhcm.vendor.maint import bits
import traces as T


def label(n, clusters):
    """Per-UAV cluster index (-1 = none) and head (-1 = none)."""
    cid = np.full(n, -1, np.int32); head = np.full(n, -1, np.int32)
    for k, (ms, h) in enumerate(clusters):
        ms = list(ms)
        assert (cid[ms] == -1).all(), 'UAV in two clusters'
        cid[ms] = k; head[ms] = h
    return cid, head


def tick(chk, n, L, U, clusters):
    """served (A_node), served2 (A_node'), cid, head and the UAV counts of each reason."""
    served = np.zeros(n, bool); served2 = np.zeros(n, bool); why = dict(small=0, large=0, hop=0, off=0)
    cid, head = label(n, clusters)
    for ms, h in clusters:
        ms = list(ms); m = len(ms)
        if m < L: why['small'] += m
        elif m > U: why['large'] += m
        elif chk.head_ok(ms, h): served[ms] = True
        else: why['hop'] += m
        if L <= m <= U and chk.legal_cluster(bits(ms)): served2[ms] = True
    why['off'] = int((cid < 0).sum())
    return served, served2, cid, head, why


def lower_bound_free(a, cid, head, L, U, H):
    """Two descriptive readings of one tick from the archive (review 08 must-fix 1). served_nolb: the cluster has at most
    U UAVs and its head reaches all members within H hops inside the cluster (A_node without the lower bound L; a cluster
    of one counts). small: UAV counts in clusters below L, split into size 1, size 2 and size 3..L-1."""
    chk = Checker(a, 1, U, H); served = np.zeros(len(cid), bool); small = dict(s1=0, s2=0, s3=0)
    for k in np.unique(cid[cid >= 0]):
        ms = np.flatnonzero(cid == k).tolist(); m = len(ms)
        if chk.head_ok(ms, int(head[ms[0]])): served[ms] = True
        if m < L: small['s1' if m == 1 else 's2' if m == 2 else 's3'] += m
    return served, small


def changes(prev_cid, prev_head, cid, head):
    """One-to-one matching of the clusters of two consecutive ticks by largest member overlap (Hungarian). A UAV changes
    cluster when its cluster now is unmatched or matched to another cluster than its previous one; UAVs that enter or
    leave the clustered set count too (reported apart). Head changes = matched pairs whose heads differ."""
    a, b = prev_cid, cid; both = (a >= 0) & (b >= 0)
    out = dict(changed=0, moved=0, joined=int(((a < 0) & (b >= 0)).sum()), left=int(((a >= 0) & (b < 0)).sum()), head_changes=0)
    if both.any():
        na, nb_ = int(a.max()) + 1, int(b.max()) + 1
        ov = np.zeros((na, nb_), np.int32); np.add.at(ov, (a[both], b[both]), 1)
        r, c = linear_sum_assignment(-ov); keep = ov[r, c] > 0; r, c = r[keep], c[keep]
        match = np.full(nb_, -1); match[c] = r
        out['moved'] = int((match[b[both]] != a[both]).sum())
        hp = {}; hn = {}
        for k in range(len(a)):
            if a[k] >= 0: hp[a[k]] = prev_head[k]
            if b[k] >= 0: hn[b[k]] = head[k]
        out['head_changes'] = int(sum(hp[i] != hn[j] for i, j in zip(r, c)))
    out['changed'] = out['moved'] + out['joined'] + out['left']
    return out


class Recorder:
    """Accumulates one arm's per-tick readings and the per-tick archive."""

    def __init__(self, n, L, U, H, ticks):
        self.n, self.L, self.U, self.H = n, L, U, H
        self.served = np.zeros((ticks, n), bool); self.served2 = np.zeros((ticks, n), bool)
        self.cid = np.full((ticks, n), -1, np.int16); self.head = np.full((ticks, n), -1, np.int16)
        self.rows = []

    def add(self, t, chk, clusters, cap, cap_ex, extra=None):
        s, s2, cid, head, why = tick(chk, self.n, self.L, self.U, clusters)
        self.served[t], self.served2[t], self.cid[t], self.head[t] = s, s2, cid, head
        ch = changes(self.cid[t - 1].astype(np.int32), self.head[t - 1].astype(np.int32), cid, head) if t else None
        row = dict(t=t, served=int(s.sum()), served2=int(s2.sum()), cap=cap, cap_ex=cap_ex, clusters=len(clusters), why=why)
        if ch: row.update(ch)
        if extra: row.update(extra)
        self.rows.append(row)

    def summary(self, excluded_mask=None):
        S = sum(r['served'] for r in self.rows); S2 = sum(r['served2'] for r in self.rows); C = sum(r['cap'] for r in self.rows)
        n, T_ = self.n, len(self.rows)
        out = dict(A_node=S / (n * T_), A_node2=S2 / (n * T_), ratio_cap=S / C if C else None, ratio_cap2=S2 / C if C else None,
                   ratio_cap_tickmean=float(np.mean([r['served'] / r['cap'] for r in self.rows if r['cap']])) if C else None,
                   at_cap_share=float(np.mean([r['served'] >= r['cap'] for r in self.rows])),
                   all_served_share=float(np.mean([r['served'] == n for r in self.rows])),
                   why={k: sum(r['why'][k] for r in self.rows) / (n * T_) for k in ('small', 'large', 'hop', 'off')},
                   changed_per_tick=float(np.mean([r['changed'] for r in self.rows[1:]])) if T_ > 1 else 0.,
                   moved_per_tick=float(np.mean([r['moved'] for r in self.rows[1:]])) if T_ > 1 else 0.,
                   head_changes_per_tick=float(np.mean([r['head_changes'] for r in self.rows[1:]])) if T_ > 1 else 0.,
                   clusters_mean=float(np.mean([r['clusters'] for r in self.rows])))
        if excluded_mask is not None:                                   # (8,12,3): drop UAV-ticks in 13-15 blocks
            keep = ~excluded_mask; Sx = int((self.served & keep).sum()); Cx = sum(r['cap_ex'] for r in self.rows)
            out.update(A_node_ex=Sx / max(int(keep.sum()), 1), ratio_cap_ex=Sx / Cx if Cx else None, excluded_uav_ticks=int(excluded_mask.sum()))
        return out

    def archive(self):
        return dict(served=np.packbits(self.served, axis=1), served2=np.packbits(self.served2, axis=1), cid=self.cid, head=self.head)


def scene(a, a_prev_inrange, inrange, L, U, H):
    """Per-tick scene record for one constraint set: degree, components, servable bound, Lemma-1 failures, the (8,12,3)
    13-15 deduction mask, link turnover by motion, and the single-cluster hop diagnostic (review 06 suggestion 6)."""
    n = len(a); ncomp, lab = connected_components(csr_matrix(a), directed=False); sizes = np.bincount(lab, minlength=ncomp)
    cap = int(sum(T.servable_cap(int(c), L, U) for c in sizes))
    fail = [b for b in range(ncomp) if sizes[b] >= L and not T.lemma1_ok(int(sizes[b]), L, U)]
    ex_mask = np.isin(lab, fail) if fail else np.zeros(n, bool)
    cap_ex = cap - int(sum(T.servable_cap(int(sizes[b]), L, U) for b in fail))
    lost = 0
    for b in np.flatnonzero((sizes >= L) & (sizes <= min(2 * L - 1, U))):
        idx = np.flatnonzero(lab == b)
        if shortest_path(csr_matrix(a[np.ix_(idx, idx)]), unweighted=True, directed=False).max(axis=1).min() > H: lost += len(idx)
    turn = None
    if a_prev_inrange is not None:
        prev = int(np.triu(a_prev_inrange, 1).sum())
        turn = int(np.triu(a_prev_inrange ^ inrange, 1).sum()) / prev if prev else None
    return dict(deg=float(a.sum() / n), comps=int(ncomp), cap=cap, cap_ex=cap_ex, lemma1_fail_blocks=len(fail),
                lemma1_fail_uavs=int(ex_mask.sum()), below_L_uavs=int(sizes[sizes < L].sum()), hop_lost=lost, link_turnover=turn), ex_mask


def one_hop_reference(a, L, U):
    """Plan 3.2: achievable value (greedy one-hop clusters) and upper bound of one-hop clustering on a snapshot."""
    n = len(a); nb = [set(np.flatnonzero(r).tolist()) for r in a]; free = set(range(n)); got = 0
    while True:
        cand = [v for v in free if len(nb[v] & free) >= L - 1]
        if not cand: break
        v = max(cand, key=lambda x: (len(nb[x] & free), -x))
        take = sorted(nb[v] & free)[:U - 1] if len(nb[v] & free) > U - 1 else sorted(nb[v] & free)
        free -= {v, *take}; got += 1 + len(take)
    deg = np.array([len(x) for x in nb]); hub = deg >= L - 1
    upper = int(sum(1 for v in range(n) if hub[v] or any(hub[w] for w in nb[v])))
    return dict(achievable=got, upper=upper)
