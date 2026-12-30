"""Q38 checks of rule G (plan section 7, items 3, 4, 5, 8, 10, 11). Definitions only, no side effect on import.

Verifier is the controller hook of rule-G runs: it recomputes X_t on its own (plain breadth-first search, not scipy) and
checks every split, every set of region starts and every repair input as they happen; violations are counted, the first
ones kept as examples, and run.py writes them to verify.json. offline_x is the loop of 离线掉队统计/q38_straggler_count.py
(copied as text) returning the per-tick sets (check 10). check_calls is the release check (check 8, and the delayed-install
damage of check 11).
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from bhcm.maintenance2 import Checker

KINDS = ('x_mismatch', 'split_not_mixed', 'split_inexact', 'split_head', 'split_ids', 'untouched_changed', 'unlocked_mixed',
         'singleton_set', 'placeholder_changed', 'small_start', 'empty_region', 'empty_cluster', 'x_in_input')


def bfs_small(a, L):
    """UAVs whose component (breadth-first search on the adjacency rows) has fewer than L UAVs."""
    a = np.asarray(a, bool); n = len(a); comp = np.full(n, -1); sizes = []
    for s in range(n):
        if comp[s] >= 0: continue
        k = len(sizes); comp[s] = k; stack = [s]; c = 0
        while stack:
            u = stack.pop(); c += 1
            for w in np.flatnonzero(a[u]):
                if comp[w] < 0: comp[w] = k; stack.append(int(w))
        sizes.append(c)
    return {v for v in range(n) if sizes[comp[v]] < L}


def head_rule(chk, g, h):
    """Plan R3 and deviation D1, written again from the plan text."""
    if h in g and chk.head_ok(g, h): return h
    best = chk.best_head(g)
    if best is not None: return best[1]
    return h if h in g else min(g)


class Verifier:
    def __init__(self, L, U, H):
        self.L, self.U, self.H = L, U, H
        self.counts = {k: 0 for k in KINDS}; self.examples = []; self.X = None; self.t = None
        self.splits = self.starts_seen = self.launches = 0

    def bad(self, kind, t, **info):
        self.counts[kind] += 1
        if len(self.examples) < 20: self.examples.append(dict(kind=kind, t=t, **info))

    def split(self, t, a, X, before, groups, heads, locked, placeholders, singletons, log):
        own = bfs_small(a, self.L); self.X, self.t = own, t
        if own != set(X): self.bad('x_mismatch', t, n_own=len(own), n_ctrl=len(X))
        chk = Checker(a, self.L, self.U, self.H)
        for e in log:
            old = before[e['old_id']]; s = [v for v in old if v in own]; r = [v for v in old if v not in own]
            self.splits += 1
            if not (s and r): self.bad('split_not_mixed', t, old_id=e['old_id'])
            if e['trimmed'] != sorted(r) or e['singles'] != sorted(s): self.bad('split_inexact', t, old_id=e['old_id'])
            if r and e['trimmed_head'] != head_rule(chk, sorted(r), e['old_head']): self.bad('split_head', t, old_id=e['old_id'])
        gone = {e['old_id'] for e in log}
        new_ids = sorted(set(groups) - set(before))
        want = [e['trimmed'] for e in sorted(log, key=lambda e: e['old_id']) if e['trimmed']] + [[v] for v in sorted(v for e in log for v in e['singles'])]
        if [groups[i] for i in new_ids] != want or set(before) - set(groups) != gone or (new_ids and min(new_ids) <= max(before)):
            self.bad('split_ids', t)
        for cid, g in before.items():
            if cid not in gone and groups.get(cid) != g: self.bad('untouched_changed', t, cid=cid)
        for cid, g in groups.items():
            if cid not in locked and 0 < sum(v in own for v in g) < len(g): self.bad('unlocked_mixed', t, cid=cid)
        for cid in new_ids[len(want) - sum(len(e['singles']) for e in log):]:
            if cid not in singletons or cid in placeholders: self.bad('singleton_set', t, cid=cid)
        if not placeholders <= set(before) or placeholders & singletons: self.bad('placeholder_changed', t)

    def starts(self, t, groups, start_ids):
        assert t == self.t
        self.starts_seen += len(start_ids)
        for cid in start_ids:
            if all(v in self.X for v in groups[cid]): self.bad('small_start', t, cid=cid)

    def launch(self, t, nodes, groups_local, rids):
        assert t == self.t
        self.launches += 1
        if not nodes: self.bad('empty_region', t)
        if any(not g for g in groups_local) or not groups_local: self.bad('empty_cluster', t)
        if self.X.intersection(nodes): self.bad('x_in_input', t, n=len(self.X.intersection(nodes)), rids=sorted(rids))

    def report(self):
        return dict(counts=self.counts, violations=sum(self.counts.values()), examples=self.examples, splits=self.splits,
                    starts=self.starts_seen, launches=self.launches)


def check_calls(calls, zero_latency):
    """Every resolved call resolves at its release tick; under Z every release is launch + 1 (check 8)."""
    late = [k for k, c in enumerate(calls) if c['resolved_at'] is not None and c['resolved_at'] != c['t_release']]
    z = [k for k, c in enumerate(calls) if zero_latency and c['t_release'] != c['t_launch'] + 1]
    return dict(calls=len(calls), late=len(late), not_t_plus_1=len(z), passed=not late and not z)


def offline_x(path, L):
    """Per-tick X_t from the trace file: the loop of 离线掉队统计/q38_straggler_count.py, copied as text."""
    z = np.load(path, allow_pickle=False)
    pos = z['positions']; r = float(z['radius']); bb = z['bad_bits']
    T, N = pos.shape[0], pos.shape[1]; iu = np.triu_indices(N, 1); M = len(iu[0])
    out = []
    for t in range(T):
        xy = pos[t]; dd = np.sum((xy[:, None] - xy[None]) ** 2, axis=-1)
        bad = np.zeros((N, N), bool); bad[iu] = np.unpackbits(bb[t], count=M).astype(bool); bad |= bad.T
        a = (dd <= r * r) & ~bad; np.fill_diagonal(a, False)
        _, lab = connected_components(csr_matrix(a), directed=False)
        sz = np.bincount(lab)[lab]
        out.append(np.flatnonzero(sz < L).tolist())
    return out
