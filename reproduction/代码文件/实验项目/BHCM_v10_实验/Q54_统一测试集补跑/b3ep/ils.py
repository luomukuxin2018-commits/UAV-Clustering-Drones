"""Text copy from Q21_同类约束分簇对比/改进试验_开发集/ils.py (top-level nodes: SHAKE, TREES, IlsArm, random_cut). Only the edits listed in EDITS.md differ."""
import numpy as np
from bhcm.vendor.validation import validate_partition
from . import improve4 as I4
R, q, lib = I4.R, I4.q, I4.lib


SHAKE = 3


TREES = 20


class IlsArm(I4.Arm):
    """improve4.Arm with the CPU cap only (no pair-solve cap) and a best-so-far record."""
    # [Q35] capped() (ils.CPU_CAP) is overridden by q23run.W2Arm.capped and is not copied

    def local(self):
        while True:
            ga = self.action_a(); gb = self.action_b()
            if not (ga or gb) or self.capped() or self.J == self.N - self.K: break

    def accept(self, cand, source):
        v = validate_partition(self.a, cand, self.L, self.U, self.H)
        assert v.valid and len(cand) == self.K and v.distance_sum < self.J, (self.row['id'], source, v.errors)
        self.part = cand; self.J = int(v.distance_sum)
        if self.J < self.best_J: self.note_best(source)

    def note_best(self, source):
        self.best_J = self.J; self.best = [dict(members=list(c['members']), head=c['head']) for c in self.part]
        self.timeline.append(dict(t=round(self.T0 + self.used(), 4), calls=len(self.calls), J=self.J, source=source))


def random_cut(nb, members, L, U, H, rng):
    """Two legal clusters from the merged UAVs by cutting a random spanning tree, or None."""
    m = list(members); idx = {v: i for i, v in enumerate(m)}; n = len(m)
    edges = [(idx[u], idx[w]) for u in m for w in nb[u] if w in idx and idx[u] < idx[w]]
    for _ in range(TREES):
        parent = list(range(n))

        def find(x):
            while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
            return x
        tree = [[] for _ in range(n)]
        for e in rng.permutation(len(edges)):
            u, w = edges[int(e)]; ru, rw = find(u), find(w)
            if ru != rw: parent[ru] = rw; tree[u].append(w); tree[w].append(u)
        root = int(rng.integers(n)); order = [root]; par = {root: -1}
        for v in order:
            for w in tree[v]:
                if w not in par: par[w] = v; order.append(w)
        if len(order) < n: return None                       # merged pair not connected (cannot happen for two legal clusters)
        size = [1] * n
        for v in reversed(order[1:]): size[par[v]] += size[v]
        cand = [v for v in order[1:] if L <= size[v] <= U and L <= n - size[v] <= U]
        for v in rng.permutation(cand) if cand else []:
            v = int(v); side = set(); st = [v]
            while st:
                x = st.pop(); side.add(x); st += [w for w in tree[x] if w != par[x] and w not in side]
            A = sorted(m[i] for i in side); B = sorted(m[i] for i in range(n) if i not in side)
            ca, cb = lib.center(nb, A, H), lib.center(nb, B, H)
            if ca and cb: return [dict(members=A, head=ca[1]), dict(members=B, head=cb[1])]
    return None
