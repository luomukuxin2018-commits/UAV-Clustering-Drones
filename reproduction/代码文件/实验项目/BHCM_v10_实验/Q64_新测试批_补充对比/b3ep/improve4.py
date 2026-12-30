"""Text copy from Q21_同类约束分簇对比/改进试验_开发集/improve4.py (top-level nodes: ROUNDS_A, Arm, _cluster_adjacency). Only the edits listed in EDITS.md differ."""
import math
import numpy as np
from bhcm.vendor.validation import validate_partition
from . import a4_improve as A
R, q, lib, alg1_a4 = A.R, A.q, A.lib, A.alg1_a4


ROUNDS_A = 50


class Arm:
    """Current partition with its hop sum, the caps and the timeline (CPU since the method started)."""
    def __init__(self, data, row, part, J, T0):
        self.a = data['adjacency']; self.nb = lib.neighbours(self.a); self.dist = q.Dist(self.nb); self.row = row
        self.L, self.U, self.H = row['L'], row['U'], row['H']; self.N = len(self.a)
        self.part = [dict(members=list(c['members']), head=c['head']) for c in part]; self.K = len(self.part); self.J = J
        self.T0 = T0; self.c0 = q.cpu(); self.calls = []; self.timeline = [dict(t=round(T0, 4), calls=0, J=J, source='start')]
        self.tried = set(); self.stop = None; self.rounds_a = []

    def used(self): return q.cpu() - self.c0
    # [Q35] capped() (CPU_CAP / PAIR_CALLS) is overridden by q23run.W2Arm.capped and is not copied

    def accept(self, cand, source):
        v = validate_partition(self.a, cand, self.L, self.U, self.H)
        assert v.valid and len(cand) == self.K and v.distance_sum < self.J, (self.row['id'], source, v.errors, v.distance_sum, self.J)
        self.part = cand; self.J = int(v.distance_sum)
        self.timeline.append(dict(t=round(self.T0 + self.used(), 4), calls=len(self.calls), J=self.J, source=source))

    def action_a(self):
        """S1 polish from the current heads, up to ROUNDS_A rounds; True when J dropped."""
        if self.J == self.N - self.K: return False                     # [Q35 E2] the 30 s CPU check (improve4.CPU_CAP) removed
        b, log = q.s1(self.nb, [c['head'] for c in self.part], self.dist, self.L, self.U, self.H, self.c0,
                      rounds=ROUNDS_A, floor=lambda k: self.N - k)
        self.rounds_a.append(len(log))
        if b is not None and b['J'] < self.J and len(b['partition']) == self.K:
            self.accept([dict(members=list(c['members']), head=c['head']) for c in b['partition']], 'A'); return True
        return False
    # [Q35] action_b (exact pair re-split, CPU-capped) is not used by B3E+ (step3.scan replaces it) and is not copied



def _cluster_adjacency(a, part):
    owner = np.empty(len(a), int)
    for i, c in enumerate(part): owner[c['members']] = i
    adj = [set() for _ in part]; u, v = np.nonzero(np.triu(a, 1)); ou, ov = owner[u], owner[v]; x = ou != ov
    for i, j in zip(ou[x], ov[x]): adj[int(i)].add(int(j)); adj[int(j)].add(int(i))
    return adj
