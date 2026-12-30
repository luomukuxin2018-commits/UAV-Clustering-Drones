"""Text copy from Q21_同类约束分簇对比/改进试验_开发集/improve4.py. Nodes unchanged; imports relocated."""
import math
import numpy as np
from bhcm.vendor.validation import validate_partition
from . import a4_improve as A
R, q, lib, alg1_a4 = A.R, A.q, A.lib, A.alg1_a4


PAIR_CALLS = 400


CPU_CAP = 30.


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
    def capped(self): return self.used() >= CPU_CAP or len(self.calls) >= PAIR_CALLS

    def accept(self, cand, source):
        v = validate_partition(self.a, cand, self.L, self.U, self.H)
        assert v.valid and len(cand) == self.K and v.distance_sum < self.J, (self.row['id'], source, v.errors, v.distance_sum, self.J)
        self.part = cand; self.J = int(v.distance_sum)
        self.timeline.append(dict(t=round(self.T0 + self.used(), 4), calls=len(self.calls), J=self.J, source=source))

    def action_a(self):
        """S1 polish from the current heads, up to ROUNDS_A rounds; True when J dropped."""
        if self.J == self.N - self.K or self.used() >= CPU_CAP: return False
        b, log = q.s1(self.nb, [c['head'] for c in self.part], self.dist, self.L, self.U, self.H, self.c0,
                      rounds=ROUNDS_A, floor=lambda k: self.N - k)
        self.rounds_a.append(len(log))
        if b is not None and b['J'] < self.J and len(b['partition']) == self.K:
            self.accept([dict(members=list(c['members']), head=c['head']) for c in b['partition']], 'A'); return True
        return False

    def action_b(self):
        """Pair re-splits until a full scan gives nothing or a cap is reached; True when J dropped at least once."""
        gained = False
        while self.J > self.N - self.K:
            if self.capped(): self.stop = 'calls' if len(self.calls) >= PAIR_CALLS else 'cpu'; break
            adj = _cluster_adjacency(self.a, self.part)
            cost = [lib.center(self.nb, c['members'], self.H)[0] for c in self.part]
            order = sorted(range(self.K), key=lambda i: (-cost[i] / len(self.part[i]['members']), i))
            improved = False
            for i in order:
                for j in sorted(adj[i], key=lambda j: (-cost[j] / len(self.part[j]['members']), j)):
                    if self.capped(): break
                    nodes = sorted(self.part[i]['members'] + self.part[j]['members']); key = tuple(nodes)
                    if key in self.tried: continue
                    if cost[i] + cost[j] == len(nodes) - 2: self.tried.add(key); continue      # pair already at its floor
                    left = CPU_CAP - self.used()
                    c1 = q.cpu()
                    r = q.solve_rooted_nl(self.a[np.ix_(nodes, nodes)], self.L, self.U, self.H, 2, True, timeout=left)
                    self.tried.add(key)
                    self.calls.append(dict(n=len(nodes), status=r.status, cpu=round(q.cpu() - c1, 4)))
                    if not r.groups: continue
                    new = [dict(members=sorted(nodes[v] for v in g), head=nodes[h]) for g, h in zip(r.groups, r.heads)]
                    cn = [lib.center(self.nb, c['members'], self.H) for c in new]
                    if any(x is None for x in cn): continue
                    if cn[0][0] + cn[1][0] < cost[i] + cost[j]:
                        new = [dict(members=c['members'], head=x[1]) for c, x in zip(new, cn)]
                        self.accept([c for k, c in enumerate(self.part) if k not in (i, j)] + new, 'B')
                        improved = gained = True; break
                if improved or self.capped(): break
            if not improved:
                if not self.capped(): self.stop = 'no_gain'
                break
        else:
            self.stop = 'floor'
        return gained


def _cluster_adjacency(a, part):
    owner = np.empty(len(a), int)
    for i, c in enumerate(part): owner[c['members']] = i
    adj = [set() for _ in part]; u, v = np.nonzero(np.triu(a, 1)); ou, ov = owner[u], owner[v]; x = ou != ov
    for i, j in zip(ou[x], ov[x]): adj[int(i)].add(int(j)); adj[int(j)].add(int(i))
    return adj
