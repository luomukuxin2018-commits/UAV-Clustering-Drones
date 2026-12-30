"""Text copy from Q21_同类约束分簇对比/改进试验_开发集/step3.py. Nodes unchanged; imports relocated."""
import numpy as np
from bhcm.vendor.validation import validate_partition
from . import improve4 as I4
from . import ils as S
from . import c2_pairs as C2
R, q, lib = I4.R, I4.q, I4.lib


TREE_T = 30


class Step3Arm(S.IlsArm):
    def __init__(self, data, row, part, J, T0, mode, rng_tree):
        super().__init__(data, row, part, J, T0)
        self.mode = mode; self.rng_tree = rng_tree; self.tried_tree = set(); self.tree_calls = 0
        self.equal_moves = 0; self.equal_left = 0; self.seen_equal = set()

    def local(self):
        self.equal_left = self.K
        while True:
            ga = self.action_a()
            if self.mode == 'E': gb = self.scan('exact')
            elif self.mode in ('T', 'T3'): gb = self.scan('tree')
            else:
                gb = self.scan('tree')
                if not gb and not self.capped(): gb = self.scan('exact')
            if not (ga or gb) or self.capped() or self.J == self.N - self.K: break

    def solve(self, kind, nodes):
        """(hop sum, [members A, members B]) of the method's cut of the merged pair, or None."""
        if kind == 'tree':
            self.tree_calls += 1; b = C2.tree_best(self.nb, nodes, self.L, self.U, self.H, TREE_T, self.rng_tree)
            return None if b is None else (b[0], [b[1], b[2]])
        c1 = q.cpu(); r = q.solve_rooted_nl(self.a[np.ix_(nodes, nodes)], self.L, self.U, self.H, 2, True, timeout=S.CPU_CAP - self.used())
        self.calls.append(dict(n=len(nodes), status=r.status, cpu=round(q.cpu() - c1, 4)))
        if not r.groups: return None
        groups = [sorted(nodes[v] for v in g) for g in r.groups]; cs = [lib.center(self.nb, g, self.H) for g in groups]
        return None if any(x is None for x in cs) else (cs[0][0] + cs[1][0], groups)

    def sideways(self, cand):
        v = validate_partition(self.a, cand, self.L, self.U, self.H)
        assert v.valid and len(cand) == self.K and v.distance_sum == self.J, (self.row['id'], 'equal', v.errors)
        self.part = cand; self.equal_moves += 1; self.equal_left -= 1

    def scan(self, kind):
        """improve4.Arm.action_b with the re-split method `kind`; True when J dropped at least once."""
        tried = self.tried if kind == 'exact' else self.tried_tree; gained = False
        while self.J > self.N - self.K:
            if self.capped(): self.stop = 'cpu'; break
            adj = I4._cluster_adjacency(self.a, self.part)
            cost = [lib.center(self.nb, c['members'], self.H)[0] for c in self.part]
            order = sorted(range(self.K), key=lambda i: (-cost[i] / len(self.part[i]['members']), i))
            moved = False
            for i in order:
                for j in sorted(adj[i], key=lambda j: (-cost[j] / len(self.part[j]['members']), j)):
                    if self.capped(): break
                    nodes = sorted(self.part[i]['members'] + self.part[j]['members']); key = tuple(nodes)
                    if key in tried: continue
                    if cost[i] + cost[j] == len(nodes) - 2: tried.add(key); continue
                    res = self.solve(kind, nodes); tried.add(key)
                    if res is None: continue
                    J2, groups = res
                    new = [dict(members=g, head=lib.center(self.nb, g, self.H)[1]) for g in groups]
                    rest = [c for k, c in enumerate(self.part) if k not in (i, j)]
                    if J2 < cost[i] + cost[j]:
                        self.accept(rest + new, kind); moved = gained = True; break
                    if self.mode in ('TE3', 'T3') and J2 == cost[i] + cost[j] and self.equal_left > 0:
                        cut = frozenset(tuple(g) for g in groups)
                        cur = frozenset(tuple(sorted(self.part[k]['members'])) for k in (i, j))
                        if cut != cur and cut not in self.seen_equal:
                            self.seen_equal.update((cut, cur)); self.sideways(rest + new); moved = True; break
                if moved or self.capped(): break
            if not moved:
                if not self.capped(): self.stop = 'no_gain'
                break
        return gained
