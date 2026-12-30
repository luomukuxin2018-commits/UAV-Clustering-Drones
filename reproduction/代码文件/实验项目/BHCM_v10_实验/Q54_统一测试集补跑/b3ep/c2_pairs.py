"""Text copy from Q21_同类约束分簇对比/改进试验_开发集/c2_pairs.py (top-level nodes: random_tree, tree_best). Only the edits listed in EDITS.md differ."""
import numpy as np
from . import improve4 as I4
R, q, lib = I4.R, I4.q, I4.lib


def random_tree(n, edges, rng):
    parent = list(range(n)); tree = [[] for _ in range(n)]

    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for e in rng.permutation(len(edges)):
        u, w = edges[int(e)]; ru, rw = find(u), find(w)
        if ru != rw: parent[ru] = rw; tree[u].append(w); tree[w].append(u)
    return tree


def tree_best(nb, members, L, U, H, T, rng):
    """Best legal cut over T random spanning trees: (hop sum, [part A, part B]) or None."""
    m = list(members); idx = {v: i for i, v in enumerate(m)}; n = len(m)
    edges = [(idx[u], idx[w]) for u in m for w in nb[u] if w in idx and idx[u] < idx[w]]
    best = None; memo = {}
    for _ in range(T):
        tree = random_tree(n, edges, rng); root = 0; order = [root]; par = {root: -1}
        for v in order:
            for w in tree[v]:
                if w not in par: par[w] = v; order.append(w)
        size = [1] * n
        for v in reversed(order[1:]): size[par[v]] += size[v]
        for v in order[1:]:
            if not (L <= size[v] <= U and L <= n - size[v] <= U): continue
            side = set(); st = [v]
            while st:
                x = st.pop(); side.add(x); st += [w for w in tree[x] if w != par[x] and w not in side]
            key = frozenset(side)
            if key not in memo:
                A_ = sorted(m[i] for i in side); B_ = sorted(m[i] for i in range(n) if i not in side)
                ca, cb = lib.center(nb, A_, H), lib.center(nb, B_, H)
                memo[key] = None if not (ca and cb) else (ca[0] + cb[0], A_, B_)
            if memo[key] is not None and (best is None or memo[key][0] < best[0]): best = memo[key]
    return best
