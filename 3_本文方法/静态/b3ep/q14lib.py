"""Text copy from Q14_切分对比/q14lib.py. Nodes unchanged; imports relocated."""
import time
import numpy as np


W = dict(E=0, S=0, P=0, M=0, Q=0, R=0, F=0)


def work():
    return dict(W)


def reset_work():
    for k in W: W[k] = 0


def neighbours(a):
    return [np.flatnonzero(row).tolist() for row in np.asarray(a, bool)]


def center(nb, m, H):
    """Same result as vendor center(): min (hop sum, head) over heads reaching all of m within H in G[m]."""
    allowed = set(m); best = None; n = len(m)
    for h in sorted(m):
        dist = {h: 0}; front = [h]; i = 0
        while i < len(front):
            v = front[i]; i += 1; W['E'] += len(nb[v])
            for w in nb[v]:
                if w in allowed and w not in dist:
                    dist[w] = dist[v] + 1; front.append(w)
        if len(dist) == n and max(dist.values()) <= H:
            opt = (sum(dist.values()), h)
            if best is None or opt < best: best = opt
    return best


def connected(nb, m, count=True):
    allowed = set(m); start = next(iter(allowed)); seen = {start}; st = [start]
    while st:
        v = st.pop()
        if count: W['E'] += len(nb[v])
        for w in nb[v]:
            if w in allowed and w not in seen: seen.add(w); st.append(w)
    return len(seen) == len(allowed)


def cpu():
    return time.process_time()


def _first_ok(log):
    return next((i + 1 for i, r in enumerate(log) if r.get('ok')), None)


def _copy_best(best):
    return None if best is None else (best[0], [list(m) for m in best[1]], list(best[2]))


def fiedler_order(nb, m, rng, noisy):
    """A4 ordering (plan r2 section 3.2): components of G[m] by (size desc, min id); inside a component of size > 2,
    sort by the Fiedler vector of its combinatorial Laplacian (sign: min-id entry >= 0), plus N(0, 0.1 std) noise
    when noisy; ties by id. Counter F += size^3 per eigendecomposition."""
    allowed = set(m); seen = set(); comps = []
    for s0 in sorted(m):
        if s0 in seen: continue
        seen.add(s0); comp = [s0]; st = [s0]
        while st:
            v = st.pop(); W['E'] += len(nb[v])
            for w in nb[v]:
                if w in allowed and w not in seen: seen.add(w); comp.append(w); st.append(w)
        comps.append(sorted(comp))
    comps.sort(key=lambda c: (-len(c), c[0])); order = []
    for comp in comps:
        if len(comp) <= 2: order += comp; continue
        idx = {v: i for i, v in enumerate(comp)}; k = len(comp); Lp = np.zeros((k, k))
        for v in comp:
            i = idx[v]; W['E'] += len(nb[v])
            for w in nb[v]:
                j = idx.get(w)
                if j is not None: Lp[i, j] = -1.0
            Lp[i, i] = -Lp[i].sum()
        W['F'] += k ** 3; f = np.linalg.eigh(Lp)[1][:, 1]
        if f[0] < 0: f = -f
        if noisy: f = f + rng.normal(0, 0.1 * float(f.std()), k)
        order += [v for _, v in sorted(zip(f.tolist(), comp))]
    return order


def _components(nb, n):
    comp = [-1] * n; out = []
    for s in range(n):
        if comp[s] >= 0: continue
        comp[s] = len(out); cur = [s]; st = [s]
        while st:
            v = st.pop(); W['E'] += len(nb[v])
            for w in nb[v]:
                if comp[w] < 0: comp[w] = comp[s]; cur.append(w); st.append(w)
        out.append(cur)
    return out


def bfs_dist(nb, n, src):
    dist = [-1] * n; dist[src] = 0; front = [src]; i = 0
    while i < len(front):
        v = front[i]; i += 1; W['E'] += len(nb[v])
        for w in nb[v]:
            if dist[w] < 0: dist[w] = dist[v] + 1; front.append(w)
    return dist
