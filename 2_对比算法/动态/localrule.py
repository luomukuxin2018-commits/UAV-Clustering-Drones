"""Q62 section 2: head, trim, small, join, and optional creation in this order."""
from collections import Counter
from bhcm.maintenance2 import Checker
from bhcm.vendor.maint import bits


def hops(ctx, nodes, head):
    dist = {head: 0}
    front = {head}
    for depth in range(1, ctx.H + 1):
        front = set().union(*(ctx.nbset[v] for v in front)) & nodes - dist.keys()
        dist.update((v, depth) for v in front)
    return dist


class LocalRule:
    def __init__(self, version):
        self.version = version

    def init_from(self, groups, heads, ctx):
        self.cl = {i: (set(g), h) for i, (g, h) in enumerate(zip(groups, heads))}
        self.next_id = len(self.cl)
        self.ev = Counter()

    def clusters(self):
        return [(sorted(g), h) for _, (g, h) in sorted(self.cl.items())]

    def step(self, ctx):
        chk = Checker(ctx.a, ctx.L, ctx.U, ctx.H)
        self.ev = Counter()
        # 1. Keep a valid current head; otherwise choose best_head.
        for cid, (g, h) in list(self.cl.items()):
            if len(hops(ctx, g, h)) != len(g):
                best = chk.best_head(g)
                if best is not None:
                    self.cl[cid] = (g, best[1])
                    self.ev['reelect'] += 1
                    assert chk.legal_cluster(bits(g)) and chk.head_ok(g, best[1])
        # 2. The retained H-hop ball already satisfies rule 1 with its current head.
        for cid, (g, h) in list(self.cl.items()):
            reached = set(hops(ctx, g, h))
            if reached != g:
                self.cl[cid] = (reached, h)
                self.ev['trimmed'] += len(g - reached)
                if len(reached) >= ctx.L:
                    assert chk.legal_cluster(bits(reached)) and chk.head_ok(reached, h)
        # 3. A merge reduces the number of clusters, including two small clusters.
        small = [i for i, (g, _) in self.cl.items() if len(g) < ctx.L]
        while small:
            cid = min(small)
            g, _ = self.cl[cid]
            candidates = []
            if self.version == 'c':
                for j, (other, _) in self.cl.items():
                    if j == cid or len(g) + len(other) > ctx.U:
                        continue
                    if not any(ctx.nbset[v] & other for v in g):
                        continue
                    best = chk.best_head(g | other)
                    if best is not None:
                        candidates.append((len(g) + len(other), j, best[1]))
            if candidates:
                _, j, h = min(candidates)
                self.cl[j] = (g | self.cl[j][0], h)
                self.ev['merged'] += 1
                merged = self.cl[j][0]
                if len(merged) >= ctx.L:
                    assert chk.legal_cluster(bits(merged)) and chk.head_ok(merged, h)
            else:
                self.ev['dissolved'] += 1
            del self.cl[cid]
            small = [i for i, (g, _) in self.cl.items() if len(g) < ctx.L]
        # Head/trim/small is one repair sequence; sub-L intermediate groups are not outputs.
        for g, h in self.cl.values():
            assert chk.legal_cluster(bits(g)) and chk.head_ok(g, h)
        # 4. Free UAVs join in ID order, ordered by hop, size, cluster ID.
        free = set(range(ctx.n)) - set().union(*(g for g, _ in self.cl.values()))
        for v in sorted(free):
            candidates = []
            for cid, (g, h) in self.cl.items():
                if len(g) >= ctx.U or not ctx.nbset[v] & g:
                    continue
                dist = hops(ctx, g | {v}, h)
                if v in dist:
                    candidates.append((dist[v], len(g), cid))
            if candidates:
                _, _, cid = min(candidates)
                g, h = self.cl[cid]
                g.add(v)
                free.remove(v)
                self.ev['joined'] += 1
                assert chk.legal_cluster(bits(g)) and chk.head_ok(g, h)
        # 5. Each seed is attempted once in this step, even after another seed succeeds.
        if self.version in ('b', 'c'):
            tried = set()
            while free - tried:
                seed = min(free - tried, key=lambda v: (-len(ctx.nbset[v] & free), v))
                tried.add(seed)
                dist = hops(ctx, free, seed)
                g = set(sorted(dist, key=lambda v: (dist[v], v))[:ctx.U])
                if len(g) < ctx.L:
                    continue
                best = chk.best_head(g)
                if best is not None:
                    self.cl[self.next_id] = (g, best[1])
                    self.next_id += 1
                    free -= g
                    self.ev['created'] += 1
                    assert chk.legal_cluster(bits(g)) and chk.head_ok(g, best[1])
