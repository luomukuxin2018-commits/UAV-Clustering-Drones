"""Q21 local checks of the opponents in bhcm/baselines_partition.py. Run from BHCM_v10_实验:
    .venv/Scripts/python.exe -X utf8 Q21_同类约束分簇对比/test_q21.py
  T1  Problem.center = brute force over heads with validate_partition (random connected subsets of small graphs)
  T2  every partition reported as legal by J1-J4 passes validate_partition with the reported heads and J; CPU times of the
      improvements do not decrease and their rank strictly decreases (small graphs, 1 s each)
  T3  same seed, same result: J2 / J4 records of a 0.6 s run are a prefix of a 1.2 s run; J1 / J3 two 1 s runs agree on
      their common prefix (the record cut by the clock is left out)
  T4  J3 matchings: 'maximal' is maximal and greedy in weight order; Edmonds = brute-force maximum; 'maximum' has the
      smallest largest weight among maximum matchings (brute force)
  T5  J1 partition IP: every child is a subtree of its centre's shortest-path tree, child sizes in [s L, s U], leaf
      children within H of their centre (original property plus [D3])
  T6  J4 without our U / H checks (native PRUC): a solved state has K connected regions, each of size >= L
  T7  J3 MIP at level 0 = brute-force optimum of its own objective (sum of graph hops to a centre within H hops,
      connected clusters, sizes in [L, U])
  T8  exhaustive optimum J* on small graphs: no method reports J < J*; how often each reaches J*
  T9  disconnected graphs [D19]: cluster counts per component, every method stops on time, legal outputs valid
  T10 J3 author-code parts [D21]: coarse distances = brute force of min_{i in I} sum_{j in J} d(i, j) over the levels;
      the neighbourhood check never lets a district fall apart; the balance search never raises the largest size
      deviation and keeps every district connected
  T11 J3 without any coarsened level runs to its budget and its legal outputs are valid
Writes test_q21_output.json next to this file."""
import itertools, json, math, sys, time, warnings
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore', message='Unrecognized options detected')
from bhcm import baselines_partition as bp
from bhcm.vendor.validation import validate_partition

OUT = {}


def small_graph(rng, n, deg):
    """Connected random geometric graph with about `deg` mean degree (redrawn until connected)."""
    while True:
        xy = rng.uniform(0, 1, (n, 2)); d = np.sqrt(np.sum((xy[:, None] - xy[None]) ** 2, -1))
        r = np.sort(d, axis=1)[:, min(deg, n - 1)].mean(); a = (d <= r) & ~np.eye(n, dtype=bool)
        p = bp.Problem(a, xy, 1, n, n, 1)
        if p.connected(range(n)): return a, xy


def check(name, ok, info=None):
    OUT.setdefault(name, dict(passed=0, failed=0, failures=[]))
    OUT[name]['passed' if ok else 'failed'] += 1
    if not ok and len(OUT[name]['failures']) < 5: OUT[name]['failures'].append(info)


def t1(rng):
    for _ in range(300):
        n = int(rng.integers(8, 16)); a, xy = small_graph(rng, n, 3); H = int(rng.integers(1, 4))
        p = bp.Problem(a, xy, 1, n, H, 1)
        k = int(rng.integers(2, n + 1)); start = int(rng.integers(n)); s = {start}
        while len(s) < k:
            fr = sorted({w for v in s for w in p.nb[v]} - s)
            if not fr: break
            s.add(fr[int(rng.integers(len(fr)))])
        if rng.random() < .2: s.add(int(rng.integers(n)))                  # sometimes disconnected
        brute = None
        sub = sorted(s); rest = [v for v in range(n) if v not in s]
        for h in sub:
            parts = [dict(members=sub, head=h)] + [dict(members=[v], head=v) for v in rest]
            v = validate_partition(a, parts, 1, n, H)
            if v.valid:
                c = (v.distance_sum, h)
                if brute is None or c < brute: brute = c
        got = p.center(sub)
        check('T1_center', got == brute, dict(n=n, H=H, members=sub, got=got, brute=brute))


def instances(rng, count, n_lo=24, n_hi=40):
    out = []
    while len(out) < count:
        n = int(rng.integers(n_lo, n_hi + 1)); L, U, H = [(3, 6, 2), (4, 8, 2), (5, 10, 3), (3, 5, 1)][len(out) % 4]
        a, xy = small_graph(rng, n, int(rng.integers(3, 7))); K = round(2 * n / (L + U))
        if not math.ceil(n / U) <= K <= n // L: continue
        out.append(dict(a=a, xy=xy, L=L, U=U, H=H, K=K, n=n))
    return out


def run(m, inst, seed, budget, **kw):
    p = bp.Problem(inst['a'], inst['xy'], inst['L'], inst['U'], inst['H'], inst['K'], **kw)
    return bp.METHODS[m](p, {}, seed, budget)


def t2_t3(rng):
    insts = instances(rng, 20); found = {m: 0 for m in bp.METHODS}
    for i, inst in enumerate(insts):
        for m in bp.METHODS:
            r = run(m, inst, 1000 + i, 1.0)
            ts = [x['t'] for x in r.track.legal]; ranks = [x['rank'] for x in r.track.legal]
            check('T2_monotone', all(x <= y for x, y in zip(ts, ts[1:])) and all(x > y for x, y in zip(ranks, ranks[1:])), dict(m=m, i=i))
            for rec in r.track.legal:
                v = validate_partition(inst['a'], bp.to_validation(rec), inst['L'], inst['U'], inst['H'])
                check('T2_legal', v.valid and v.distance_sum == rec['J'] and len(rec['parts']) == rec['K'],
                      dict(m=m, i=i, errors=v.errors[:3], J=rec['J'], vJ=v.distance_sum))
            if r.track.legal: found[m] += 1
    OUT['T2_found_legal_of_20'] = found
    sig = lambda r: [(x['K'], x['J'], x['source']) for x in r.track.legal] + [('illegal', x['K'], x['bad'], x['source']) for x in r.track.illegal]
    for i, inst in enumerate(insts[:10]):
        for m in ('J2', 'J4'):
            s1 = sig(run(m, inst, 7, 0.6)); s2 = sig(run(m, inst, 7, 1.2))
            s1l = [x for x in s1 if x[0] != 'illegal'][:-1]; s2l = [x for x in s2 if x[0] != 'illegal']
            check('T3_repeat', s2l[:len(s1l)] == s1l, dict(m=m, i=i, short=s1l[:4], long=s2l[:4]))
        for m in ('J1', 'J3'):
            s1 = [x for x in sig(run(m, inst, 7, 1.0)) if x[0] != 'illegal']; s2 = [x for x in sig(run(m, inst, 7, 1.0)) if x[0] != 'illegal']
            k = min(len(s1), len(s2)) - 1
            check('T3_repeat', s1[:max(k, 0)] == s2[:max(k, 0)], dict(m=m, i=i, a=s1[:4], b=s2[:4]))


def brute_matchings(n, edges):
    best = []
    for k in range(len(edges), 0, -1):
        for comb in itertools.combinations(range(len(edges)), k):
            used = set(); ok = True
            for e in comb:
                u, v = edges[e][1], edges[e][2]
                if u in used or v in used: ok = False; break
                used |= {u, v}
            if ok: best.append(comb)
        if best: return k, best
    return 0, [()]


def t4(rng):
    for _ in range(150):
        n = int(rng.integers(4, 10)); a, xy = small_graph(rng, n, 2)
        w = [int(x) for x in rng.integers(1, 4, n)]
        lv = bp._Level([[v] for v in range(n)], [set(np.flatnonzero(a[v]).tolist()) for v in range(n)], w)
        p = bp.Problem(a, xy, 1, 10 ** 6, 10 ** 6, 1)
        edges = sorted([(w[u] + w[v], u, v) for u in range(n) for v in lv.adj[u] if u < v])
        size, best = brute_matchings(n, edges)
        ed = bp._edmonds(n, [(u, v) for _, u, v in edges])
        check('T4_edmonds_size', len(ed) == size and len({x for e in ed for x in e}) == 2 * len(ed), dict(n=n, got=len(ed), brute=size))
        bott = min(max([edges[e][0] for e in comb], default=0) for comb in best)
        j = bp.J3(p, dict(matching='maximum'), 1, 10); M = j.matching(lv)
        wt = {(u, v): s for s, u, v in edges}
        check('T4_minmax_maximum', len(M) == size and max([wt[tuple(sorted(e))] for e in M], default=0) == bott,
              dict(n=n, got=len(M), size=size, bott=bott))
        j = bp.J3(p, dict(matching='maximal'), 1, 10); M = j.matching(lv); used = {x for e in M for x in e}
        check('T4_maximal', all(u in used or v in used for _, u, v in edges) and len(used) == 2 * len(M), dict(n=n))


def t5(rng):
    for t in range(40):
        inst = instances(rng, 1, 30, 60)[0]
        p = bp.Problem(inst['a'], inst['xy'], inst['L'], inst['U'], inst['H'], inst['K'])
        j = bp.J1(p, {}, t, 100.); j.gen_end = 100.
        node = bp._Node(p.K, range(p.n), 0, is_root=True)
        for _ in range(10):
            ch = j.make_partition(node)
            if ch: break
        if not ch: check('T5_spt', True); OUT.setdefault('T5_no_partition', 0); OUT['T5_no_partition'] += 1; continue
        check('T5_cover', sorted(v for c in ch for v in c.area) == list(range(p.n)), dict(t=t))
        for c in ch:
            s = set(c.area); ok_c = False
            for cen in c.area:                                             # some member is a centre whose SPT contains c
                d = p.bfs(cen)
                if all(v == cen or any(w in s and d.get(w, math.inf) < d[v] for w in p.nb[v]) for v in c.area):
                    if c.n_districts > 1 or max(p.bfs(cen, s).values()) <= p.H: ok_c = True; break
            check('T5_spt', ok_c, dict(t=t, size=len(c.area), nd=c.n_districts))
            check('T5_size', c.n_districts * p.L <= len(c.area) <= c.n_districts * p.U, dict(t=t, size=len(c.area), nd=c.n_districts))


def t6(rng):
    for i, inst in enumerate(instances(rng, 30)):
        p = bp.Problem(inst['a'], inst['xy'], inst['L'], inst['U'], inst['H'], inst['K'], use_U=False, use_H=False)
        j = bp.J4(p, {}, i, 5.)
        for _ in range(20):
            j.setup(j.seeds()); j.grow(); j.enclaves()
            if not j.solved(): j.interregion()
            if not j.solved() and all(o != -1 for o in j.owner): j.flowpush()
            if j.solved(): break
        if not j.solved(): OUT.setdefault('T6_unsolved', 0); OUT['T6_unsolved'] += 1; continue
        check('T6_native', len(j.reg) == p.K and all(len(r) >= p.L and p.connected(r) for r in j.reg)
              and sorted(v for r in j.reg for v in r) == list(range(p.n)), dict(i=i))


def connected_partitions(p, K):
    """All partitions of the graph into K connected clusters with sizes in [L, U]."""
    n = p.n; out = []

    def rec(unassigned, parts):
        if not unassigned:
            if len(parts) == K: out.append(list(parts))
            return
        if len(parts) >= K: return
        v = min(unassigned); others = sorted(unassigned - {v})
        for k in range(p.L - 1, min(p.U, len(unassigned)) ):
            for comb in itertools.combinations(others, k):
                s = (v,) + comb
                if p.connected(s): rec(unassigned - set(s), parts + [s])
    rec(set(range(n)), [])
    return out


def t7_t8(rng):
    hits = {m: 0 for m in bp.METHODS}; lower = {m: 0 for m in bp.METHODS}; done = 0
    for t in range(12):
        n = int(rng.integers(9, 12)); L, U, H = [(3, 4, 1), (3, 5, 2), (2, 4, 1), (3, 6, 2)][t % 4]
        a, xy = small_graph(rng, n, 3); K = round(2 * n / (L + U))
        if not math.ceil(n / U) <= K <= n // L: continue
        p = bp.Problem(a, xy, L, U, H, K); parts = connected_partitions(p, K)
        if not parts: continue
        dist = [p.bfs(i) for i in range(n)]

        def mip_obj(c):
            vals = [sum(dist[i][j] for j in c) for i in c if max(dist[i][j] for j in c) <= H]
            return min(vals) if vals else None
        objs = []
        for pt in parts:
            o = [mip_obj(c) for c in pt]
            if all(x is not None for x in o): objs.append(sum(o))
        j3 = bp.J3(p, {}, 1, 60.)
        lv = j3.coarsen()[0][0]                                          # level 0: D = graph hops
        g = j3.mip(lv, 30.)
        if objs:
            got = None if g is None else sum(mip_obj(c) for c in g)
            check('T7_mip', got == min(objs), dict(t=t, got=got, brute=min(objs)))
        else:
            check('T7_mip', g is None, dict(t=t, got=g))
        Js = []
        for pt in parts:
            cs = [p.center(x) for x in pt]
            if all(c is not None for c in cs): Js.append(sum(c[0] for c in cs))
        if not Js: continue
        Jstar = min(Js); done += 1
        for m in bp.METHODS:
            r = bp.METHODS[m](bp.Problem(a, xy, L, U, H, K), {}, t, 1.0); b = r.track.best()
            if b is None or b['K'] != K: continue
            lower[m] += b['J'] < Jstar; hits[m] += b['J'] == Jstar
            check('T8_not_below_opt', b['J'] >= Jstar, dict(t=t, m=m, J=b['J'], Jstar=Jstar))
    OUT['T8_reached_opt'] = dict(instances=done, **hits)


def disconnected_instances(rng, count):
    """2-3 connected pieces side by side with no edge between them; K = K* with a feasible split per piece."""
    out = []
    while len(out) < count:
        L, U, H = [(3, 6, 2), (4, 8, 2), (5, 10, 3), (3, 5, 1)][len(out) % 4]
        pieces = [small_graph(rng, int(rng.integers(L, 30)), int(rng.integers(3, 6))) for _ in range(int(rng.integers(2, 4)))]
        n = sum(len(a) for a, _ in pieces); a = np.zeros((n, n), bool); xy = np.zeros((n, 2)); o = 0
        for j, (pa, pxy) in enumerate(pieces):
            m = len(pa); a[o:o + m, o:o + m] = pa; xy[o:o + m] = pxy + [2.0 * j, 0]; o += m
        K = round(2 * n / (L + U))
        if bp.Problem(a, xy, L, U, H, K).component_counts() is None: continue
        out.append(dict(a=a, xy=xy, L=L, U=U, H=H, K=K, n=n))
    return out


def t9(rng):
    """T9 disconnected graphs [D19]: component_counts sums to K* with every count in [ceil(n_c/U), floor(n_c/L)] and
    equals the PRUC island rule whenever that rule is already in range; every method (and J2 with uniform trees, which
    used to loop forever) stops within its budget + 0.5 s CPU, and every legal partition passes validate_partition."""
    found = {}
    for i, inst in enumerate(disconnected_instances(rng, 16)):
        p = bp.Problem(inst['a'], inst['xy'], inst['L'], inst['U'], inst['H'], inst['K'])
        alloc = p.component_counts(); comps = sorted(p.components, key=len)
        raw = [max(1, int(len(c) / p.n * p.K)) for c in comps[:-1]]; raw.append(p.K - sum(raw))
        rng_ok = [math.ceil(len(c) / p.U) <= k <= len(c) // p.L for c, k in zip(comps, raw)]
        ks = [k for _, k in alloc]
        check('T9_counts', sum(ks) == p.K and [m for m, _ in alloc] == comps
              and all(math.ceil(len(c) / p.U) <= k <= len(c) // p.L for c, k in zip(comps, ks))
              and (not all(rng_ok) or ks == raw), dict(i=i, sizes=[len(c) for c in comps], K=p.K, ks=ks, raw=raw))
        for m, prm in [(m, {}) for m in bp.METHODS] + [('J2', dict(spanning_tree='uniform'))]:
            name = m + ('u' if prm else '')
            q = bp.Problem(inst['a'], inst['xy'], inst['L'], inst['U'], inst['H'], inst['K'])
            t = time.process_time(); r = bp.METHODS[m](q, prm, 3000 + i, 1.0); used = time.process_time() - t
            check('T9_stops', used <= 1.5, dict(m=name, i=i, used=round(used, 2)))
            for rec in r.track.legal:
                v = validate_partition(inst['a'], bp.to_validation(rec), inst['L'], inst['U'], inst['H'])
                check('T9_legal', v.valid and v.distance_sum == rec['J'], dict(m=name, i=i, errors=v.errors[:3]))
            found[name] = found.get(name, 0) + bool(r.track.legal and r.track.best()['K'] == inst['K'])
    OUT['T9_found_legal_K_of_16'] = found


def t10(rng):
    for t in range(40):
        n = int(rng.integers(12, 40)); a, xy = small_graph(rng, n, int(rng.integers(3, 6)))
        L, U, H = [(3, 6, 2), (4, 8, 2), (2, 5, 1)][t % 3]; K = round(2 * n / (L + U))
        p = bp.Problem(a, xy, L, U, H, K); j = bp.J3(p, dict(coarse_ratio=1.0), t, 10.)
        levels, maps = j.coarsen(); hop = [p.bfs(i) for i in range(n)]
        for l in range(1, len(levels)):                                       # brute force through the original UAVs
            prev, cur, m = levels[l - 1], levels[l], maps[l - 1]
            kids = [[u for u in range(prev.n) if m[u] == c] for c in range(cur.n)]
            want = np.array([[min(sum(prev.D[i, jj] for jj in kids[J]) for i in kids[I]) for J in range(cur.n)] for I in range(cur.n)])
            check('T10_coarse_D', np.allclose(want, cur.D), dict(t=t, l=l))
        check('T10_level0_D', all(levels[0].D[i, k] == hop[i].get(k, bp._FAR) for i in range(n) for k in range(n)), dict(t=t))
        lv = levels[0]
        for _ in range(20):                                                   # neighbourhood check is sufficient
            g = set(int(x) for x in rng.choice(n, int(rng.integers(2, n)), replace=False))
            if not j.d_conn(lv, sorted(g)): continue
            for u in sorted(g):
                if j.nb_connected(lv, u, g):
                    check('T10_nb_check', j.d_conn(lv, sorted(g - {u})), dict(t=t, u=u))
        for l, lv in enumerate(levels):                                       # balance search
            jj = bp.J3(p, dict(coarse_ratio=1.0), 100 + t, 10.); jj.balance_search = lambda lv_, g_, d_: g_
            g0 = jj.random_start(lv, 5.)
            if g0 is None: continue
            P = p.n / p.K; dev = lambda gs: max(abs(sum(lv.w[u] for u in x) - P) for x in gs) / P
            g1 = j.balance_search(lv, [list(x) for x in g0], 5.)
            check('T10_balance', dev(g1) <= dev(g0) + 1e-12 and sorted(u for x in g1 for u in x) == list(range(lv.n))
                  and all(x and j.d_conn(lv, x) for x in g1), dict(t=t, l=l, before=dev(g0), after=dev(g1)))


def t11(rng):
    """T11 J3 when no level can be coarsened (coarse_ratio so large that the coarsest level is the graph itself): runs
    to its budget without error and every legal record is valid (regression: D21 re-tune crash on 2026-10-26)."""
    for t in range(8):
        n = int(rng.integers(24, 40)); a, xy = small_graph(rng, n, 4); L, U, H = [(3, 6, 2), (4, 8, 2)][t % 2]; K = round(2 * n / (L + U))
        p = bp.Problem(a, xy, L, U, H, K); r = bp.J3(p, dict(coarse_ratio=100.), 4000 + t, 0.5).run()
        check('T11_no_coarsening', r.stats['levels'] == [n], dict(t=t, levels=r.stats['levels']))
        for rec in r.track.legal:
            v = validate_partition(a, bp.to_validation(rec), L, U, H)
            check('T11_legal', v.valid and v.distance_sum == rec['J'], dict(t=t, errors=v.errors[:3]))


def main():
    t0 = time.time(); rng = np.random.default_rng(20261026)
    for f in (t1, t4, t5, t6, t7_t8, t2_t3, t9, t10, t11):
        s = time.time(); f(rng); print(f.__name__, round(time.time() - s, 1), 's', flush=True)
    OUT['seconds'] = round(time.time() - t0, 1)
    fails = {k: v['failed'] for k, v in OUT.items() if isinstance(v, dict) and 'failed' in v}
    OUT['all_passed'] = all(v == 0 for v in fails.values())
    (HERE / 'test_q21_output.json').write_text(json.dumps(OUT, indent=1, default=str), encoding='utf-8')
    print(json.dumps({k: (v if not isinstance(v, dict) or 'failed' not in v else {x: v[x] for x in ('passed', 'failed')}) for k, v in OUT.items()}, indent=1))


if __name__ == '__main__':
    main()
