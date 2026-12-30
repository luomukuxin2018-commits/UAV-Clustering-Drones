"""Q12 copy of bhcm/vendor/maint.py (SHA-256 fbe1c314…8d1b): atomic (gamma=0), initial('BHCM'), rebuild.

Changes as in gcf_det: clk.now() for every wall read, clk.charge after work, clk.hit at truncations.
initial() keeps the frozen 'wall > B' rejection with wall = virtual time spent.
"""
from itertools import combinations
from ..vendor.maint import bits, members, L, U, H, B
from . import gcf_det


def atomic(clk, a, chk, groups, deadline, max_removed=2, cap=50000):
    stop = min(deadline, clk.now() + 0.5)
    cur = [bits(g) for g in groups]; tried = 0
    k, n = len(cur), len(a)
    while clk.now() < stop:
        bad = {i for i, m in enumerate(cur) if not chk.legal_cluster(m)}
        if not bad: return [members(m) for m in cur]
        pairs = [(i, j) for i in range(len(cur)) for j in range(i + 1, len(cur))
                 if (i in bad or j in bad) and any(chk.nb[u] & cur[j] for u in members(cur[i]))]
        pairs.sort(key=lambda r: (-sum(i in bad for i in r), r))
        clk.charge('atomic_iter', k, n)
        fixed = False
        for mv in range(1, 2 * max_removed + 1):
            for i, j in pairs:
                Lm, Rm = members(cur[i]), members(cur[j]); union = cur[i] | cur[j]
                for p in range(max_removed + 1):
                    q = mv - p
                    if not 0 <= q <= max_removed: continue
                    if not (L <= len(Lm) - p + q <= U and L <= len(Rm) - q + p <= U): continue
                    for rem in combinations(Lm, p):
                        keep = cur[i] ^ bits(rem)
                        for add in combinations(Rm, q):
                            tried += 1
                            clk.charge('atomic_try', k, n)
                            if tried > cap:
                                clk.hit('atomic:cap'); return None
                            if clk.now() >= stop:
                                clk.hit('atomic:stop'); return None
                            nl = keep | bits(add); nr = union ^ nl
                            if chk.legal_cluster(nl) and chk.legal_cluster(nr):
                                cur[i], cur[j] = nl, nr; fixed = True; break
                        if fixed: break
                    if fixed: break
                if fixed: break
            if fixed: break
        if not fixed: return None
    clk.hit('atomic:stop')
    return None


def initial(clk, method, a, xy, seed):
    if method != 'BHCM':
        raise ValueError('Q12 covers the BHCM initial module only')
    n = len(a); t0 = clk.now()
    out = gcf_det.quality(clk, a, xy, L, U, H, n // 10, seed, B, origin=t0)
    wall = clk.now() - t0
    if wall > B: clk.hit('initial:B')
    if out.get('status') != 'success' or wall > B: return None, None, wall
    return [list(c['members']) for c in out['partition']], [c['head'] for c in out['partition']], wall


def rebuild(clk, a, xy, groups, seed):
    """Re-cluster from scratch with the BHCM initial module under the same budget."""
    g, h, w = initial(clk, 'BHCM', a, xy, seed)
    return (g, h, 'rebuild') if g is not None else (None, None, 'failed')
