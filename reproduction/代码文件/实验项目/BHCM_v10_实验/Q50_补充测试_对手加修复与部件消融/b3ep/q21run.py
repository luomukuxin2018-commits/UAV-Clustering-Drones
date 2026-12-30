"""Text copy from Q21_同类约束分簇对比/run.py (top-level nodes: NS_SEED, gseed, metrics, rank, s1_polish, s1_repair, mseed, problem, resolve). Only the edits listed in EDITS.md differ."""
import hashlib, json, math
import numpy as np
from bhcm.vendor.validation import validate_partition
from bhcm import baselines_partition as bp
from . import q14lib as lib
from . import q20lib as q


NS_SEED = 'bhcm-q21-static-20261026'


def gseed(iid, domain):
    return int.from_bytes(hashlib.sha256(json.dumps([NS_SEED, iid, domain], separators=(',', ':')).encode()).digest()[:8], 'big')


def metrics(a, part, row):
    """Independent check of a partition (list of {members, head}); K, J, hbar plus the P6 descriptive metrics."""
    if part is None: return dict(legal=False, K=None, J=None, hbar=None)
    v = validate_partition(a, part, row['L'], row['U'], row['H'])
    if not v.valid: return dict(legal=False, K=len(part), J=None, hbar=None, errors=list(v.errors[:3]))
    N = len(a); K = len(part); owner = np.empty(N, int)
    for i, c in enumerate(part): owner[c['members']] = i
    u, w = np.nonzero(np.triu(a, 1)); sizes = [len(c['members']) for c in part]
    return dict(legal=True, K=K, J=int(v.distance_sum), hbar=v.distance_sum / (N - K), Kstar_hit=K == row['Kstar'],
                cut_edges=int(np.sum(owner[u] != owner[w])), size_sd=float(np.std(sizes)), size_range=[min(sizes), max(sizes)])


def rank(K, J, row):
    return (abs(K - row['Kstar']), J)


def s1_polish(data, row, part, J0):
    """Q20 arm_s1_polish on any legal partition: S1 from its heads; kept only when J drops (K unchanged)."""
    t0 = q.cpu(); lib.reset_work(); nb = lib.neighbours(data['adjacency']); dist = q.Dist(nb); L, U, H = row['L'], row['U'], row['H']
    N = len(nb); K0 = len(part)
    if J0 == N - K0: return dict(mode='polish', at_floor=True, cpu_s=q.cpu() - t0, work=lib.work(), partition=part)
    local = []
    b, rounds = q.s1(nb, [c['head'] for c in part], dist, L, U, H, t0, floor=lambda k: N - k, timeline=local)
    best = b if b is not None and b['J'] < J0 else None
    return dict(mode='polish', at_floor=False, rounds=len(rounds), cpu_s=q.cpu() - t0, work=lib.work(),
                partition=part if best is None else best['partition'])


def s1_repair(data, row, misses):
    """Q20 arm_s1_repair: S1 from the centres of each near miss in turn (best first), stop at a legal K = K* partition."""
    t0 = q.cpu(); lib.reset_work(); nb = lib.neighbours(data['adjacency']); dist = q.Dist(nb); L, U, H = row['L'], row['U'], row['H']
    best = None; tries = []
    for i, miss in enumerate(misses[:q.NEAR]):
        centers = q.near_centers(nb, miss, dist)
        b, rounds = q.s1(nb, centers, dist, L, U, H, t0, tag=f'near{i}')
        tries.append(dict(near=i, k=len(miss['parts']), legal=b is not None, J=None if b is None else b['J']))
        if b is not None and (best is None or rank(b['K'], b['J'], row) < rank(best['K'], best['J'], row)): best = b
        if best is not None and best['K'] == row['Kstar']: break
    return dict(mode='repair', tries=tries, cpu_s=q.cpu() - t0, work=lib.work(), partition=None if best is None else best['partition'])


def mseed(row, method):
    return gseed(f"{row['graph']}-{method}", 'algorithm') % 2147483648


def problem(data, row):
    return bp.Problem(data['adjacency'], data['positions'], row['L'], row['U'], row['H'], row['Kstar'])


def resolve(params, row):
    """Grid entries that depend on the instance: J4 grow_threshold 'target' = ceil(N / K*), max_no_improve '5n'."""
    p = dict(params)
    if p.get('grow_threshold') == 'target': p['grow_threshold'] = math.ceil(row['N'] / row['Kstar'])
    if p.get('max_no_improve') == '5n': p['max_no_improve'] = 5 * row['N']
    return p
