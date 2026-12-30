# Source: 会议论文/ICCC2026/补充实验/经典基线_20261009/graphs.py
# Original SHA-256: d3d59e0b40795b2fb5aeceb2f2288485000533af705b88b122acffbcab074ca9
# Relocation only: imports made relative; source remains read-only.
"""Regenerate the fresh INITIAL graphs from the companion recipe (Sec. A).

Seeds follow reproducibility.tex Sec. A and are checked against
复现附录/initial_seed_identities.csv before any graph is used.
"""
import csv, hashlib, json, math
from pathlib import Path
import numpy as np

NAMESPACE = 'iccc2026-initial-v1-20261008'
CELLS = [(N, fam, r) for N in (100, 200) for fam in ('stratified_grid', 'uniform_rgg') for r in (500, 600)]
SEED_CSV = Path(__file__).resolve().parents[2] / '复现附录' / 'initial_seed_identities.csv'


def _j(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def domain_seed(split, input_id, domain, nbytes=16):
    return int.from_bytes(hashlib.sha256(_j([NAMESPACE, split, input_id, domain])).digest()[:nbytes], 'big')


def input_id(N, fam, r, rep, split='final_test'):
    return f'{split}-n{N}-{fam}-r{int(r)}-i{rep:03d}'


def algorithm_seed(iid, split='final_test'):
    return domain_seed(split, iid, 'algorithm', 4) % 2147483648


def _grid_anchors(N, s):
    nr = math.isqrt(N); b = N // nr; e = N % nr
    extra = {(i * nr) // e for i in range(e)} if e else set()
    pts = []
    for j in range(nr):
        c = b + 1 if j in extra else b
        pts += [((k + .5) * s / c, (j + .5) * s / nr) for k in range(c)]
    return np.array(pts, float)


def make_graph(N, fam, r, rep, split='final_test'):
    iid = input_id(N, fam, r, rep, split)
    s = 370 * math.sqrt(N)
    rp = np.random.Generator(np.random.PCG64(domain_seed(split, iid, 'positions')))
    if fam == 'stratified_grid':
        xy = _grid_anchors(N, s) + rp.uniform(-45, 45, size=(N, 2))
    else:
        xy = rp.uniform(0, s, size=(N, 2))
    perm = np.random.Generator(np.random.PCG64(domain_seed(split, iid, 'node_permutation'))).permutation(N)
    xy = xy[perm]
    u = np.random.Generator(np.random.PCG64(domain_seed(split, iid, 'edge_deletions'))).random((N, N))
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    keep = np.triu((dist <= r) & (u >= 0.05), 1)
    a = keep | keep.T
    np.fill_diagonal(a, False)
    return {'id': iid, 'N': N, 'family': fam, 'radius': r, 'rep': rep, 'positions': xy,
            'adjacency': a, 'seed': algorithm_seed(iid, split)}


def components(a):
    n = len(a); seen = np.zeros(n, bool); comps = []
    for s0 in range(n):
        if seen[s0]: continue
        stack = [s0]; seen[s0] = True; comp = []
        while stack:
            v = stack.pop(); comp.append(v)
            for w in np.flatnonzero(a[v]):
                if not seen[w]: seen[w] = True; stack.append(int(w))
        comps.append(comp)
    return comps


def certified_infeasible(a, L=8, U=12):
    return any(math.ceil(len(c) / U) > len(c) // L for c in components(a))


def check_seed_csv():
    rows = list(csv.DictReader(open(SEED_CSV, encoding='utf-8')))
    bad = 0
    for row in rows:
        iid = row['input_id']
        for dom in ('positions', 'node_permutation', 'edge_deletions'):
            bad += domain_seed(row['split'], iid, dom) != int(row[f'{dom}_seed'])
        bad += algorithm_seed(iid, row['split']) != int(row['algorithm_seed'])
    return len(rows), bad


def all_graphs():
    for rep in range(20):
        for (N, fam, r) in CELLS:
            yield make_graph(N, fam, r, rep)


if __name__ == '__main__':
    print('seed rows / mismatches:', check_seed_csv())
    n_inf = sum(certified_infeasible(g['adjacency']) for g in all_graphs())
    print('certified infeasible:', n_inf, '(paper: 58)')
