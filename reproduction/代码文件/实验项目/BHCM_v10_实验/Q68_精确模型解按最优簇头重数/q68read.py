"""Q68 offline recount: total hop count of the exact-model solutions with the best head of Section 3.2.

Read-only. Standard library only, imports no experiment code. Reads the Q53 archive (results.jsonl, manifest, npz
instances) and writes aggregates only to summary/q68.json. No per-instance value is printed or written.
Run from anywhere: python -I -B q68read.py
"""
import ast, hashlib, json, struct, zipfile
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q53 = 'Q53_400与500架精确模型度量'
SRC = HERE.parent / Q53 / 'server_pull' / 'all'
T = 30.0
CELLS_30 = ((400, 5, 10, 2), (500, 5, 10, 2))          # the only compare_30 cells printed in the paper
SIZES = (400, 500)


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def neighbours(path):
    """Adjacency lists from the 'adjacency' array of an .npz file (2-D, one byte per entry, C order)."""
    with zipfile.ZipFile(path) as z: raw = z.read('adjacency.npy')
    assert raw[:6] == b'\x93NUMPY', 'not an npy member'
    if raw[6] == 1: hlen = struct.unpack('<H', raw[8:10])[0]; off = 10
    else: hlen = struct.unpack('<I', raw[8:12])[0]; off = 12
    head = ast.literal_eval(raw[off:off + hlen].decode('latin1'))
    assert head['descr'] in ('|b1', '|u1', '|i1') and not head['fortran_order'], head
    n, m = head['shape']; data = raw[off + hlen:]
    assert n == m and len(data) == n * n
    nb = [[j for j in range(n) if data[i * n + j]] for i in range(n)]
    assert all(i in nb[j] for i in range(n) for j in nb[i]) and all(i not in nb[i] for i in range(n)), 'not a simple graph'
    return nb


def hops_from(nb, inside, h):
    """Hop distances from h along paths that use only UAVs of the cluster."""
    dist = {h: 0}; q = deque([h])
    while q:
        v = q.popleft()
        for w in nb[v]:
            if w in inside and w not in dist: dist[w] = dist[v] + 1; q.append(w)
    return dist


def head_sum(nb, members, h, H):
    """Sum of hops from head h if it reaches every member within H hops inside the cluster, else None."""
    inside = set(members); dist = hops_from(nb, inside, h)
    return sum(dist.values()) if len(dist) == len(inside) and max(dist.values()) <= H else None


def best_sum(nb, members, H):
    """J(C) of Section 3.2: the smallest hop sum over the legal heads of the cluster, or None if there is none."""
    sums = [s for h in members if (s := head_sum(nb, members, h, H)) is not None]
    return min(sums) if sums else None


def alg1_J(rec, K):
    x = next(z for z in rec['readings'] if z['t_read'] == T)
    return x['J'] if x['legal'] and x['K'] == K else None


def three_way(diffs):
    return dict(n=len(diffs), smaller=sum(d < 0 for d in diffs), equal=sum(d == 0 for d in diffs),
                larger=sum(d > 0 for d in diffs), mean=sum(diffs) / len(diffs) if diffs else None)


def main():
    manifest = json.loads((SRC / 'inputs_manifest_test.json').read_text(encoding='utf-8'))
    rows = {r['id']: r for r in manifest['rows']}
    raw = SRC / 'raw' / 'formal' / 'results.jsonl'
    by = {}
    for line in raw.read_text(encoding='utf-8').splitlines():
        r = json.loads(line); item = by.setdefault(r['id'], {})
        if r['kind'] in ('X', 'X30'): item[r['kind']] = r['X']
        else: item['A1'] = r['B3E+']
    assert all(set(v) == {'X', 'X30', 'A1'} for v in by.values()), 'incomplete instance records'

    checks = dict(instances=len(by), npz_sha_mismatch=0, solutions=0, given_head_sum_differs_from_objective=0,
                  invalid_partitions=0, optimal_with_lower_best=0)
    lowered = {f'{kind}-n{N}-{st}': dict(solutions=0, lowered=0, hops_removed=0, max_hops_removed=0)
               for kind in ('X', 'X30') for N in SIZES for st in ('optimal', 'feasible')}
    c30 = {key: dict(stored=[], best=[]) for key in CELLS_30}
    unp = {N: dict(stored=[], best=[]) for N in SIZES}

    for iid in sorted(by):
        row = rows[iid]; item = by[iid]; N, L, U, H, K = row['N'], row['L'], row['U'], row['H'], row['Kstar']
        path = SRC / Path(row['path']).relative_to(Q53)
        if file_sha(path) != row['sha256']: checks['npz_sha_mismatch'] += 1; continue
        nb = neighbours(path); assert len(nb) == N
        Jb = {}
        for kind in ('X', 'X30'):
            x = item[kind]
            if x['partition'] is None: continue
            part = x['partition']; checks['solutions'] += 1
            cover = sorted(v for c in part for v in c['members'])
            ok = len(part) == K and cover == list(range(N)) and all(L <= len(c['members']) <= U and c['head'] in c['members'] for c in part)
            given = [head_sum(nb, c['members'], c['head'], H) for c in part]
            best = [best_sum(nb, c['members'], H) for c in part]
            if not ok or None in given or None in best: checks['invalid_partitions'] += 1; continue
            if sum(given) != x['objective']: checks['given_head_sum_differs_from_objective'] += 1
            jb = sum(best); assert jb <= sum(given); Jb[kind] = jb
            cell = lowered[f"{kind}-n{N}-{x['status']}"]; cell['solutions'] += 1
            if jb < x['objective']:
                cut = int(x['objective'] - jb); cell['lowered'] += 1; cell['hops_removed'] += cut
                cell['max_hops_removed'] = max(cell['max_hops_removed'], cut)
                checks['optimal_with_lower_best'] += x['status'] == 'optimal'
        J = alg1_J(item['A1'], K)
        if J is None: continue
        den = N - K
        x = item['X30']
        if (N, L, U, H) in c30 and x['status'] in ('optimal', 'feasible'):
            c30[N, L, U, H]['stored'].append((J - x['objective']) / den)
            c30[N, L, U, H]['best'].append((J - Jb['X30']) / den)
        x = item['X']
        if x['status'] == 'feasible':
            unp[N]['stored'].append((J - x['objective']) / den)
            unp[N]['best'].append((J - Jb['X']) / den)

    out = dict(
        description='精确模型的解按第 3.2 节的最优簇头重数总跳数。stored 用存档的 objective（求解器的簇头），best 用最优簇头。'
                    '差 = (算法 1 的 J − 精确模型的 J) / (N − K*)，smaller 表示算法 1 更小。只有汇总数。',
        source=dict(results=str(raw.relative_to(HERE.parent)).replace('\\', '/'), results_sha256=file_sha(raw),
                    manifest_sha256=file_sha(SRC / 'inputs_manifest_test.json')),
        checks=checks, lowered_by_best_head=lowered,
        compare_30={f'n{N}-L{L}U{U}H{H}': dict(stored=three_way(v['stored']), best=three_way(v['best']))
                    for (N, L, U, H), v in c30.items()},
        unproven_compare={f'n{N}': dict(stored=three_way(v['stored']), best=three_way(v['best'])) for N, v in unp.items()})
    (HERE / 'summary').mkdir(exist_ok=True)
    (HERE / 'summary' / 'q68.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: out[k] for k in ('checks', 'lowered_by_best_head', 'compare_30', 'unproven_compare')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
