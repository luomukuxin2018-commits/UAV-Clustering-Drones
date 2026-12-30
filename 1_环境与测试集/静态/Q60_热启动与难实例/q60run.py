"""Q60 static generation and one task. Run from BHCM_v10_实验."""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / '数据'   # [整理] 原为 HERE.parent。数据和生成的实例都在 1_环境与测试集/数据，保持原来的相对路径
sys.path.insert(0, str(HERE.parents[2])); import layout; layout.use('static')   # [整理] 原为把 ROOT、HERE 放进 sys.path
from bhcm.io import sha, now, dump
from bhcm.vendor.validation import validate_partition
from b3ep import q21run as R, q25run as Q25
import exact_hs

CFG = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
Q25.NS_SEED = R.NS_SEED = CFG['ns_seed']
MANIFEST = HERE / 'inputs_manifest_test.json'


def read_rows(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))['rows']


def token(name):
    return hashlib.sha256(name.encode()).hexdigest()[:20]


def code_hashes():
    return {name: sha(p) for line in (HERE / 'code_sha256.txt').read_text(encoding='utf-8').splitlines()
            for _, name in [line.split('  ', 1)] for p in [layout.find(name, HERE, strict=False)] if p is not None}   # [整理] 原为 sha(HERE / name)


def calibrate(N):
    rows = []
    for f in CFG['families']:
        for target in CFG['batches']['B']['degrees']:
            bs = [R.base(N, f, target, b, 'calib') for b in range(5)]; lo, hi = 0., 370 * math.sqrt(32 * N)
            for _ in range(40):
                mid = (lo + hi) / 2; deg = np.mean([2 * np.sum(k & (d <= mid ** 2)) / N for _, _, k, d in bs])
                lo, hi = (mid, hi) if deg < target else (lo, mid)
            r = (lo + hi) / 2
            rows.append(dict(N=N, family=f, target_degree=target, radius=r, achieved=float(np.mean([2 * np.sum(k & (d <= r * r)) / N for _, _, k, d in bs]))))
    return rows


def gen():
    radius_file = ROOT / CFG['radius_source']
    assert sha(radius_file) == CFG['radius_sha256']
    calibration = [r for N in CFG['batches']['B']['sizes'] for r in calibrate(N)]
    dump(HERE / 'calibration_q60.json', calibration)
    old_cal = json.loads(radius_file.read_text(encoding='utf-8'))
    radius = {(r['N'], r['family'], r['target_degree']): r['radius'] for r in old_cal + calibration}
    outdir = ROOT / 'Q60_静态热启动与难实例' / 'inputs' / 'test'   # [整理] 原为 HERE / 'inputs' / 'test'
    outdir.mkdir(parents=True)
    rows = []
    for batch, spec in CFG['batches'].items():
        for N in spec['sizes']:
            for family in CFG['families']:
                for degree in spec['degrees']:
                    rad = radius[N, family, degree]
                    for block in range(CFG['blocks']):
                        with Q25.namespace(CFG['ns_seed']):
                            for draw in range(CFG['max_draws']):
                                iid, xy, keep, dist = R.base(N, family, degree, block, CFG['split'], draw)
                                up = keep & (dist <= rad * rad)
                                a = up | up.T
                                excluded = [R.ruled_out(a, L, U) for L, U, _ in spec['constraints']]
                                if not any(excluded):
                                    break
                        graph = f"{CFG['split']}-{iid}"
                        for (L, U, H), ruled in zip(spec['constraints'], excluded):
                            gid = f'{graph}-L{L}U{U}H{H}'
                            path = outdir / f'{gid}.npz'
                            np.savez_compressed(path, positions=xy, adjacency=a)
                            rows.append(dict(id=gid, graph=graph, batch=batch, N=N, family=family,
                                target_degree=degree, block=block, draw=draw, radius=rad,
                                L=L, U=U, H=H, Kstar=round(2 * N / (L + U)),
                                seed=Q25.gseed(graph, 'algorithm') % 2147483648,
                                path=path.relative_to(ROOT).as_posix(), sha256=sha(path),
                                content_sha256=R.content_hash(xy, a), ruled_out=ruled, exhausted=any(excluded)))
    dump(MANIFEST, dict(created=now(), namespace=CFG['ns_seed'], rows=rows,
                       exhausted=sorted({r['graph'] for r in rows if r['exhausted']}),
                       calibration_sha256=sha(HERE / 'calibration_q60.json')))
    print('GENERATED', len(rows), 'EXHAUSTED_GRAPHS', len({r['graph'] for r in rows if r['exhausted']}), flush=True)


def fresh(manifest):
    new = read_rows(manifest)
    old, scanned = [], []
    for base, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in ('.venv', '.git', '__pycache__', HERE.name)]
        for name in names:
            if name.startswith(('inputs_manifest_', 'traces_manifest_')) and name.endswith('.json'):
                p = Path(base) / name
                doc = json.loads(p.read_text(encoding='utf-8-sig'))
                old.extend(doc['rows'] if 'rows' in doc else doc)
                scanned.append(dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p)))
    files = {r['sha256'] for r in old if 'sha256' in r}
    contents = {r[key] for r in old for key in ('content_sha256', 'content_sha256_t0') if key in r}
    names = {r['graph'] for r in old if 'graph' in r}
    graphs = {r['graph']: r['content_sha256'] for r in new}
    counts = dict(file_overlap=sum(r['sha256'] in files for r in new),
                  content_overlap=sum(r['content_sha256'] in contents for r in new),
                  graph_overlap=sum(g in names for g in graphs),
                  internal_graph_duplicates=len(graphs)-len(set(graphs.values())))
    result = dict(counts=counts, manifests=scanned, manifest_sha256=sha(manifest),
                  namespace=CFG['ns_seed'], passed=all(v == 0 for v in counts.values()))
    dump(HERE / 'fresh_report.json', result)
    assert result['passed']
    print('FRESH_OK', len(scanned), counts)


def select_trial(rows):
    selectors = [('B', 100, (5, 10, 1)), ('B', 100, (10, 20, 3)), ('A', 400, (8, 12, 3))]
    return [min((r for r in rows if (r['batch'], r['N'], (r['L'], r['U'], r['H'])) == key),
                key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest()) for key in selectors]


def make_tasks(rows, phase):
    selected = select_trial(rows) if phase == 'trial' else rows
    tasks = [dict(task=r['id'] + ':' + arm, id=r['id'], arm=arm, N=r['N'], batch=r['batch'])
             for r in selected for arm in ('A1', 'XC', 'XW')]
    return sorted(tasks, key=lambda t: (t['arm'] != 'A1', hashlib.sha256(t['task'].encode()).hexdigest()))


def task_dir(base, iid, arm):
    return base / token(iid + ':' + arm)


def qualified(arm, K, t):
    r = next(r for r in arm['readings'] if r['t_read'] == t)
    return r['legal'] and r['K'] == K


def unit(iid, arm, phase):
    import resource
    row = next(r for r in read_rows(MANIFEST) if r['id'] == iid)
    raw = HERE / 'raw' / ('srv_' + phase)
    out = task_dir(raw, iid, arm)
    data = R.load(row)
    w0, c0 = time.perf_counter(), time.process_time()
    result = {k: row[k] for k in ('id', 'graph', 'batch', 'N', 'family', 'target_degree', 'block', 'L', 'U', 'H', 'Kstar', 'ruled_out', 'exhausted')}
    result.update(task=iid + ':' + arm, arm=arm, phase=phase)
    if arm == 'A1':
        output = Q25.arm_b3ep(data, row)
        s = output['saved30']
        if s['legal']:
            part = [dict(head=h, members=m) for h, m in s['clusters']]
            v = validate_partition(data['adjacency'], part, row['L'], row['U'], row['H'])
            assert v.valid and v.distance_sum == s['J']
            reading = next(r for r in output['readings'] if r['t_read'] == 30)
            assert reading['J'] == s['J'] and reading['K'] == s['K']
            if qualified(output, row['Kstar'], 30):
                assert v.K == row['Kstar']
        result['A1'] = output
    else:
        start = None
        if arm == 'XW':
            source = task_dir(raw, iid, 'A1')
            committed = json.loads((source / 'committed.json').read_text(encoding='utf-8'))
            assert sha(source / 'result.json') == committed['result_sha256']
            a1 = json.loads((source / 'result.json').read_text(encoding='utf-8'))['A1']
            if qualified(a1, row['Kstar'], 30):
                start = [dict(head=h, members=m) for h, m in a1['saved30']['clusters']]
        timeout = CFG['trial_exact_timeout_s'] if phase == 'trial' else CFG['exact_timeout_s']
        result['exact'] = exact_hs.solve(data['adjacency'], row['L'], row['U'], row['H'],
                                         row['Kstar'], timeout, start, out / 'highs.log')
        if start is not None:
            assert result['exact']['start']['acceptance_log'] is not None
            assert result['exact']['events'][0]['J'] <= a1['saved30']['J']
        if arm == 'XW':
            result['total_with_A1_s'] = CFG['budget_s'] + result['exact']['wall_time']
    result.update(cpu_s=time.process_time()-c0, wall_s=time.perf_counter()-w0,
                  max_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  code_sha256=code_hashes(), config_sha256=sha(HERE / 'config.json'),
                  upload_manifest_sha256=sha(HERE / 'upload_manifest.json'),
                  instance_sha256=row['sha256'], host=platform.node(), finished=now())
    dump(out / 'result.json', result)
    dump(out / 'committed.json', dict(result_sha256=sha(out / 'result.json'), task=result['task']))


def c2():
    from bhcm.root_indexed import solve_rooted
    row = select_trial(read_rows(MANIFEST))[1]
    raw = HERE / 'raw/srv_trial'
    source = task_dir(raw, row['id'], 'XC') / 'result.json'
    cold = json.loads(source.read_text(encoding='utf-8'))['exact']
    data = R.load(row)
    exact = solve_rooted(data['adjacency'], row['L'], row['U'], row['H'], row['Kstar'],
                         timeout=CFG['trial_exact_timeout_s'], optimize_hops=True)
    J = min(e['J'] for e in cold['events']) if cold['events'] else None
    check = dict(id=row['id'], highspy_status=cold['status'], scipy_status=exact.status,
                 same_objective=J == exact.objective, scipy_wall_s=exact.wall_time)
    dump(raw / 'c2.json', check)
    assert cold['status'] == exact.status == 'optimal' and check['same_objective']
    print('C2_OK')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('gen')
    sub.add_parser('c2')
    p = sub.add_parser('fresh'); p.add_argument('manifest', type=Path)
    p = sub.add_parser('unit'); p.add_argument('--id', required=True)
    p.add_argument('--arm', choices=('A1', 'XC', 'XW'), required=True)
    p.add_argument('--phase', choices=('trial', 'formal'), required=True)
    args = ap.parse_args()
    if args.cmd == 'gen': gen()
    elif args.cmd == 'fresh': fresh(args.manifest)
    elif args.cmd == 'c2': c2()
    else: unit(args.id, args.arm, args.phase)


if __name__ == '__main__':
    main()
