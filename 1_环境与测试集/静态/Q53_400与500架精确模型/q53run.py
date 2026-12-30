"""Q53 generation, task execution and consistency checks. Run from the project root."""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
import warnings
from dataclasses import asdict
from collections import deque
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / '数据'   # [整理] 原为 HERE.parent。数据和生成的实例都在 1_环境与测试集/数据，保持原来的相对路径
sys.path.insert(0, str(HERE.parents[2])); import layout; layout.use('static')   # [整理] 原为把 ROOT、HERE 放进 sys.path
from bhcm.io import sha, now, dump, append, log
from bhcm.root_indexed import solve_rooted
from b3ep import q21run as R, q22run as Q22, q25run as Q25, alg1_a4

CFG = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
assert sha(ROOT / CFG['a4cal_source']) == CFG['a4cal_sha256']
alg1_a4.A4_ATTEMPTS.setdefault(500, json.loads((ROOT / CFG['a4cal_source']).read_text(encoding='utf-8'))['a4_attempts'])
Q25.NS_SEED = R.NS_SEED = CFG['ns_seed']
MANIFEST = HERE / 'inputs_manifest_test.json'


def read_rows(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))['rows']


def records(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]


def token(name):
    return hashlib.sha256(name.encode()).hexdigest()[:20]


def code_hashes():
    paths = list(HERE.glob('*.py')) + list((HERE / 'b3ep').glob('*'))
    paths += list((HERE / 'tests').glob('*.py')) + list((HERE / 'checks').glob('*.py'))
    return {p.relative_to(HERE).as_posix(): sha(p) for p in sorted(paths) if p.is_file()}


def gen():
    radius_file = ROOT / CFG['radius_source']
    assert sha(radius_file) == CFG['radius_sha256']
    radius = {(r['N'], r['family'], r['target_degree']): r['radius']
              for r in json.loads(radius_file.read_text(encoding='utf-8'))}
    outdir = ROOT / 'Q53_400与500架精确模型度量' / 'inputs' / 'test'   # [整理] 原为 HERE / 'inputs' / 'test'
    outdir.mkdir(parents=True)
    rows = []
    for N in CFG['sizes']:
        for family in CFG['families']:
            for degree in CFG['degrees']:
                rad = radius[N, family, degree]
                for block in range(CFG['blocks']):
                    with Q25.namespace(CFG['ns_seed']):
                        for draw in range(CFG['max_draws']):
                            iid, xy, keep, dist = R.base(N, family, degree, block, CFG['split'], draw)
                            up = keep & (dist <= rad * rad)
                            a = up | up.T
                            if not any(R.ruled_out(a, L, U) for L, U, _ in CFG['constraints']):
                                break
                    graph = f"{CFG['split']}-{iid}"
                    for L, U, H in CFG['constraints']:
                        gid = f'{graph}-L{L}U{U}H{H}'
                        path = outdir / f'{gid}.npz'
                        np.savez_compressed(path, positions=xy, adjacency=a)
                        rows.append(dict(id=gid, graph=graph, N=N, family=family,
                            target_degree=degree, block=block, draw=draw, radius=rad,
                            L=L, U=U, H=H, Kstar=round(2 * N / (L + U)),
                            seed=Q25.gseed(graph, 'algorithm') % 2147483648,
                            path=path.relative_to(ROOT).as_posix(), sha256=sha(path),
                            content_sha256=R.content_hash(xy, a), ruled_out=R.ruled_out(a, L, U)))
                        if N == 500 and (L, U, H) == (10, 20, 4):
                            rows[-1]['nv'] = model_variables(a, H)
    dump(MANIFEST, dict(created=now(), namespace=CFG['ns_seed'], rows=rows))
    print('GENERATED', len(rows), 'EXCLUDED', sum(r['ruled_out'] for r in rows))


def freshness(new, old):
    old = [r for r in old if 'content_sha256' in r]
    files = {r['sha256'] for r in old if 'sha256' in r}
    contents = {r['content_sha256'] for r in old}
    names = {r['graph'] for r in old if 'graph' in r}
    graphs = {r['graph']: r['content_sha256'] for r in new}
    return dict(file_overlap=sum(r['sha256'] in files for r in new),
                content_overlap=sum(r['content_sha256'] in contents for r in new),
                graph_overlap=sum(g in names for g in graphs),
                internal_graph_duplicates=len(graphs) - len(set(graphs.values())))


def fresh(manifest):
    new = read_rows(manifest)
    old = []
    scanned = 0
    outside = []
    for base, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in ('.venv', '.git', '__pycache__', HERE.name)]
        for name in names:
            if name.startswith('inputs_manifest_') and name.endswith('.json'):
                p = Path(base) / name
                doc = json.loads(p.read_text(encoding='utf-8-sig'))
                old.extend(doc['rows'] if isinstance(doc, dict) else doc)
                scanned += 1
    for base, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in ('.venv', '.git', '__pycache__', 'raw', 'inputs',
                    'traces', 'summary', 'server_pull', 'upload_dependencies', HERE.name)
                    and not d.startswith('server_upload')]
        for name in names:
            p = Path(base) / name
            allowed = (p.suffix == '.py' or (name.startswith('inputs_manifest_') and name.endswith('.json'))
                       or (name == 'config.json' and p.parent.parent == ROOT and p.parent.name.startswith('Q')))
            if allowed and CFG['ns_seed'] in p.read_text(encoding='utf-8-sig'):
                outside.append(p.relative_to(ROOT).as_posix())
    result = dict(freshness(new, old), namespace_outside=outside, manifests_scanned=scanned,
                  manifest_sha256=sha(manifest), created=now())
    result['passed'] = all(result[k] == 0 for k in ('file_overlap', 'content_overlap', 'graph_overlap', 'internal_graph_duplicates')) and not outside
    dump(HERE / 'fresh_report.json', result)
    print('FRESH_OK' if result['passed'] else 'FRESH_FAILED', json.dumps(result))
    assert result['passed']


def make_tasks(rows, group):
    eligible = [r for r in rows if not r['ruled_out']]
    order = lambda r: hashlib.sha256(r['id'].encode()).hexdigest()
    if group == 'trial':
        large = [r for r in eligible if r['N'] == 500 and (r['L'], r['U'], r['H']) == (10, 20, 4)]
        t1 = min(large, key=lambda r: (-r['nv'], order(r)))
        t2 = min((r for r in large if r['id'] != t1['id']), key=order)
        t3 = min((r for r in eligible if r['N'] == 500 and (r['L'], r['U'], r['H']) == (8, 12, 3)), key=order)
        t4 = min((r for r in eligible if r['N'] == 400 and (r['L'], r['U'], r['H']) == (10, 20, 4)), key=order)
        t5 = min((r for r in eligible if r['N'] == 500 and (r['L'], r['U'], r['H']) == (5, 10, 2)), key=order)
        selected = [(t1, ('X', 'X30', 'H')), (t2, ('X',)), (t3, ('X',)), (t4, ('X', 'X30', 'H')), (t5, ('X',))]
    else:
        selected = [(r, ('X', 'X30', 'H')) for r in eligible]
    tasks = []
    for r, kinds in selected:
        for kind in kinds:
            timeout = CFG['exact_short_timeout_s'] if kind == 'X30' else CFG['budget_s'] if kind == 'H' else CFG['trial_exact_timeout_s'] if group == 'trial' else CFG['exact_timeout_s']
            tasks.append(dict(task=r['id'] + ':' + kind, id=r['id'], kind=kind, N=r['N'], timeout_s=timeout))
    return sorted(tasks, key=lambda t: hashlib.sha256(t['task'].encode()).hexdigest())


def tasks(group, manifest, out):
    result = make_tasks(read_rows(manifest), group)
    dump(out, dict(group=group, manifest_sha256=sha(manifest), tasks=result))
    print('TASK_COUNTS', {kind: sum(t['kind'] == kind for t in result) for kind in ('X', 'X30', 'H')})


def reading(arm, t=30):
    return next(r for r in arm['readings'] if r['t_read'] == t)


def check_saved(data, row, arm):
    s = arm['saved30']
    r = reading(arm, CFG['budget_s'])
    assert s['legal'] == r['legal']
    if s['legal']:
        part = [dict(head=h, members=m) for h, m in s['clusters']]
        v = R.metrics(data['adjacency'], part, row)
        assert v['legal'] and v['K'] == s['K'] == r['K'] and v['J'] == s['J'] == r['J']


def unit(task, group, out):
    import resource
    warnings.filterwarnings('ignore', message='Unrecognized options detected')
    rows = read_rows(MANIFEST)
    t = next(t for t in make_tasks(rows, group) if t['task'] == task)
    row = next(r for r in rows if r['id'] == t['id'])
    data = R.load(row)
    w0, c0 = time.perf_counter(), time.process_time()
    result = {k: row[k] for k in ('id', 'graph', 'N', 'family', 'target_degree', 'block', 'L', 'U', 'H', 'Kstar')}
    result.update(task=task, kind=t['kind'], group=group)
    if t['kind'] in ('X', 'X30'):
        x0 = time.process_time()
        x = solve_rooted(data['adjacency'], row['L'], row['U'], row['H'], row['Kstar'],
                         timeout=t['timeout_s'], optimize_hops=True)
        assert x.status in ('optimal', 'feasible', 'timeout', 'infeasible')
        result['X'] = dict(asdict(x), cpu_s=time.process_time() - x0, timeout_s=t['timeout_s'])
        if x.groups is not None:
            part = [dict(head=h, members=m) for h, m in zip(x.heads, x.groups)]
            v = R.metrics(data['adjacency'], part, row)
            assert v['legal'] and v['K'] == row['Kstar'] and v['J'] == x.objective
            result['X']['partition'] = part
        else:
            result['X']['partition'] = None
    else:
        arm = Q25.arm_b3ep(data, row)
        if 'timeline' not in arm:
            arm['timeline'] = []
        check_saved(data, row, arm)
        result['B3E+'] = arm
    result.update(cpu_s=time.process_time() - c0, wall_s=time.perf_counter() - w0,
                  max_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  code_sha256=code_hashes(), config_sha256=sha(HERE / 'config.json'),
                  instance_sha256=row['sha256'], host=platform.node(), finished=now())
    with Path(out).open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def launch(group):
    import psutil
    bad, load_cores = Q22.preflight()
    log(HERE, f'preflight group={group} foreign_python={bad} background_cores_60s={load_cores}')
    assert not bad and load_cores < .5
    print('PREFLIGHT_OK', now(), flush=True)
    raw = HERE / 'raw' / group
    units = raw / 'units'
    units.mkdir(parents=True, exist_ok=True)
    (raw / 'memory.jsonl').open('a', encoding='utf-8').close()
    rows = read_rows(MANIFEST)
    plan = make_tasks(rows, group)
    if not (raw / 'plan.json').exists():
        dump(raw / 'plan.json', dict(group=group, manifest_sha256=sha(MANIFEST), tasks=plan))
    else:
        assert json.loads((raw / 'plan.json').read_text(encoding='utf-8'))['tasks'] == plan
    todo = [t for t in plan if not (units / f"{token(t['task'])}.json").exists()]
    env = dict(os.environ, PYTHONHASHSEED='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    processes = CFG['trial_processes'] if group == 'trial' else json.loads((HERE / 'raw/trial/processes.json').read_text(encoding='utf-8'))['P']
    free = list(range(processes))
    running = []
    failed = False
    last_sample = time.perf_counter()
    while todo or running:
        while todo and free and not failed:
            t, slot = todo.pop(0), free.pop(0)
            name = token(t['task'])
            output = units / f'{name}.json'
            errpath = units / f'{name}.stderr.txt'
            if errpath.exists():
                errpath.rename(errpath.with_name(errpath.name + '.' + str(time.time_ns())))
            cmd = ['taskset', '-c', str(CFG['cores'][slot]), sys.executable, '-I', '-B', '-X', 'utf8',
                   str(HERE / 'q53run.py'), 'unit', '--task', t['task'], '--group', group, '--out', str(output)]
            err = errpath.open('w', encoding='utf-8')
            running.append((subprocess.Popen(cmd, stdout=err, stderr=err, cwd=ROOT, env=env), t, err, slot, time.perf_counter()))
        if failed and not running:
            break
        time.sleep(.5)
        sample = time.perf_counter() - last_sample >= 60
        rss = {}
        for item in list(running):
            process, t, err, slot, start = item
            status = process.poll()
            watchdog = CFG['watchdog_s']['trial' if group == 'trial' else t['kind']]
            elapsed = time.perf_counter() - start
            if status is None:
                if sample:
                    rss[t['task']] = psutil.Process(process.pid).memory_info().rss // 1024
                if elapsed <= watchdog:
                    continue
                process.kill()
                process.wait()
                append(raw / 'exits.jsonl', dict(task=t['task'], exit='watchdog', wall_s=elapsed, at=now()))
                if t['kind'] in ('X', 'X30'):
                    row = next(r for r in rows if r['id'] == t['id'])
                    result = killed_record(t, row, group, watchdog)
                    with (units / f"{token(t['task'])}.json").open('x', encoding='utf-8') as f:
                        json.dump(result, f, ensure_ascii=False, allow_nan=False)
                        f.write('\n')
                else:
                    failed = True
            else:
                append(raw / 'exits.jsonl', dict(task=t['task'], exit=status, wall_s=elapsed, at=now()))
                failed |= status != 0
            err.close()
            running.remove(item)
            free.append(slot)
        if sample:
            available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))
            append(raw / 'memory.jsonl', dict(at=now(), mem_available_kb=available, rss_kb=rss))
            last_sample = time.perf_counter()
    print('LAUNCH_END', int(failed), 'SUBMITTED', len(list(units.glob('*.json'))), 'PLANNED', len(plan), flush=True)
    assert not failed


def merge(group, raw, manifest):
    plan = make_tasks(read_rows(manifest), group)
    expected = {t['task'] for t in plan}
    rs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((raw / 'units').glob('*.json'))]
    assert len(rs) == len(expected) and {r['task'] for r in rs} == expected
    rows = {r['id']: r for r in read_rows(manifest)}
    codes = code_hashes()
    for r in rs:
        assert r['code_sha256'] == codes and r['config_sha256'] == sha(HERE / 'config.json')
        source = Path(manifest).parent / Path(rows[r['id']]['path']).relative_to(HERE.name)
        assert r['instance_sha256'] == rows[r['id']]['sha256'] == sha(source)
    if (raw / 'results.jsonl').exists():
        assert records(raw / 'results.jsonl') == rs
    else:
        with (raw / 'results.jsonl').open('x', encoding='utf-8') as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n')
    print('MERGED', len(rs), 'EXPECTED', len(expected))


def lower_bound(x, N, K):
    if x['status'] == 'optimal':
        return x['objective']
    dual = x['mip_dual_bound']
    return max(N - K, math.ceil(dual - 1e-6)) if dual is not None and math.isfinite(dual) else N - K


def compare_records(rs):
    exact = {r['id']: r['X'] for r in rs if r['kind'] == 'X'}
    short = {r['id']: r['X'] for r in rs if r['kind'] == 'X30'}
    contradictions = 0
    for r in rs:
        if r['kind'] == 'X30':
            x, y = exact[r['id']], r['X']
            contradictions += int((x['status'] == y['status'] == 'optimal' and x['objective'] != y['objective'])
                                  or (y['status'] == 'feasible' and y['objective'] < lower_bound(x, r['N'], r['Kstar'])))
        elif r['kind'] == 'H':
            x, y = exact[r['id']], short[r['id']]
            v = reading(r['B3E+'])
            if v['legal'] and v['K'] == r['Kstar']:
                contradictions += int(lower_bound(x, r['N'], r['Kstar']) > v['J']
                                      or x['status'] == 'infeasible' or y['status'] == 'infeasible')
    return contradictions


def trial_checks(rs):
    for r in rs:
        if r['kind'] in ('X', 'X30'):
            assert r['X']['timeout_s'] == CFG['trial_exact_timeout_s' if r['kind'] == 'X' else 'exact_short_timeout_s']
        else:
            assert r['cpu_s'] <= 60
            arm = r['B3E+']
            assert 'timeline' in arm
            if arm['saved30']['legal']:
                tl = [e for e in arm['timeline'] if e['t'] <= CFG['budget_s']]
                assert tl[-1]['J'] == reading(arm)['J']


def model_variables(a, H):
    n = len(a)
    nb = [list(map(int, np.flatnonzero(a[v]))) for v in range(n)]
    dist = np.full((n, n), H + 1, int)
    for h in range(n):
        dist[h, h] = 0
        queue = deque([h])
        while queue:
            u = queue.popleft()
            if dist[h, u] >= H:
                continue
            for v in nb[u]:
                if dist[h, v] > dist[h, u] + 1:
                    dist[h, v] = dist[h, u] + 1
                    queue.append(v)
    return n + int(((dist > 0) & (dist <= H)).sum()) + sum((H - d) * int((dist == d).sum()) for d in range(2, H + 1))


def killed_record(task, row, group, watchdog):
    result = {k: row[k] for k in ('id', 'graph', 'N', 'family', 'target_degree', 'block', 'L', 'U', 'H', 'Kstar')}
    x = {k: None for k in ('objective', 'mip_dual_bound', 'mip_gap', 'mip_node_count', 'wall_time', 'build_time',
                          'solve_time', 'n_variables', 'n_constraints', 'cpu_s', 'partition')}
    x.update(status='killed', timeout_s=task['timeout_s'])
    result.update(task=task['task'], kind=task['kind'], group=group, X=x, max_rss_kb=None, wall_s=watchdog,
                  code_sha256=code_hashes(), config_sha256=sha(HERE / 'config.json'), instance_sha256=row['sha256'],
                  host=platform.node(), finished=now())
    return result


def choose_p():
    raw = HERE / 'raw/trial'
    peaks = [r['max_rss_kb'] for r in records(raw / 'results.jsonl') if r['max_rss_kb'] is not None]
    peaks += [v for r in records(raw / 'memory.jsonl') for v in r['rss_kb'].values()]
    M = max(peaks) / 1048576
    P = min(len(CFG['cores']), math.floor(CFG['memory_budget_gib'] / (M * CFG['exact_timeout_s'] / CFG['trial_exact_timeout_s'])))
    dump(raw / 'processes.json', dict(M=M, P=P, formula='min(14, floor(24 / (M * 600 / 450)))'))
    print('M', M, 'P', P, flush=True)
    assert P >= 4


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('gen')
    sub.add_parser('choose-p')
    p = sub.add_parser('fresh'); p.add_argument('manifest', nargs='?', type=Path, default=MANIFEST)
    p = sub.add_parser('tasks'); p.add_argument('--group', choices=('trial', 'formal'), default='formal')
    p.add_argument('--manifest', type=Path, default=MANIFEST); p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('unit'); p.add_argument('--task', required=True); p.add_argument('--group', required=True, choices=('trial', 'formal')); p.add_argument('--out', type=Path, required=True)
    for cmd in ('launch', 'merge', 'compare-x'):
        p = sub.add_parser(cmd); p.add_argument('--group', required=True, choices=('trial', 'formal'))
        if cmd != 'launch': p.add_argument('--raw', type=Path)
        if cmd == 'merge': p.add_argument('--manifest', type=Path, default=MANIFEST)
    a = ap.parse_args()
    if a.cmd == 'gen': gen()
    elif a.cmd == 'choose-p': choose_p()
    elif a.cmd == 'fresh': fresh(a.manifest)
    elif a.cmd == 'tasks': tasks(a.group, a.manifest, a.out)
    elif a.cmd == 'unit': unit(a.task, a.group, a.out)
    elif a.cmd == 'launch': launch(a.group)
    elif a.cmd == 'merge': merge(a.group, a.raw if a.raw is not None else HERE/'raw'/a.group, a.manifest)
    else:
        rs = records((a.raw if a.raw is not None else HERE/'raw'/a.group) / 'results.jsonl')
        count = compare_records(rs)
        print('CONTRADICTIONS', count)
        assert count == 0
        if a.group == 'trial':
            trial_checks(rs)
            print('TRIAL_CHECKS_OK')


if __name__ == '__main__':
    main()
