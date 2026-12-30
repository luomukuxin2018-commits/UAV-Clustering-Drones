"""Q51 generation, task execution and consistency checks. Run from the project root."""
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
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / '数据'   # [整理] 原为 HERE.parent。数据和生成的实例都在 1_环境与测试集/数据，保持原来的相对路径
sys.path.insert(0, str(HERE.parents[2])); import layout; layout.use('static')   # [整理] 原为把 ROOT、HERE 放进 sys.path
from bhcm.io import sha, now, dump, append, log
from bhcm.root_indexed import solve_rooted
from b3ep import q21run as R, q22run as Q22, q25run as Q25, q28run as Q28

CFG = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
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
    outdir = ROOT / 'Q51_静态分簇最优差距与簇数敏感性' / 'inputs' / 'test'   # [整理] 原为 HERE / 'inputs' / 'test'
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
                            seeds={m: Q25.gseed(f'{graph}-{m}', 'algorithm') % 2147483648 for m in ('J2', 'G')},
                            path=path.relative_to(ROOT).as_posix(), sha256=sha(path),
                            content_sha256=R.content_hash(xy, a), ruled_out=R.ruled_out(a, L, U)))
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
            p = Path(base) / name
            if name.startswith('inputs_manifest_') and name.endswith('.json'):
                doc = json.loads(p.read_text(encoding='utf-8-sig'))
                old.extend(doc['rows'] if isinstance(doc, dict) else doc)
                scanned += 1
            if p.suffix in ('.py', '.json') and CFG['ns_seed'] in p.read_text(encoding='utf-8-sig'):
                outside.append(p.relative_to(ROOT).as_posix())
    result = dict(freshness(new, old), namespace_outside=outside, manifests_scanned=scanned,
                  manifest_sha256=sha(manifest), created=now())
    result['passed'] = all(result[k] == 0 for k in ('file_overlap', 'content_overlap', 'graph_overlap', 'internal_graph_duplicates')) and not outside
    dump(HERE / 'fresh_report.json', result)
    print('FRESH_OK' if result['passed'] else 'FRESH_FAILED', json.dumps(result))
    assert result['passed']


def make_tasks(rows, group):
    eligible = sorted((r for r in rows if not r['ruled_out']), key=lambda r: r['id'])
    all_ids = sorted(r['id'] for r in rows)
    selected = eligible if group == 'formal' else [
        min((r for r in eligible if r['N'] == N), key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())
        for N in CFG['sizes']]
    tasks = []
    for r in selected:
        for kind in ('X', 'H', 'K'):
            if kind == 'K' and r['N'] != CFG['k_size']:
                continue
            tasks.append(dict(task=r['id'] + ':' + kind, id=r['id'], kind=kind, N=r['N'],
                              index=all_ids.index(r['id']),
                              timeout_s=CFG['trial_exact_timeout_s'] if group == 'trial' else CFG['exact_timeout_s']))
    priority = lambda t: 0 if t['kind'] == 'X' and t['N'] == 200 else 1 if t['kind'] == 'K' else 2 if t['kind'] == 'H' else 3
    return sorted(tasks, key=lambda t: (priority(t), t['task']))


def tasks(group, manifest, out):
    result = make_tasks(read_rows(manifest), group)
    dump(out, dict(group=group, manifest_sha256=sha(manifest), tasks=result))
    print('TASK_COUNTS', {kind: sum(t['kind'] == kind for t in result) for kind in ('X', 'H', 'K')})


def reading(arm, name, t=30):
    r = next(r for r in arm['readings'] if r['t_read'] == t)
    return r if name == 'B3E+' else r['native']


def check_saved(data, row, arm, name):
    s = arm['saved30']
    r = reading(arm, name, CFG['budget_s'])
    assert s['legal'] == r['legal']
    if s['legal']:
        part = [dict(head=h, members=m) for h, m in s['clusters']]
        v = R.metrics(data['adjacency'], part, row)
        assert v['legal'] and v['K'] == s['K'] == r['K'] and v['J'] == s['J'] == r['J']


def unit(task, group, out):
    warnings.filterwarnings('ignore', message='Unrecognized options detected')
    rows = read_rows(MANIFEST)
    t = next(t for t in make_tasks(rows, group) if t['task'] == task)
    row = next(r for r in rows if r['id'] == t['id'])
    data = R.load(row)
    w0, c0 = time.perf_counter(), time.process_time()
    result = {k: row[k] for k in ('id', 'graph', 'N', 'family', 'target_degree', 'block', 'L', 'U', 'H', 'Kstar')}
    result.update(task=task, kind=t['kind'], group=group)
    if t['kind'] == 'X':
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
    elif t['kind'] == 'H':
        arms = ('B3E+', 'J2', 'G')
        i = t['index'] % len(arms)
        result['arm_order'] = list(arms[i:] + arms[:i])
        for name in result['arm_order']:
            if name == 'B3E+':
                arm = Q25.arm_b3ep(data, row)
            elif name == 'J2':
                arm = Q25.arm_opp(data, row, name, CFG['j2'], row['seeds'][name])
            else:
                arm = Q28.arm_g(data, row)
            if name == 'B3E+' and 'timeline' not in arm:
                arm['timeline'] = []
            check_saved(data, row, arm, name)
            result[name] = arm
    else:
        result['K_runs'] = []
        for offset in CFG['k_offsets']:
            K = row['Kstar'] + offset
            row_k = dict(row, Kstar=K)
            data = R.load(row_k)
            arm = Q25.arm_b3ep(data, row_k)
            check_saved(data, row_k, arm, 'B3E+')
            result['K_runs'].append(dict(K=K, offset=offset, arm=arm))
    result.update(cpu_s=time.process_time() - c0, wall_s=time.perf_counter() - w0,
                  code_sha256=code_hashes(), config_sha256=sha(HERE / 'config.json'),
                  instance_sha256=row['sha256'], host=platform.node(), finished=now())
    # The complete task JSON is Q28's submission marker. Write it only after all arms and assertions.
    with Path(out).open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def launch(group):
    bad, load_cores = Q22.preflight()
    log(HERE, f'preflight group={group} foreign_python={bad} background_cores_60s={load_cores}')
    assert not bad and load_cores < .5
    raw = HERE / 'raw' / group
    units = raw / 'units'
    units.mkdir(parents=True, exist_ok=True)
    plan = make_tasks(read_rows(MANIFEST), group)
    if not (raw / 'plan.json').exists():
        dump(raw / 'plan.json', dict(group=group, manifest_sha256=sha(MANIFEST), tasks=plan))
    else:
        assert json.loads((raw / 'plan.json').read_text(encoding='utf-8'))['tasks'] == plan
    todo = [t for t in plan if not (units / f"{token(t['task'])}.json").exists()]
    # Q28 submission-file resume, without a new lock/state-machine layer.
    env = dict(os.environ, PYTHONHASHSEED='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    free = list(range(CFG['processes']))
    running = []
    failed = False
    while todo or running:
        while todo and free and not failed:
            t, slot = todo.pop(0), free.pop(0)
            name = token(t['task'])
            output = units / f'{name}.json'
            errpath = units / f'{name}.stderr.txt'
            if errpath.exists():
                errpath.rename(errpath.with_name(errpath.name + '.' + str(time.time_ns())))
            cmd = ['taskset', '-c', str(CFG['cores'][slot]), sys.executable, '-I', '-B', '-X', 'utf8',
                   str(HERE / 'q51run.py'), 'unit', '--task', t['task'], '--group', group, '--out', str(output)]
            err = errpath.open('w', encoding='utf-8')
            running.append((subprocess.Popen(cmd, stdout=err, stderr=err, cwd=ROOT, env=env), t, err, slot, time.perf_counter()))
        if failed and not running:
            break
        time.sleep(.5)
        for item in list(running):
            process, t, err, slot, start = item
            if process.poll() is None and time.perf_counter() - start > CFG['watchdog_s']:
                process.kill()
                process.wait()
                append(raw / 'exits.jsonl', dict(task=t['task'], exit='watchdog', at=now()))
                failed = True
            elif process.poll() is None:
                continue
            else:
                append(raw / 'exits.jsonl', dict(task=t['task'], exit=process.returncode, wall_s=time.perf_counter()-start, at=now()))
                failed |= process.returncode != 0
            err.close()
            running.remove(item)
            free.append(slot)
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
    exact = {r['id']: r for r in rs if r['kind'] == 'X'}
    contradictions = 0
    for r in rs:
        if r['kind'] == 'X':
            continue
        x = exact[r['id']]['X']
        lb = lower_bound(x, r['N'], r['Kstar'])
        arms = [(name, r[name]) for name in ('B3E+', 'J2', 'G')] if r['kind'] == 'H' else [
            ('B3E+', k['arm']) for k in r['K_runs'] if k['K'] == r['Kstar']]
        for name, arm in arms:
            v = reading(arm, name)
            if v['legal'] and v['K'] == r['Kstar']:
                contradictions += int(lb > v['J'] or (x['status'] == 'optimal' and x['objective'] > v['J']))
    return contradictions


def trial_checks(rs):
    for r in rs:
        if r['kind'] == 'X':
            assert r['X']['timeout_s'] == CFG['trial_exact_timeout_s'] and r['wall_s'] <= 90
        elif r['kind'] == 'H':
            assert r['cpu_s'] <= 180
            arm = r['B3E+']
            assert 'timeline' in arm
            # Original Q24 omits a timeline when no start exists; such runs remain failures of legal delivery.
            if arm['saved30']['legal']:
                tl = [e for e in arm['timeline'] if e['t'] <= CFG['budget_s']]
                assert tl[-1]['J'] == reading(arm, 'B3E+')['J']
        else:
            assert r['cpu_s'] <= 240


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('gen')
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
