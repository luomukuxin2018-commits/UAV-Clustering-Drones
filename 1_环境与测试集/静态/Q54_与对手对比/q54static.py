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
import shutil
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / '数据'   # [整理] 原为 HERE.parent。数据和生成的实例都在 1_环境与测试集/数据，保持原来的相对路径
sys.path.insert(0, str(HERE.parents[2])); import layout; layout.use('static')   # [整理] 原为把 ROOT、HERE 放进 sys.path
from bhcm.io import sha, now, dump, append, log
from b3ep import q21run as R, q22run as Q22, q25run as Q25, q28run as Q28

CFG = json.loads((HERE / 'config_static.json').read_text(encoding='utf-8'))
R.ROOT = Q22.ROOT = ROOT
Q22.TUNED = ROOT/'Q21_同类约束分簇对比'/'tuned.json'
ARMS = dict(A=('J1','J3','J4','J2q21'), B=('J1','J2','J3','J4','G','J2q21'))


def select_group(group):
    global MANIFEST, GROUP
    GROUP = CFG['groups'][group[-1]]
    MANIFEST = HERE / GROUP['manifest']
    Q25.NS_SEED = R.NS_SEED = GROUP['ns_seed']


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











def make_tasks(rows, group):
    eligible = sorted((r for r in rows if not r['ruled_out']), key=lambda r: r['id'])
    all_ids = sorted(r['id'] for r in rows)
    selected = [r for r in eligible if r['id'] in CFG['trial_units'][group[-1]]] if group.startswith('trial_') else eligible
    arms = ARMS[group[-1]]
    return [dict(task=r['id'], id=r['id'], N=r['N'], index=all_ids.index(r['id']),
                 arm_order=list(arms[all_ids.index(r['id']) % len(arms):] + arms[:all_ids.index(r['id']) % len(arms)]))
            for r in selected]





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
    import resource
    warnings.filterwarnings('ignore', message='Unrecognized options detected')
    rows = read_rows(MANIFEST)
    t = next(t for t in make_tasks(rows, group) if t['task'] == task)
    row = next(r for r in rows if r['id'] == t['id'])
    data = R.load(row)
    w0, c0 = time.perf_counter(), time.process_time()
    result = dict(row, task=task, group=group, arm_order=t['arm_order'])
    for name in result['arm_order']:
        m = 'J2' if name == 'J2q21' else name
        seed = Q25.gseed(f"{row['graph']}-{m}", 'algorithm') % 2147483648
        arm = Q28.arm_g(data,row) if name == 'G' else Q25.arm_opp(data,row,name,CFG['opponents'][name],seed)
        check_saved(data,row,arm,name)
        result[name] = arm
    result.update(cpu_s=time.process_time()-c0, wall_s=time.perf_counter()-w0,
                  max_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  code_sha256=code_hashes(), config_sha256=sha(HERE/'config_static.json'),
                  instance_sha256=row['sha256'], host=platform.node(), finished=now())
    with Path(out).open('x',encoding='utf-8') as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False)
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
    free = list(range(GROUP['processes']))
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
            cmd = ['taskset', '-c', str(GROUP['cores'][slot]), sys.executable, '-I', '-B', '-X', 'utf8',
                   str(HERE / 'q54static.py'), 'unit', '--task', t['task'], '--group', group, '--out', str(output)]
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
        assert r['code_sha256'] == codes and r['config_sha256'] == sha(HERE / 'config_static.json')
        source = ROOT / rows[r['id']]['path']
        assert r['instance_sha256'] == rows[r['id']]['sha256'] == sha(source)
    if (raw / 'results.jsonl').exists():
        assert records(raw / 'results.jsonl') == rs
    else:
        with (raw / 'results.jsonl').open('x', encoding='utf-8') as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n')
    print('MERGED', len(rs), 'EXPECTED', len(expected))








def trial_checks(rs, group):
    arms = ARMS[group[-1]]
    assert len(rs) == 2 and {r['id'] for r in rs} == set(CFG['trial_units'][group[-1]])
    assert sum(len(r['arm_order']) for r in rs) == 2 * len(arms)
    peak = max(r['max_rss_kb'] for r in rs)
    print('MAX_RSS_KB',peak)
    if group == 'trial_B': assert 12 * peak <= 28 * 1024**2
    for arm in arms:
        used = max(r[arm]['cpu_s'] for r in rs)
        print('ARM_MAX_CPU_S',arm,used)
        assert used <= 60


def inputscopy():
    for batch, group in ((51,'A'),(53,'B')):
        rows = read_rows(HERE/CFG['groups'][group]['manifest'])
        assert len(rows) == 600
        for row in rows:
            dest = ROOT/row['path']; dest.parent.mkdir(parents=True,exist_ok=True)
            batch_root = HERE.parents[3] / 'reproduction' / '代码文件' / '实验项目' / 'BHCM_v10_实验'
            archive = next(batch_root.glob(f'Q{batch}_*')) / 'server_pull' / 'all' / 'inputs' / 'test' / dest.name
            if not dest.exists():
                shutil.copyfile(archive, dest)
            assert sha(dest) == row['sha256']
    print('INPUTS_OK',600,600)


def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='cmd',required=True)
    sub.add_parser('inputscopy')
    for cmd in ('unit','launch','merge','trialcheck'):
        p=sub.add_parser(cmd); p.add_argument('--group',required=True,choices=('trial_A','trial_B','A','B'))
        if cmd=='unit': p.add_argument('--task',required=True); p.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if a.cmd=='inputscopy': inputscopy(); return
    select_group(a.group)
    if a.cmd=='unit': unit(a.task,a.group,a.out)
    elif a.cmd=='launch': launch(a.group)
    elif a.cmd=='merge': merge(a.group,HERE/'raw'/a.group,MANIFEST)
    else:
        trial_checks(records(HERE/'raw'/a.group/'results.jsonl'),a.group)
        print('TRIAL_CHECKS_OK')


if __name__ == '__main__':
    main()
