"""R2 entry point. Run with the project's frozen Python environment."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
from math import ceil
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
import traceback
import warnings


ROOT = Path(__file__).resolve().parent
R1 = ROOT.parent / 'R1_严格逐簇闭环_本地补实验_20261221'
THREADS = ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_NUM_THREADS',
           'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
for env in THREADS:
    os.environ[env] = '1'
sys.path[:0] = [str(ROOT), str(R1)]

from p1_common import R, assert_partition, hashbytes, inputs, np, part, psutil, read, write
from run import Short, loadcase as load_short
from controllers import ARMS, TR_SOURCE, run_regional, run_single
from strict_gate import StrictGate


LIMIT = 300
CPUS = tuple(range(12))
KNOWN = 'test-q64-m2-n400-gauss_clusters-d12-i000-L8U12H3'
ROWS = {r['id']: r for r in inputs.rows}
CPU = None
WORK_LOG = None


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def worker_start(cpus, log_dir):
    global CPU, WORK_LOG
    CPU = cpus.get()
    psutil.Process().cpu_affinity([CPU])
    assert psutil.Process().cpu_affinity() == [CPU]
    WORK_LOG = log_dir / f'cpu{CPU:02}.jsonl'
    warnings.filterwarnings('ignore', message='Unrecognized options detected')
    log('worker_started', pid=os.getpid())


def log(event, **fields):
    entry = json.dumps(dict(time=now(), cpu=CPU, event=event, **fields), ensure_ascii=False)
    if WORK_LOG is None:
        print(entry, flush=True)
    else:
        with WORK_LOG.open('a', encoding='utf8') as file:
            file.write(entry + '\n')


def design():
    short = {e['unit']: e for e in read(R1/'design.json')['entries'] if e['batch'] == 'short'}
    assert len(short) == 60 and KNOWN in short
    assert Counter((r['mobility'], r['N']) for r in ROWS.values()) == {
        (m, n): count for m in ('M1', 'M2') for n, count in ((100, 30), (200, 30), (400, 27))}
    assert len(ROWS) == 174 and tuple(map(tuple, inputs.cons)) == ((5, 10, 2), (8, 12, 3), (10, 20, 4))
    entries = []
    rotation = Counter()
    for row in sorted(ROWS.values(), key=lambda r: (r['mobility'], r['N'], r['id'])):
        for c in inputs.cons:
            unit = inputs.uid(row, c)
            start_dir = inputs.RAW / unit / 'start_GL'
            start = inputs.load(start_dir/'start.json')
            assert start['unit'] == unit and start['trace_sha256'] == row['sha256']
            e = dict(unit=unit, trace=row['id'], motion=row['mobility'], N=row['N'],
                     family=row['family'], degree=row['target_degree'], block=row['block'],
                     constraint=c, trace_sha256=row['sha256'], start_sha256=start['partition_sha256'],
                     limit=LIMIT, batch='short' if unit in short else 'remaining',
                     seed=R.unit_seed(unit), trace_seeds=row['seeds'], initial_covered=start['clustered'])
            if unit in short:
                assert all(e[key] == short[unit][key] for key in ('trace_sha256', 'start_sha256', 'constraint', 'limit'))
            stratum = (e['batch'], e['motion'], e['N'])
            shift = rotation[stratum] % len(ARMS)
            sequence = ARMS[::-1] if rotation[stratum] // len(ARMS) % 2 else ARMS
            e['order'] = sequence[shift:] + sequence[:shift]
            rotation[stratum] += 1
            entries.append(e)
    assert len(entries) == 522 and sum(e['batch'] == 'short' for e in entries) == 60
    assert [e['initial_covered'] for e in entries if e['unit'] == KNOWN] == [386]
    return entries


def configuration():
    p = psutil.Process()
    codes = {}
    files = [ROOT/name for name in ('run_experiment.py', 'controllers.py', 'strict_gate.py', 'state_sync.py')]
    files += [R1/name for name in ('run.py', 'install_policy.py', 'p1_common.py', 'feedback.py', 'matched.py')]
    files += [Path(module.__file__) for module in (R, R.MQR, R.M, R.SS, R.T, R.X, R.LL, R.R0m)]
    files += [inputs.Q/name for name in ('vmasc.py', 'localrule.py', 'config.json', 'traces_manifest_test.json')]
    files += [Path(sys.modules[R.Checker.__module__].__file__), Path(sys.modules[R.Clock.__module__].__file__),
              Path(inputs.__file__)]
    for file in files:
        codes[str(file.relative_to(ROOT.parent))] = inputs.sha(file)
    return dict(cpus=list(CPUS), available_cpus=p.cpu_affinity(),
                rotating_arms=ARMS, thread_limits={k: os.environ[k] for k in THREADS},
                executable=sys.executable, python=sys.version, platform=platform.platform(),
                processor=os.environ.get('PROCESSOR_IDENTIFIER', platform.processor()),
                numpy=np.__version__, psutil=psutil.__version__, scipy=sys.modules['scipy'].__version__,
                codes=codes, tr_source_sha256=hashbytes(TR_SOURCE.encode()),
                raw_format=1, tick_s=1, ticks_scored=[1, LIMIT],
                boot_seed=6261221, boot_replicates=10000)


def graph_archive(tr, e, dest):
    path = dest / 'graphs' / (e['trace'] + '.npz')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pack = np.stack([np.packbits(a) for a in tr.frames])
        stage = path.with_suffix('.tmp')
        with stage.open('wb') as file:
            np.savez_compressed(file, adjacency=pack, n=tr.N, graph_sha256=tr.keys,
                                trace_sha256=e['trace_sha256'], bitorder='big')
        os.replace(stage, path)
    else:
        with np.load(path, allow_pickle=False) as archive:
            assert archive['graph_sha256'].tolist() == tr.keys and archive['trace_sha256'] == e['trace_sha256']
    return path


def check_run(raw, tr, c, init, limit, arm):
    assert len(raw['frames']) == len(raw['served']) == limit
    calls = {call['id']: call for call in raw['calls']}
    assert len(calls) == len(raw['calls']) == len(raw['launches'])
    for event in raw['launches']:
        t = event['t']
        call = calls[event['task']]
        assert t == call['t_launch'] < call['t_release']
        assert call['delay'] == max(1, ceil(call['wall_s']))
        assert call['t_release'] == t + call['delay'] + call['queue_wait']
        if call['outcome'] == 'cancelled':
            assert t <= call['cancelled_at'] < call['t_release']
        elif call['outcome'] == 'censored':
            assert call['t_release'] > limit
        else:
            assert call['resolved_at'] == call['t_release'] <= limit
            assert call['release_graph_sha256'] == tr.keys[call['resolved_at']]
        assert event['graph_sha256'] == call['launch_graph_sha256'] == tr.keys[t]
        scope = raw['frames'][t-1]
        if arm == 'TRrs':
            assert set(part((g, h) for _, g, h, off, _ in event['state'] if not off)) <= set(scope)
        else:
            assert event['frame'] == scope
    settled = {e['task'] for e in raw['installs']}
    assert len(settled) == len(raw['installs'])
    assert settled == {ident for ident, call in calls.items()
                       if call['outcome'] not in ('censored', 'cancelled', 'failed')}
    by_tick = defaultdict(list)
    for event in raw['installs']:
        by_tick[event['t']].append(event)
        assert event['graph_sha256'] == tr.keys[event['t']]
    previous = dict(init)
    previous_label = None
    counts = Counter()
    gate = StrictGate(tr.N)
    for t, frame in enumerate(raw['frames'], 1):
        check = R.Checker(tr.adjacency(t), *c)
        assert_partition(frame, tr.N)
        active = set(previous)
        for event in by_tick[t]:
            removed = set(dict(event['old']))
            assert removed <= active, (arm, t, event['task'])
            active = (active - removed) | set(dict(event['output']))
        assert active == set(dict(frame)), (arm, t, 'membership replay')
        assert raw['served'][t-1] == gate.coverage(check, frame), (arm, t, 'score')
        for g, h in frame:
            if not check.head_ok(g, h):
                assert previous.get(g) == h, (arm, t, g, h, 'illegal installation')
                counts['incumbent_illegal_clusters'] += 1
                counts['incumbent_illegal_uav_ticks'] += len(g)
        counts['unassigned_uav_ticks'] += tr.N - sum(len(g) for g, _ in frame)
        label = R.X.label(tr.N, frame)
        if previous_label is not None:
            counts.update(R.X.changes(*previous_label, *label))
        previous_label = label
        previous = dict(frame)
    decisions = [d for event in raw['installs'] for d in event['decisions']]
    return dict(served_uav_ticks=sum(raw['served']), evaluated_uav_ticks=tr.N*limit,
                transitions=limit-1, migration=counts['changed'], moved=counts['moved'],
                joined=counts['joined'], left=counts['left'], head_changes=counts['head_changes'],
                unassigned_uav_ticks=counts['unassigned_uav_ticks'],
                incumbent_illegal_clusters=counts['incumbent_illegal_clusters'],
                incumbent_illegal_uav_ticks=counts['incumbent_illegal_uav_ticks'],
                illegal_installations=0, call_outcomes=dict(Counter(c['outcome'] for c in calls.values())),
                accepted_parts=sum(d['accepted'] for d in decisions),
                rejected_parts=sum(not d['accepted'] for d in decisions),
                changed_parts=len(decisions), tasks=len(calls),
                slow_tasks=sum(call['delay'] > 1 for call in calls.values()))


def case(e, tr, row, groups, heads, graph_path, dest, *, arms=None, limit=LIMIT):
    unit = e['unit']
    started = perf_counter()
    init = part(zip(groups, heads, strict=True))
    initial_covered = sum(len(g) for g, _ in init)
    assert initial_covered == e['initial_covered']
    check = R.Checker(tr.adjacency(1), *e['constraint'])
    assert all(check.head_ok(g, h) for g, h in init)
    records = {}
    folder = dest / 'raw' / unit
    if arms is None:
        arms = e['order']
    for position, arm in enumerate(arms):
        log('arm_started', unit=unit, arm=arm, position=position, pid=os.getpid())
        if arm == 'TRrs':
            raw = run_regional(tr, row, e['constraint'], unit, groups, heads, limit)
        else:
            raw = run_single(arm, tr, e['constraint'], unit, groups, heads, limit)
        verified_at = perf_counter()
        scores = check_run(raw, tr, e['constraint'], init, limit, arm)
        raw['timings']['validation_wall_s'] = perf_counter() - verified_at
        record = dict(**raw, case=e, arm=arm, cpu=CPU, position=position, initial=init,
                      graph=str(graph_path.relative_to(dest)), scores=scores, limit=limit)
        path = folder / (arm+'.json.gz')
        saved_at = perf_counter()
        write(path, record)
        storage_s = perf_counter()-saved_at
        records[arm] = dict(scores=scores, timings=raw['timings'], storage_wall_s=storage_s,
                            bytes=path.stat().st_size, sha256=inputs.sha(path), path=str(path.relative_to(dest)))
        log('arm_finished', unit=unit, arm=arm, position=position, tasks=scores['tasks'],
            native_wall_s=raw['timings']['solver_wall_s'], elapsed_wall_s=raw['timings']['elapsed_wall_s'],
            bytes=records[arm]['bytes'])
    end = dict(unit=unit, cpu=CPU, pid=os.getpid(), case=e, order=arms, arms=records,
               total_wall_s=perf_counter()-started, completed=now(), graph=str(graph_path.relative_to(dest)),
               limit=limit)
    write(folder/'complete.json', end)
    log('case_finished', unit=unit, total_wall_s=end['total_wall_s'])
    return end


def trace_bundle(entries, dest):
    row = ROWS[entries[0]['trace']]
    tr = None
    for e in entries:
        try:
            assert e['trace'] == row['id']
            if tr is None and e['batch'] == 'short':
                _, _, _, groups, heads, graphs = load_short(e)
                tr = graphs['short']
            else:
                if tr is None:
                    tr = Short(inputs.trace(row))
                g_file = inputs.RAW / e['unit'] / 'start_GL' / 'partition.json'
                assert inputs.sha(g_file) == e['start_sha256']
                partition = read(g_file)
                groups, heads = partition['groups'], partition['heads']
            graph_path = graph_archive(tr, e, dest)
            case(e, tr, row, groups, heads, graph_path, dest)
        except Exception as exc:
            log('case_failed', unit=e['unit'], error=repr(exc), detail=traceback.format_exc())
            raise
    return [e['unit'] for e in entries]


def inspect_commit(dest, e):
    path = dest/'raw'/e['unit']/'complete.json'
    if not path.exists():
        return
    data = read(path)
    assert data['case'] == e and data['limit'] == LIMIT and data['order'] == e['order']
    assert set(data['arms']) == set(ARMS)
    for info in data['arms'].values():
        p = dest/info['path']
        assert p.stat().st_size == info['bytes'] and inputs.sha(p) == info['sha256']
    assert (dest/data['graph']).is_file()
    return data


def schedule(entries, phase):
    bundles = defaultdict(list)
    for entry in entries:
        bundles[entry['trace']].append(entry)
    if phase == 'short':
        timing = {}
        for line in (R1/'run.log').read_text(encoding='utf8').splitlines():
            fields = line.split()
            if len(fields) == 9 and fields[1] == 'done' and fields[4:6] == ['TRrs', 'strict']:
                timing[fields[3]] = float(fields[-1])
        weight = {e['unit']: timing.get(e['unit'], 0) for e in entries}
    else:
        weight = {e['unit']: inputs.load(inputs.RAW/e['unit']/'TRrsW_r1'/'result.json')['wall_s']
                  for e in entries}
    return sorted(bundles.values(), key=lambda bundle: -sum(5 + e['N']/20 + weight[e['unit']] for e in bundle))


def run_phase(phase, dest, workers):
    if not (ROOT/'diagnostics'/'e1_pass.json').is_file():
        raise RuntimeError('E1 integration tests have no completion record')
    started = perf_counter()
    entries = read(dest/'design.json') if (dest/'design.json').exists() else design()
    env = configuration()
    if (dest/'environment.json').exists():
        stored = read(dest/'environment.json')
        assert stored == json.loads(json.dumps(env)), 'The formal suite must use the same code and environment.'
    else:
        write(dest/'environment.json', env)
        write(dest/'design.json', entries)
        (dest/'tr_controller_snapshot.txt').write_text(TR_SOURCE, encoding='utf8')
    entries = read(dest/'design.json')
    if phase == 'remaining':
        short = [e for e in entries if e['batch'] == 'short']
        assert all(inspect_commit(dest, e) for e in short), 'The first 60 paired cases must complete first.'
    phase_entries = [e for e in entries if e['batch'] == phase]
    waiting = [e for e in phase_entries if inspect_commit(dest, e) is None]
    assert 1 <= workers <= len(CPUS)
    log_dir = dest/'logs'/phase
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs = schedule(waiting, phase)
    log('phase_started', phase=phase, workers=workers, waiting=len(waiting), total=len(phase_entries),
        cpus=CPUS[:workers], pid=os.getpid())
    context = mp.get_context('spawn')
    available = context.Queue()
    for cpu in CPUS[:workers]:
        available.put(cpu)
    errors = []
    complete = len(phase_entries) - len(waiting)
    with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=worker_start,
                             initargs=(available, log_dir)) as pool:
        futures = {pool.submit(trace_bundle, bundle, dest): [e['unit'] for e in bundle] for bundle in jobs}
        for future in as_completed(futures):
            try:
                units = future.result()
            except Exception as exc:
                errors.append((futures[future], repr(exc)))
                log('bundle_failed', units=futures[future], error=repr(exc))
                continue
            complete += len(units)
            log('phase_progress', phase=phase, cases_completed=complete, total=len(phase_entries),
                units=units, elapsed_s=perf_counter()-started)
    records = [inspect_commit(dest, e) for e in phase_entries]
    if errors or any(r is None for r in records):
        write(dest/f'errors_{phase}.json', errors)
        raise RuntimeError(f'{phase}: {sum(r is None for r in records)} incomplete cases')
    summary = dict(phase=phase, cases=len(records), runs=len(records)*len(ARMS),
                   method_ticks=len(records)*len(ARMS)*LIMIT, elapsed_s=perf_counter()-started,
                   raw_bytes=sum(i['bytes'] for r in records for i in r['arms'].values()),
                   by_arm={arm: {k: sum(r['arms'][arm]['timings'].get(k, 0.) for r in records)
                                for k in records[0]['arms'][arm]['timings']} for arm in ARMS},
                   by_cpu=[dict(cpu=cpu, cases=sum(r['cpu'] == cpu for r in records),
                                wall_s=sum(r['total_wall_s'] for r in records if r['cpu'] == cpu))
                           for cpu in CPUS[:workers]], completed=now())
    write(dest/f'complete_{phase}.json', summary)
    log('phase_finished', **summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('short', 'remaining', 'design', 'smoke'))
    parser.add_argument('--workers', type=int, default=len(CPUS))
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--limit', type=int, default=30)
    args = parser.parse_args()
    if args.phase == 'design':
        entries = design()
        log('design_checked', cases=len(entries), incomplete_initial=sum(e['initial_covered'] < e['N'] for e in entries),
            short_cases=sum(e['batch'] == 'short' for e in entries),
            short_incomplete_initial=sum(e['batch'] == 'short' and e['initial_covered'] < e['N'] for e in entries))
    elif args.phase == 'smoke':
        global CPU
        CPU = CPUS[0]
        psutil.Process().cpu_affinity([CPU])
        entry = next(e for e in design() if e['unit'] == KNOWN)
        unit, constraint, row, groups, heads, graphs = load_short(entry)
        assert unit == entry['unit'] and constraint == tuple(entry['constraint'])
        tr = graphs['short']
        dest = ROOT/'diagnostics'/(f'smoke_{args.arm or "six"}_{args.limit}')
        graph_path = graph_archive(tr, entry, dest)
        case(entry, tr, row, groups, heads, graph_path, dest,
             arms=(args.arm,) if args.arm else ARMS, limit=args.limit)
    else:
        run_phase(args.phase, ROOT/'formal', args.workers)


if __name__ == '__main__':
    mp.freeze_support()
    main()
