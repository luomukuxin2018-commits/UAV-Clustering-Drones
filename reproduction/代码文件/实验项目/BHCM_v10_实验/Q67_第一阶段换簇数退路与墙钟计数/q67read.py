"""Q67 archive-only reader. All persisted values are N or mobility x N aggregates.

Commands: benchmark; run; worker BATCH SHARD SHARDS OUTPUT; sample BATCH OUTPUT.
No driver is imported. Sources and algorithm copies are documented in replay_support.py
and instrumented_c1.py. Subprocesses exchange aggregate JSON only.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import collections
import gzip
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay_support import ROOT, PATHS, setup, static_data, search_start_only

F_NAMES = ('cut', 'repair', 'second_K', 'other_K_polish', 'second_all', 'tree', 'own', 'fail')
METHODS = ('TRrs', 'TR', 'Rf64', 'Rp10', 'Rp30')


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix == '.gz' else p.read_bytes())


def dump(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def static_items(batch):
    out = []
    for number in ((51, 53) if batch == 'S1' else (60,) if batch == 'S2' else (51,)):
        p = PATHS[number]
        rows = {r['id']: r for r in read(p / 'inputs_manifest_test.json')['rows']}
        if number == 60:
            # Q60/q60run.py:33-34,135-136: direct A1 paths, without opening XC/XW.
            docs = [read(p / 'server_pull/all/raw/srv_formal' /
                         hashlib.sha256((r['id'] + ':A1').encode()).hexdigest()[:20] / 'result.json')
                    for r in rows.values()]
        else:
            docs = [json.loads(line) for line in
                    (p / 'server_pull/all/raw/formal/results.jsonl').read_text(encoding='utf-8').splitlines()]
        for doc in docs:
            if number == 60:
                out.append((number, rows[doc['id']], doc['A1']))
            elif doc['kind'] == ('K' if batch == 'S3' else 'H'):
                if batch == 'S3':
                    # Q51/q51run.py:197-204: only Kstar changes, seed and all other row fields stay identical.
                    out.extend((number, dict(rows[doc['id']], Kstar=k['K']), k['arm']) for k in doc['K_runs'])
                else:
                    out.append((number, rows[doc['id']], doc['B3E+']))
    return sorted(out, key=lambda x: (x[0], x[1]['id'], x[1]['Kstar']))


def token(item):
    number, row, _ = item
    return f"{number}:{row['id']}:{row['Kstar']}"


def static_sample():
    candidates = [token(x) for batch in ('S1', 'S2') for x in static_items(batch)
                  if 'source' in x[2]['start']['first']]
    return set(random.Random('bhcm-q67-sample').sample(sorted(candidates), 20))


def tally():
    return dict(calls=0, E=0, other_attempts=0, other_feasible_calls=0,
                other_feasible_attempts=0, **{'F_' + f: 0 for f in F_NAMES},
                Kd=0, Kd_second=0, R=0, S=0, replay_unmatched=0)


def observation(first, final, k, fallbacks, internal):
    if 'source' in first:
        f = first['source']
    elif fallbacks:
        good = [x for x in fallbacks if x['legal']]
        f = ('tree' if good[-1]['kind'] == 'W1a' else 'own') if good else 'fail'
    else:
        f = internal['branch'] if final['legal'] else 'fail'
    out = tally()
    out.update(calls=1, E=int(internal['other_attempts'] > 0),
               other_attempts=internal['other_attempts'],
               other_feasible_calls=int(internal['other_feasible_attempts'] > 0),
               other_feasible_attempts=internal['other_feasible_attempts'],
               Kd=int(final['legal'] and final['K'] != k),
               R=int(f in ('second_K', 'second_all')),
               S=int(f in ('second_K', 'other_K_polish', 'second_all')))
    out['F_' + f] = 1
    return out


def add(dst, src):
    for k, v in src.items():
        if k.endswith('_min'):
            dst[k] = min(dst[k], v) if k in dst else v
        elif k.endswith('_max'):
            dst[k] = max(dst[k], v) if k in dst else v
        else:
            dst[k] = dst[k] + v if k in dst else v


def init_instrument(batch):
    global C1, S5, A, Q23, R, IC, ORIGINAL_START, ORIGINAL_SEARCH, CAPTURE
    C1, S5, A, Q23, R = setup(batch)
    import instrumented_c1 as IC
    C1.cuts_with_hook = IC.cuts_with_hook
    C1.finish_i1i2 = IC.finish_i1i2
    ORIGINAL_START, ORIGINAL_SEARCH = Q23.start, Q23.search
    CAPTURE = []
    if batch.startswith('D'):
        Q23.start = capture_start
        Q23.search = search_start_only


def clear_internal():
    IC.COUNTS.clear()
    IC.COUNTS.update(attempts=0, other_attempts=0, other_feasible_attempts=0, branch='unused')


def capture_start(data, row, a1, a2):
    clear_internal()
    sp = ORIGINAL_START(data, row, a1, a2)
    o = observation(sp['first'], sp['final'], row['Kstar'], sp['fallbacks'], IC.COUNTS)
    o['Kd_second'] = o['Kd']
    CAPTURE.append((o, sp, row))
    return sp


def static_work(batch, items, force_replay):
    sample = static_sample()
    table = {}
    for number, row, arm in items:
        cell = ('A/' if row['batch'] == 'A' else 'B/') + str(row['N']) if batch == 'S2' else str(row['N'])
        dst = table.setdefault(cell, {})
        start = arm['start']; first = start['first']; fb = start['fallback']
        internal = dict(other_attempts=0, other_feasible_attempts=0, branch='unused')
        checked = batch == 'S3' or 'source' not in first or token((number, row, arm)) in sample or force_replay
        same = True
        if checked:
            R.NS_SEED = read(PATHS[number] / 'config.json')['ns_seed']
            clear_internal()
            sp = S5.c1_start(static_data(row, number), row)
            internal = dict(IC.COUNTS)
            same = (sp['first']['repairs_tried'] == first['repairs_tried'] and
                    ('source' in sp['first']) == ('source' in first) and
                    sp['final']['legal'] == (fb is None and start['final']['legal']))
            add(dst, {'replay_checked': 1, 'replay_mismatch': int(not same)})
            if 'source' not in first:
                add(dst, {'C3_checked': 1, 'C3_mismatch': int(not same)})
            if token((number, row, arm)) in sample and batch != 'S3':
                c2 = internal['other_attempts'] == 0 and all(
                    sp['first'][key] == first[key] for key in ('attempt', 'source', 'repairs_tried'))
                add(dst, {'C2_checked': 1, 'C2_mismatch': int(not c2)})
            if batch == 'S3':
                # Archived fallback supplies the historical W1a outcome; no timed fallback replay.
                sm = sp['final'] if fb is None else start['final']
                add(dst, {'S3_legal_checked': 1, 'S3_legal_mismatch': int(sm['legal'] != start['final']['legal']),
                          'S3_K_checked': int(sm['legal'] and start['final']['legal']),
                          'S3_K_mismatch': int(sm['legal'] and start['final']['legal'] and sm['K'] != start['final']['K'])})
        fbs = [] if fb is None else [dict(fb, kind='W1a')]
        if same or batch == 'S3':
            used_first = sp['first'] if batch == 'S3' else first
            used_final = sp['final'] if batch == 'S3' and fb is None else start['final']
            obs = observation(used_first, used_final, row['Kstar'], fbs, internal)
            obs['replay_unmatched'] = int(not same)
        else:
            obs = tally(); obs.update(calls=1, replay_unmatched=1)
        obs['Kd_second'] = int(arm['final']['legal'] and arm['final']['K'] != row['Kstar'])
        obs['excluded_input'] = int(row['ruled_out'])
        add(dst, obs)
        if batch != 'S3':
            upper = start['cpu_s'] - (fb['cpu_s'] if fb is not None else 0)
            wall = dict(cpu_upper_min=upper, cpu_upper_max=upper,
                        end_cut=0, end_repair=0, end_attempts_inferred=0,
                        end_wall_confirmed=0, end_other=0, end_indistinguishable=0)
            if 'source' in first:
                wall['end_' + first['source']] = 1
            elif upper < 10 and same and internal['attempts'] == C1.alg1_a4.A4_ATTEMPTS[row['N']]:
                wall['end_attempts_inferred'] = 1
            else:
                wall['end_indistinguishable'] = 1
            add(dst, wall)
    return {batch: table}


def dynamic_metadata(batch):
    number = 50 if batch == 'D3' else 64
    p = PATHS[number]; cfg = read(p / 'config.json')
    manifest = read(p / 'traces_manifest_test.json')
    rows = {r['id']: r for r in manifest['rows']}
    raw = p / ('server_pull/all/raw/srv_formal' if number == 50 else 'server_pull/all/raw/srv_start')
    files = sorted(raw.glob('*/start_GL/start.json'))
    return number, cfg, manifest['namespace'], rows, files


def caps_of(cfg, n):
    # Q64/q41lib.py:64-66; Q50/q41lib.py:115-117.
    c = cfg['start']
    return dict(A1=c['A1'], A2=c['A2'], T=c['T_ref'][str(n)], m=c['m'])


def unit_parts(uid):
    tid, cons = uid.rsplit('-L', 1)
    l, tail = cons.split('U'); u, h = tail.split('H')
    return tid, int(l), int(u), int(h)


def deploy_counts(observations):
    out = tally()
    for o in observations:
        add(out, o)
    out.update(deployments=1, deploy_E=int(any(o['E'] for o in observations)),
               deploy_S=int(any(o['S'] for o in observations)),
               deploy_Kd=int(any(o['Kd'] for o in observations)),
               deploy_Kd_second=int(any(o['Kd_second'] for o in observations)))
    return out


def log_observation(block):
    first = block['first']; fbs = block['fallbacks']
    o = observation(first, block['start_final'], block['k'], fbs,
                    dict(other_attempts=0, other_feasible_attempts=0, branch='unused'))
    o['Kd_second'] = int(block['status'] == 'ok' and block['final']['K'] != block['k'])
    return o


def initial_read(batch, path, cfg, ns, row, tr, L, U, H, sample):
    import lifelib as LL
    j = read(path); uid = j['unit']; per = j['info']['per_block']
    multis = [b for b in per if b['k'] > 1]
    need = sample or bool(j['life']['redo']) or any('source' not in b['first'] for b in multis)
    checks = dict(units=1, C5_checked=0, C5_mismatch=0, redo_partition_checked=0,
                  redo_partition_mismatch=0, redo_log_mismatch=0)
    if need:
        # Q64/q64run.py:139-145; Q50/q50run.py:227-231; Q66/checks/claude_redo_replay.py:27-35.
        t = cfg['t_first']; a, xy = tr.adjacency(t), tr.positions[t]
        ell = LL.lifetimes(tr.positions, t, tr.r, a, cfg['horizon'])
        CAPTURE.clear()
        # Redo partition equality requires the original finite, deterministic second stage.
        Q23.search = ORIGINAL_SEARCH if j['life']['redo'] else search_start_only
        gs, hs, life, _ = LL.start_life(a, xy, ell, L, U, H, row['N'], uid, ns,
                                      caps_of(cfg, row['N']), cfg['horizon'])
        Q23.search = search_start_only
        captured = list(CAPTURE)
        ordinary = [(o, sp, r) for o, sp, r in captured if '-redo' not in r['id']]
        observations = []
        for b, (o, sp, r) in zip(multis, ordinary):
            if sample:
                equal = (sp['first']['repairs_tried'] == b['first']['repairs_tried'] and
                         ('source' in sp['first']) == ('source' in b['first']) and
                         [(f['kind'], f['legal']) for f in sp['fallbacks']] ==
                         [(f['kind'], f['legal']) for f in b['fallbacks']] and
                         sp['final']['legal'] == b['start_final']['legal'] and sp['final']['K'] == b['start_final']['K'])
                if 'source' in b['first']:
                    equal = equal and all(sp['first'][k] == b['first'][k] for k in ('source', 'attempt')) and o['E'] == 0
                checks['C5_checked'] += 1; checks['C5_mismatch'] += int(not equal)
            o['Kd_second'] = int(b['status'] == 'ok' and b['final']['K'] != b['k'])
            observations.append(o)
        observations.extend(o for o, sp, r in captured if '-redo' in r['id'])
        if j['life']['redo']:
            p = read(path.parent / 'partition.json')
            checks['redo_partition_checked'] = 1
            checks['redo_partition_mismatch'] = int(sorted(sorted(g) for g in gs) != sorted(p['groups']))
            checks['redo_log_mismatch'] = int([{k: r[k] for k in ('status', 'k', 'T_b')} for r in life['redo']] !=
                                             [{k: r[k] for k in ('status', 'k', 'T_b')} for r in j['life']['redo']])
    else:
        observations = [log_observation(b) for b in multis]
    out = deploy_counts(observations); add(out, checks)
    out['redo_calls'] = sum(r['k'] > 1 for r in j['life']['redo'])
    return out


def dynamic_work(batch, files, sampled):
    import r0
    import traces
    number, cfg, ns, rows, allfiles = dynamic_metadata(batch)
    choices = set(random.Random('bhcm-q67-sample').sample([p.parent.parent.name for p in allfiles], 20))
    result = {batch: {}} if batch != 'D2' else {'D2_' + m: {} for m in METHODS}
    if batch == 'D2': result['D2_union'] = {}
    if batch == 'D3': result.update(D3_initial={}, D3_TR={}, D3_other_restart={})
    raw = PATHS[number] / ('server_pull/all/raw/srv_formal' if number == 50 else 'server_pull/all/raw/srv_test')
    for path in files:
        uid = path.parent.parent.name
        tid, L, U, H = unit_parts(uid); row = rows[tid]
        cell = f"{row['mobility']}/{row['N']}"
        tr = traces.Trace(PATHS[number] / 'server_pull/all/traces/test' / Path(row['path']).name)
        if batch in ('D1', 'D3'):
            o = initial_read(batch, path, cfg, ns, row, tr, L, U, H, uid in choices or sampled)
            add(result[batch].setdefault(cell, {}), o)
            if batch == 'D3': add(result['D3_initial'].setdefault(cell, {}), o)
        if batch == 'D1': continue
        by_t = collections.defaultdict(list)
        methods = METHODS if batch == 'D2' else ('TR', 'TR_repeat')
        for method in methods:
            directory = method + 'W_r1' if method != 'TR_repeat' else 'TRW_r2'
            for c in read(raw / uid / directory / 'calls.json.gz'):
                if 'restart' in c: by_t[c['t_launch']].append((method, c['restart']))
        logs = {r['t']: r for r in read(raw / uid / 'TRrsW_r1/restart_log.json.gz')} if batch == 'D2' else {}
        unit_tables = {}
        for m in (METHODS if batch == 'D2' else ('TR',)):
            z = tally()
            z.update(deployments=0, deploy_E=0, deploy_S=0, deploy_Kd=0, deploy_Kd_second=0,
                     C4_checked=0, C4_status_mismatch=0, C4_uncovered_mismatch=0, restart_K_mismatch=0)
            if m == 'TRrs': z.update(restart_log_checked=0, restart_log_status_mismatch=0)
            if batch == 'D3':
                z.update(repeat_C4_checked=0, repeat_C4_status_mismatch=0,
                         repeat_C4_uncovered_mismatch=0, repeat_restart_K_mismatch=0)
            unit_tables['D2_' + m if batch == 'D2' else 'D3_TR'] = z
        for t, entries in sorted(by_t.items()):
            CAPTURE.clear()
            # Q64/q64run.py:218-224, Q50/q50run.py:313-314. T affects only the skipped search.
            out = r0.start(tr.adjacency(t), tr.positions[t], L, U, H, row['N'], f'{uid}-t{t}', ns, caps_of(cfg, row['N']))
            obs = deploy_counts([o for o, sp, r in CAPTURE])
            status = out['info']['status']; uncovered = row['N'] - sum(len(g) for g, h in out['groups'])
            if batch == 'D2': add(result['D2_union'].setdefault(cell, {}), obs)
            for method, archive in entries:
                key = 'D2_' + method if batch == 'D2' else 'D3_TR'
                dst = unit_tables[key]
                repeat = method == 'TR_repeat'
                if not repeat: add(dst, obs)
                pre = 'repeat_' if repeat else ''
                add(dst, {pre + 'C4_checked': 1,
                          pre + 'C4_status_mismatch': int(status != archive['status']),
                          pre + 'C4_uncovered_mismatch': int(uncovered != archive['uncovered']),
                          pre + 'restart_K_mismatch': int(len(out['groups']) != archive['K'])})
                if method == 'TRrs':
                    add(dst, {'restart_log_checked': 1, 'restart_log_status_mismatch': int(status != logs[t]['status'])})
        for key, counts in unit_tables.items():
            add(result[key].setdefault(cell, {}), counts)
            if batch == 'D3': add(result['D3'].setdefault(cell, {}), counts)
        if batch == 'D3':
            # Plan 4 explicitly requests counts (only) of the other archived methods.
            for f in (raw / uid).glob('*/calls.json.gz'):
                m = f.parent.name
                if m in ('TRW_r1', 'TRW_r2'): continue
                n = sum('restart' in c for c in read(f))
                add(result['D3_other_restart'].setdefault(cell, {}), {m: n})
    return result


def worker(batch, shard, shards, sample, output):
    t0 = time.perf_counter(); init_instrument(batch)
    items = static_items(batch) if batch.startswith('S') else dynamic_metadata(batch)[4]
    total = len(items)
    if sample:
        if batch.startswith('S'):
            items = random.Random('bhcm-q67-timing').sample(items, 3)
        else:
            rows = dynamic_metadata(batch)[3]
            items = [min((p for p in items if rows[unit_parts(p.parent.parent.name)[0]]['N'] == n),
                         key=lambda p: hashlib.sha256(('bhcm-q67-timing' + p.parent.parent.name).encode()).digest())
                     for n in (100, 200, 400)]
    else:
        items = items[shard::shards]
    tables = static_work(batch, items, sample) if batch.startswith('S') else dynamic_work(batch, items, sample)
    dump(output, dict(tables=tables, timing=dict(wall_s=time.perf_counter() - t0, items=len(items), population=total)))


def merge_tables(parts):
    out = {}
    for part in parts:
        for table, cells in part['tables'].items():
            for cell, counts in cells.items():
                add(out.setdefault(table, {}).setdefault(cell, {}), counts)
    for cells in out.values():
        total = {}
        for counts in cells.values(): add(total, counts)
        cells['total'] = total
    return out


def checks(tables):
    s1, s2, s3 = [tables[s]['total'] for s in ('S1', 'S2', 'S3')]
    c1 = s1['calls'] == 1125 and s2['calls'] == 180 and s3['calls'] == 1200
    c1 = c1 and s1['excluded_input'] == 0 and tables['D1']['total']['units'] == 522
    c1 = c1 and tables['D3_initial']['total']['units'] == 1044
    want = dict(TRrs=85, TR=104, Rf64=151564, Rp10=15108, Rp30=4695)
    c1 = c1 and all(tables['D2_' + m]['total']['deployments'] == n for m, n in want.items())
    ss = [s1, s2, s3]
    c2n = sum(s[k] for s in (s1, s2) for k in ('C2_checked',) if k in s)
    c2e = sum(s[k] for s in (s1, s2) for k in ('C2_mismatch',) if k in s)
    c3n = sum(s['replay_checked'] for s in ss); c3e = sum(s['replay_mismatch'] for s in ss)
    ds = [tables['D2_' + m]['total'] for m in METHODS] + [tables['D3_TR']['total']]
    c4n = sum(s['C4_checked'] for s in ds) + tables['D3_TR']['total']['repeat_C4_checked']
    c4e = sum(s['C4_status_mismatch'] + s['C4_uncovered_mismatch'] for s in ds)
    c4e += tables['D3_TR']['total']['repeat_C4_status_mismatch'] + tables['D3_TR']['total']['repeat_C4_uncovered_mismatch']
    for label in ('D1', 'D3_initial'):
        c4e += tables[label]['total']['redo_partition_mismatch'] + tables[label]['total']['redo_log_mismatch']
    c4e += tables['D2_TRrs']['total']['restart_log_status_mismatch']
    d1 = tables['D1']['total']
    return dict(C1=dict(passed=c1), C2=dict(passed=c2n == 20 and c2e == 0, checked=c2n, mismatch=c2e),
                C3=dict(passed=c3e == 0, checked=c3n, mismatch=c3e),
                C4=dict(passed=c4e == 0, checked=c4n, mismatch=c4e),
                C5=dict(passed=d1['C5_mismatch'] == 0, checked=d1['C5_checked'], mismatch=d1['C5_mismatch']))


def launch_all(script, tasks, concurrency):
    running = []; completed = []
    while tasks or running:
        while tasks and len(running) < concurrency:
            args, output = tasks.pop(0)
            p = subprocess.Popen([sys.executable, '-I', '-B', '-X', 'utf8', str(script), *args],
                                 cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8')
            running.append((p, output))
        time.sleep(1)
        for p, output in list(running):
            if p.poll() is not None:
                stdout, stderr = p.communicate()
                if p.returncode:
                    raise RuntimeError(stderr)
                completed.append(read(output)); output.unlink(); running.remove((p, output))
                print('completed_shards', len(completed), 'active_processes', len(running), flush=True)
    return completed


def main():
    mode = sys.argv[1]
    if mode == 'worker':
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), False, Path(sys.argv[5])); return
    if mode == 'sample':
        worker(sys.argv[2], 0, 1, True, Path(sys.argv[3])); return
    import psutil
    physical = psutil.cpu_count(logical=False)
    t0 = time.perf_counter()
    if mode == 'benchmark':
        tasks = []
        for b in ('S1', 'S2', 'S3', 'D1', 'D2', 'D3'):
            p = HERE / 'summary' / ('timing_' + b + '.json')
            tasks.append((['sample', b, str(p)], p))
        parts = launch_all(Path(__file__), tasks, 1)
        timing = {b: p['timing'] for b, p in zip(('S1', 'S2', 'S3', 'D1', 'D2', 'D3'), parts)}
        for t in timing.values(): t['serial_estimate_s'] = t['wall_s'] / t['items'] * t['population']
        estimate = sum(t['serial_estimate_s'] for t in timing.values())
        dump(HERE / 'summary/timing.json', dict(batches=timing, serial_estimate_s=estimate,
                                               physical_cores=physical, processes=physical - 2 if estimate > 1800 else 1,
                                               measured_wall_s=time.perf_counter() - t0))
        print(json.dumps(timing), flush=True)
        return
    timing = read(HERE / 'summary/timing.json'); n = timing['processes']
    tasks = []
    for b in ('S1', 'S2', 'S3', 'D1', 'D2', 'D3'):
        shards = n if b.startswith('D') or b == 'S3' else 1
        for i in range(shards):
            p = HERE / 'summary' / f'aggregate_{b}_{i}.json'
            tasks.append((['worker', b, str(i), str(shards), str(p)], p))
    parts = launch_all(Path(__file__), tasks, n)
    tables = merge_tables(parts)
    dump(HERE / 'summary/q67.json', dict(tables=tables, checks=checks(tables),
         timing=dict(benchmark=timing, reader_wall_s=time.perf_counter() - t0,
                     worker_wall_sum_s=sum(p['timing']['wall_s'] for p in parts), processes=n)))
    print(json.dumps(checks(tables)), flush=True)


if __name__ == '__main__':
    main()
