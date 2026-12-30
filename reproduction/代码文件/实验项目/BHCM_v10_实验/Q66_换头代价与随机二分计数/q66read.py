"""Q66: Q64 archived computations only; only motion/size aggregates leave memory."""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import gzip
import hashlib
import json
import subprocess
import sys
import time
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
Q64 = ROOT / 'Q64_新测试批_补充对比'
# Same insertion order as Q64/q64run.py:8-9, using Q64 as the library directory.
sys.path.insert(0, str(Q64))
sys.path.insert(0, str(ROOT))
import r0
import traces
from q41lib import CONFIG, NAMESPACE, start_caps

RAW = Q64 / 'server_pull/all/raw/srv_test'
START = Q64 / 'server_pull/all/raw/srv_start'
TRACE = Q64 / 'server_pull/all/traces/test'
Q65 = ROOT / 'Q65_TRrs测试批离线读数/summary/q65.json'
ARMS = ('TRrs', 'Rf64', 'Rp10', 'Rp30', 'LRc')
ALL_ARMS = ('TRrs', 'TR', 'R0', 'Rf64', 'Rp10', 'Rp30', 'LRc',
            'O1', 'O2', 'O3', 'V', 'O1s', 'O2s', 'O3s', 'Vs')
MODES = ('migration_only', 'all_members', 'head_only')
SIZES = (100, 200, 400)
COSTS = (0, 0.05, 0.1, 0.2, 0.4, 1)
BOOT_NS = 'bhcm-q65-boot-20261109'
COUNT_KEYS = ('deployments', 'blocks', 'stage1_blocks', 'k1_blocks', 'w1a_blocks',
              'w1c_blocks', 'w1c_legal_blocks', 'all_failed_blocks', 'w1c_deployments')
# Five arm rows: A(%), three migration fractions, head changes / 299.
# Three B count rows: initial, rebuild, independent-check subset. Last two: C3/C4 counts.
WIDTH = 5 * 5 + 3 * len(COUNT_KEYS) + 2


def jload(path):
    return json.loads(Path(path).read_bytes())


def gzload(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def save(path, obj):
    (HERE / path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def migrants(prev_cid, cid):
    # Verbatim function body from Q65/q65read.py:43-58.
    a, b = prev_cid, cid
    both = (a >= 0) & (b >= 0)
    changed = (a < 0) & (b >= 0)
    if both.any():
        na, nb = int(a.max()) + 1, int(b.max()) + 1
        ov = np.zeros((na, nb), np.int32)
        np.add.at(ov, (a[both], b[both]), 1)
        r, c = linear_sum_assignment(-ov)
        keep = ov[r, c] > 0
        r, c = r[keep], c[keep]
        match = np.full(nb, -1)
        match[c] = r
        changed[both] = match[b[both]] != a[both]
    return changed


def head_effects(prev_cid, prev_head, cid, head):
    # Matching is Q64/metrics.py:55-67, including zero-overlap exclusion.
    a, b = prev_cid, cid
    both = (a >= 0) & (b >= 0)
    all_members, head_only = np.zeros(len(b), bool), np.zeros(len(b), bool)
    count = 0
    if both.any():
        ov = np.zeros((int(a.max()) + 1, int(b.max()) + 1), np.int32)
        np.add.at(ov, (a[both], b[both]), 1)
        r, c = linear_sum_assignment(-ov)
        keep = ov[r, c] > 0
        for i, j in zip(r[keep], c[keep]):
            old = prev_head[np.flatnonzero(a == i)[0]]
            new = head[np.flatnonzero(b == j)[0]]
            if old != new:
                all_members[b == j] = True
                head_only[new] = True
                count += 1
    return all_members, head_only, count


def read_a(uid):
    values = np.zeros((len(ARMS), 5))
    for i, arm in enumerate(ARMS):
        d = RAW / uid / (arm + 'W_r1')
        r = jload(d / 'result.json')
        with np.load(d / 'archive.npz') as z:
            cid, head = z['cid'], z['head']
            served = np.unpackbits(z['served'], axis=1, count=r['N']).astype(bool)
        totals = np.zeros(3, np.int64)
        head_count = 0
        for t in range(2, 301):
            moved = migrants(cid[t - 1], cid[t])
            all_members, head_only, hc = head_effects(cid[t - 1], head[t - 1], cid[t], head[t])
            totals += [np.count_nonzero(served[t] & moved),
                       np.count_nonzero(served[t] & (moved | all_members)),
                       np.count_nonzero(served[t] & (moved | head_only))]
            head_count += hc
        tick_count = sum(x['head_changes'] for x in gzload(d / 'ticks.json.gz')['rows'] if x['t'] >= 2)
        assert head_count == tick_count, 'C3 mismatch'
        assert abs(head_count / 299 - r['summary']['head_changes_per_tick']) <= 1e-12, 'C3 summary mismatch'
        values[i] = [100 * r['summary']['A_node'], *(totals / (300 * r['N'])), head_count / 299]
    return values


def stage_counts(info):
    # Q64/r0.py:66-98: per_block contains eligible blocks; k=1 bypasses Stage 1.
    out = np.zeros(len(COUNT_KEYS), np.int64)
    out[0] = 1
    if info['status'] == 'no_block':
        return out
    out[1] = len(info['per_block'])
    for block in info['per_block']:
        if block['k'] == 1:
            out[3] += 1
        else:
            out[2] += 1
            # Q64/b3ep/q23run.py:91-104 records each reached fallback, even failure.
            for fb in block['fallbacks']:
                if fb['kind'] == 'W1a':
                    out[4] += 1
                if fb['kind'] == 'W1c':
                    out[5] += 1
                    out[6] += int(fb['legal'])
            out[7] += int(block['status'] == 'start_failed')
    out[8] = int(out[5] > 0)
    return out


def replay(uid, meta, tr, call, expected):
    t = call['t_launch']
    n, l, u, h = (meta[k] for k in ('N', 'L', 'U', 'H'))
    # Exact graph/positions: multisite_q47w.py:386-387,501; call: q64run.py:219-223.
    out = r0.start(tr.adjacency(t), tr.positions[t], l, u, h, n, f'{uid}-t{t}',
                   NAMESPACE, dict(start_caps(n), T=CONFIG['arms']['TRrs']['T'][str(n)]))
    info = out['info']
    actual = dict(t=t, status=info['status'], blocks=[
        dict(T_b=x['T_b'], tree_calls=x['search']['tree_calls'], stop=x['search']['stop'])
        for x in ([] if info['status'] == 'no_block' else info['per_block'])
        if x['k'] > 1 and x['status'] == 'ok'])
    assert actual == expected, 'C4 mismatch'
    return stage_counts(info)


def catalog():
    plan = jload(RAW / 'plan.json')
    units = sorted({x['unit'] for x in plan['tasks']})
    records, n_runs, voids, incomplete = [], 0, 0, 0
    for uid in units:
        for arm in ALL_ARMS:
            r = jload(RAW / uid / (arm + 'W_r1/result.json'))
            n_runs += 1
            voids += int(r['void']['void'])
            incomplete += int(r['t_last'] != 300)
        meta = jload(RAW / uid / 'TRrsW_r1/result.json')
        calls = [x for x in gzload(RAW / uid / 'TRrsW_r1/calls.json.gz') if x['kind'] == 'rebuild']
        records.append(dict(uid=uid, motion=meta['mobility'], N=meta['N'], trace=meta['trace'], calls=calls))
    starts = {p.parent.parent.name for p in START.glob('*/start_GL/start.json')}
    assert n_runs == len(plan['tasks']) == 7830 and voids == incomplete == 0, 'C1 runs'
    assert len(starts) == len(units) == 522 and starts == set(units), 'C1 starts'
    assert {(x['unit'], x['run'], x['rep']) for x in plan['tasks']} == {(u, a + 'W', 1) for u in units for a in ALL_ARMS}, 'C1 plan'
    launch = jload(RAW / 'launch_summary.json')
    assert launch['runs_done'] == launch['total'] == 7830 and launch['exit_code'] == 0, 'C1 launch'
    assert not any(launch[k] for k in ('voids', 'missing', 'failures', 'unjudged', 'stopped', 'start_gate')), 'C1 launch flags'
    # First 20 calls in sorted unit/call order. Identities stay in memory.
    remaining = 20
    for r in records:
        r['sample_times'] = [x['t_launch'] for x in r['calls'][:remaining]]
        remaining -= len(r['sample_times'])
    assert remaining == 0, 'C5 replay sample count'
    return records, dict(passed=True, runs=n_runs, starts=len(starts), voids=voids, incomplete=incomplete)


def read_unit(uid, sample_times):
    a = read_a(uid)
    initial = stage_counts(jload(START / uid / 'start_GL/start.json')['info'])
    d = RAW / uid / 'TRrsW_r1'
    meta = jload(d / 'result.json')
    calls = [x for x in gzload(d / 'calls.json.gz') if x['kind'] == 'rebuild']
    logs = gzload(d / 'restart_log.json.gz')
    assert len(calls) == len(logs), 'C4 length'
    rebuilt = np.zeros(len(COUNT_KEYS), np.int64)
    sample = np.zeros(len(COUNT_KEYS), np.int64)
    if calls:
        tr = traces.Trace(TRACE / (meta['trace'] + '.npz'))
        for call, expected in zip(calls, logs):
            counts = replay(uid, meta, tr, call, expected)
            rebuilt += counts
            if call['t_launch'] in sample_times:
                sample += counts
    return np.concatenate((a.ravel(), initial, rebuilt, sample, [len(ARMS), len(calls)]))


def benchmark(records):
    timing = {}
    for n in SIZES:
        r = next(r for r in records if r['motion'] == 'M2' and r['N'] == n and r['calls'])
        uid = r['uid']
        begin = time.perf_counter()
        read_a(uid)
        stage_counts(jload(START / uid / 'start_GL/start.json')['info'])
        read_s = time.perf_counter() - begin
        d = RAW / uid / 'TRrsW_r1'
        meta = jload(d / 'result.json')
        tr = traces.Trace(TRACE / (meta['trace'] + '.npz'))
        begin = time.perf_counter()
        replay(uid, meta, tr, r['calls'][0], gzload(d / 'restart_log.json.gz')[0])
        replay_s = time.perf_counter() - begin
        timing[str(n)] = dict(sample_units=1, sample_replays=1, read_s=read_s, replay_s=replay_s)
        print(json.dumps(dict(phase='timing', motion='M2', N=n, **timing[str(n)])), flush=True)
    estimate = sum(timing[str(r['N'])]['read_s'] + len(r['calls']) * timing[str(r['N'])]['replay_s'] for r in records)
    out = dict(by_motion_size={'M2': timing}, extrapolated_serial_s=estimate, parallel=estimate > 1800)
    save('checks/timing.json', out)
    print(json.dumps(dict(phase='timing_complete', extrapolated_serial_s=estimate, parallel=estimate > 1800)), flush=True)
    return out


# Q65/q65read.py:204-236, verbatim except the record field accesses are supplied by callers.
def trace_values(records, motion, value):
    grouped = {}
    for r in records:
        if r['motion'] == motion:
            grouped.setdefault((r['N'], r['trace']), []).append(value(r))
    return {n: np.asarray([np.mean(v) for (size, tid), v in sorted(grouped.items()) if size == n]) for n in SIZES}


def points(values):
    out = {str(n): float(values[n].mean()) for n in SIZES}
    out['ew'] = float(np.mean(list(out.values())))
    return out


def draws(values, indices):
    out = {str(n): values[n][indices[n]].mean(axis=1) for n in SIZES}
    out['ew'] = sum(out.values()) / 3
    return out


def interval_panel(p, d, difference=False):
    out = {}
    for level in ('100', '200', '400', 'ew'):
        lo, hi = np.quantile(d[level], [0.025, 0.975])
        cell = dict(estimate=p[level], lo=float(lo), hi=float(hi))
        if difference:
            cell['statement'] = '高于' if lo > 0 else '低于' if hi < 0 else '分不出'
        out[level] = cell
    return out


def subtract(a, b):
    return {level: a[level] - b[level] for level in a}


def crossing(at, ax, mt, mx, dat, dax, dmt, dmx):
    advantage, slope = (at - ax) / 100, mx - mt
    den = dmx - dmt
    out = dict(denominator_nonpositive_fraction=float(np.mean(den <= 0)))
    if advantage >= 0 and slope >= 0:
        return dict(out, statement='任何 c ≥ 0 都不低于')
    if advantage < 0 and slope <= 0:
        return dict(out, statement='任何 c ≥ 0 都低于')
    # Q66 §2A corrected formula. Equal A with negative slope has boundary c*=0.
    samples = ((dax - dat) / 100) / den
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return dict(out, estimate=-advantage / slope, lo=float(lo), hi=float(hi),
                statement='c > c* 时 TRrs 更高' if slope > 0 else 'c > c* 时 TRrs 更低')


def aggregate_a(records):
    out = {mode: dict(m_h={}, levels={}, differences={}, break_even={}) for mode in MODES}
    head_counts = {}
    for motion in ('M1', 'M2'):
        # Verbatim Q65/q65read.py:244-247, seed namespace and labels unchanged.
        indices = {}
        for n, count in ((100, 30), (200, 30), (400, 27)):
            seed = int.from_bytes(hashlib.sha256(json.dumps([BOOT_NS, f'{motion}-N{n}']).encode()).digest()[:8], 'big')
            indices[n] = np.random.default_rng(seed).integers(0, count, (10000, count))
        pa, da = {}, {}
        for i, arm in enumerate(ARMS):
            x = trace_values(records, motion, lambda r: r['values'][i * 5])
            pa[arm], da[arm] = points(x), draws(x, indices)
            head_counts.setdefault(arm, {})[motion] = points(trace_values(records, motion, lambda r: r['values'][i * 5 + 4]))
        for mi, mode in enumerate(MODES):
            panel = out[mode]
            pm, dm = {}, {}
            for i, arm in enumerate(ARMS):
                x = trace_values(records, motion, lambda r: r['values'][i * 5 + 1 + mi])
                pm[arm], dm[arm] = points(x), draws(x, indices)
                panel['m_h'].setdefault(arm, {})[motion] = interval_panel(pm[arm], dm[arm])
            # Q65/q65read.py:291-299: preserve arithmetic order (percentage units).
            for cost in COSTS:
                pc, dc = {}, {}
                for arm in ARMS:
                    pc[arm] = {s: pa[arm][s] - 100 * cost * pm[arm][s] for s in pa[arm]}
                    dc[arm] = {s: da[arm][s] - 100 * cost * dm[arm][s] for s in da[arm]}
                    panel['levels'].setdefault(arm, {}).setdefault(str(cost), {})[motion] = interval_panel(pc[arm], dc[arm])
                for arm in ARMS[1:]:
                    panel['differences'].setdefault('TRrs-' + arm, {}).setdefault(str(cost), {})[motion] = interval_panel(
                        subtract(pc['TRrs'], pc[arm]), subtract(dc['TRrs'], dc[arm]), True)
            for arm in ('Rf64', 'Rp10'):
                panel['break_even'].setdefault('TRrs-' + arm, {})[motion] = {
                    s: crossing(pa['TRrs'][s], pa[arm][s], pm['TRrs'][s], pm[arm][s],
                                da['TRrs'][s], da[arm][s], dm['TRrs'][s], dm[arm][s]) for s in pa[arm]}
    out['head_changes_per_tick'] = head_counts
    return out


def count_dict(values):
    return {k: int(v) for k, v in zip(COUNT_KEYS, values)}


def aggregate_b(records):
    out, sample = {}, {}
    for motion in ('M1', 'M2'):
        out[motion], sample[motion] = {}, {}
        for level in ('100', '200', '400', 'total'):
            selected = [r for r in records if r['motion'] == motion and (level == 'total' or r['N'] == int(level))]
            counts = sum((r['values'][25:52].reshape(3, 9) for r in selected))
            initial, rebuilt, checked = counts
            total = initial + rebuilt
            out[motion][level] = dict(initial=count_dict(initial), rebuild=count_dict(rebuilt), total=count_dict(total),
                                     w1c_block_fraction=float(total[5] / total[1]),
                                     w1c_deployment_fraction=float(total[8] / total[0]))
            sample[motion][level] = count_dict(checked)
    return out, sample


def reference_checks(out, previous):
    errors, labels = [], 0
    baseline = out['A']['migration_only']
    for motion in ('M1', 'M2'):
        for size in ('100', '200', '400', 'ew'):
            pairs = [(baseline['m_h'][a][motion][size], previous['B']['m_s'][a][motion][size]) for a in ARMS]
            for c in COSTS:
                pairs += [(baseline['levels'][a][str(c)][motion][size], previous['B']['levels'][a][str(c)][motion][size]) for a in ARMS]
                pairs += [(baseline['differences']['TRrs-' + a][str(c)][motion][size], previous['B']['differences']['TRrs-' + a][str(c)][motion][size]) for a in ARMS[1:]]
            for a, b in pairs:
                errors.extend(abs(a[k] - b[k]) for k in ('estimate', 'lo', 'hi'))
            for c in COSTS:
                for a in ARMS[1:]:
                    assert baseline['differences']['TRrs-' + a][str(c)][motion][size]['statement'] == previous['B']['differences']['TRrs-' + a][str(c)][motion][size]['statement'], 'C2 statement'
                    labels += 1
    for a in ARMS[1:]:
        x = baseline['differences']['TRrs-' + a]['0']['M2']['400']
        y = out['C']['differences']['TRrs-' + a]
        errors.extend(abs(x[k] - y[k]) for k in ('estimate', 'lo', 'hi'))
        assert x['statement'] == y['statement'], 'C section statement'
    assert max(errors) <= 1e-12, 'C2 mismatch'
    return dict(passed=True, numeric_count=len(errors), statement_count=labels + 4, max_abs_error=max(errors))


def run():
    begin = time.perf_counter()
    records, c1 = catalog()
    print(json.dumps(dict(phase='C1', **c1)), flush=True)
    benchmark_start = time.perf_counter()
    timing = benchmark(records)
    timing['benchmark_wall_s'] = time.perf_counter() - benchmark_start
    read_start = time.perf_counter()
    if timing['parallel']:
        # Each unit gets its own subprocess. Numeric unit results use RAM only, never stdout/files.
        shm = SharedMemory(create=True, size=len(records) * WIDTH * 8)
        matrix = np.ndarray((len(records), WIDTH), dtype=np.float64, buffer=shm.buf)
        active, next_index, completed = [], 0, 0
        workers = min(6, os.cpu_count())
        while completed < len(records):
            while next_index < len(records) and len(active) < workers:
                r = records[next_index]
                args = [sys.executable, '-I', '-B', '-X', 'utf8', str(HERE / 'q66read.py'), 'unit',
                        str(next_index), shm.name, r['uid'], json.dumps(r['sample_times'])]
                active.append((next_index, subprocess.Popen(args, cwd=ROOT)))
                next_index += 1
            for index, process in active[:]:
                status = process.poll()
                if status is not None:
                    assert status == 0, 'unit subprocess failed'
                    records[index]['values'] = matrix[index].copy()
                    active.remove((index, process))
                    completed += 1
                    if completed % 30 == 0:
                        print(json.dumps(dict(phase='read', completed_units=completed, total_units=len(records))), flush=True)
            time.sleep(0.1)
        del matrix
        shm.close()
        shm.unlink()
        timing['workers'] = workers
    else:
        for i, r in enumerate(records):
            r['values'] = read_unit(r['uid'], r['sample_times'])
            if (i + 1) % 30 == 0:
                print(json.dumps(dict(phase='read', completed_units=i + 1, total_units=len(records))), flush=True)
        timing['workers'] = 1
    timing['full_read_wall_s'] = time.perf_counter() - read_start
    a = aggregate_a(records)
    b, sample = aggregate_b(records)
    previous = jload(Q65)
    c = dict(levels={arm: previous['A2']['levels'][arm]['M2']['400'] for arm in ALL_ARMS},
             differences={'TRrs-' + arm: previous['A2']['differences']['TRrs-' + arm]['M2']['400'] for arm in ALL_ARMS[1:]})
    out = dict(A=a, B=b, C=c, independent_replay_sample=sample,
               units=dict(A_levels='percent', differences='percentage points', m_h='fraction', break_even='seconds'),
               definitions=dict(blocks='len(info.per_block): eligible deployment blocks, including k=1; excludes below_L/lemma1 blocks',
                                stage1_blocks='per_block with k>1; k=1 bypasses Stage 1',
                                all_failed_blocks='Stage 1 start_failed (spectral, W1a and W1c all failed)',
                                bootstrap='Q65 namespace and labels, 10000 paired trajectory draws within each size',
                                break_even='(A_X - A_TRrs) / (m_X - m_TRrs)',
                                head_change_tick_denominator=299, migration_tick_denominator=300),
               checks=dict(C1=c1, C3=dict(passed=True, runs=int(sum(r['values'][-2] for r in records)), max_abs_error=0),
                           C4=dict(passed=True, replays=int(sum(r['values'][-1] for r in records)), max_abs_error=0)))
    out['checks']['C2'] = reference_checks(out, previous)
    timing['total_readout_wall_s'] = time.perf_counter() - begin
    out['timing'] = timing
    out['sources'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (Q64 / 'config.json', Q64 / 'traces_manifest_test.json', RAW / 'plan.json', Q65)}
    save('summary/q66.json', out)
    save('checks/read_checks.json', out['checks'])
    print(json.dumps(dict(phase='complete', checks=out['checks'], timing=timing), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        index, name, uid, sample_times = sys.argv[2:]
        shm = SharedMemory(name=name)
        data = np.ndarray((522, WIDTH), dtype=np.float64, buffer=shm.buf)
        data[int(index)] = read_unit(uid, json.loads(sample_times))
        del data
        shm.close()
    else:
        run()
