"""Q65: offline readout of Q64 only; all persisted output is motion/size aggregate."""
import csv
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
Q64 = ROOT / 'Q64_新测试批_补充对比'
RAW = Q64 / 'server_pull/all/raw/srv_test'
ARMS = ('TRrs', 'TR', 'R0', 'Rf64', 'Rp10', 'Rp30', 'LRc',
        'O1', 'O2', 'O3', 'V', 'O1s', 'O2s', 'O3s', 'Vs')
B_ARMS = ('TRrs', 'TR', 'Rf64', 'Rp10', 'Rp30', 'LRc')
RIVALS = ('O1', 'O2', 'O3', 'V', 'O1s', 'O2s', 'O3s', 'Vs', 'LRc')
SIZES = (100, 200, 400)
COSTS = (0, 0.05, 0.1, 0.2, 0.4, 1)
BOOT_NS = 'bhcm-q65-boot-20261109'


def jload(path):
    return json.loads(Path(path).read_bytes())


def calls_at(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    (HERE / path).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                      allow_nan=False) + '\n', encoding='utf-8')


def migrants(prev_cid, cid):
    # Text copy: Q59_迁移代价曲线/q59read.py:27-37.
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


def adjacency_from(xy, bad_upper_bool, r, iu):
    # Text copy: Q64_新测试批_补充对比/traces.py:382-386.
    N = len(xy)
    dist = np.sum((xy[:, None] - xy[None]) ** 2, axis=-1)
    bad = np.zeros((N, N), bool)
    bad[iu] = bad_upper_bool
    bad |= bad.T
    a = (dist <= r * r) & ~bad
    np.fill_diagonal(a, False)
    return a


def hop_counts(a, cid, head):
    """Member-weighted shortest hops, excluding heads and unreachable members."""
    distance_sum = reached = members = 0
    for k in np.unique(cid[cid >= 0]):
        nodes = np.flatnonzero(cid == k)
        h = int(head[nodes[0]])
        members += len(nodes) - 1
        seen = {h}
        frontier = {h}
        depth = 0
        while frontier:
            depth += 1
            nxt = set()
            for u in frontier:
                nxt.update(nodes[a[u, nodes]].tolist())
            nxt -= seen
            reached += len(nxt)
            distance_sum += depth * len(nxt)
            seen.update(nxt)
            frontier = nxt
    return distance_sum, reached, members - reached, members


def drift(archives, row, L, U):
    path = Q64 / 'server_pull/all/traces/test' / Path(row['path']).name
    # Trace loading and bad-bit unpacking: Q64 traces.py:462-472.
    assert sha(path) == row['sha256']
    with np.load(path) as z:
        positions, radius, bad_bits = z['positions'], float(z['radius']), z['bad_bits']
    iu = np.triu_indices(row['N'], 1)
    hop_rows = {arm: [] for arm in ('TRrs', 'TR')}
    for t in (*range(1, 31), *range(271, 301)):
        bad = np.unpackbits(bad_bits[t], count=len(iu[0])).astype(bool)
        a = adjacency_from(positions[t], bad, radius, iu)
        for arm in hop_rows:
            cid, head = archives[arm]
            s, r, u, m = hop_counts(a, cid[t], head[t])
            # An empty mean is mathematically undefined, not a zero-hop observation.
            hop_rows[arm].append((s / r if r else np.nan, u, m))
    out = {}
    for arm in hop_rows:
        out[arm] = {}
        hops = np.asarray(hop_rows[arm])
        cid, _ = archives[arm]
        size_rows = []
        for t in range(1, 301):
            _, counts = np.unique(cid[t][cid[t] >= 0], return_counts=True)
            size_rows.append((np.mean((counts - L) / (U - L)) if len(counts) else np.nan,
                              np.count_nonzero(counts < L), np.count_nonzero(counts > U), len(counts)))
        size_rows = np.asarray(size_rows)
        for name, start, end in (('early', 0, 30), ('late', 270, 300), ('all', 0, 300)):
            x = size_rows[start:end]
            out[arm][name + '_size_position'] = float(x[:, 0].mean())
            out[arm][name + '_undefined_size_ticks_per_run'] = int(np.isnan(x[:, 0]).sum())
            out[arm][name + '_below_L_fraction'] = float(x[:, 1].sum() / x[:, 3].sum()) if x[:, 3].sum() else np.nan
            out[arm][name + '_above_U_fraction'] = float(x[:, 2].sum() / x[:, 3].sum()) if x[:, 3].sum() else np.nan
        for name, x in (('early', hops[:30]), ('late', hops[30:])):
            out[arm][name + '_mean_hops'] = float(x[:, 0].mean())
            out[arm][name + '_undefined_hop_ticks_per_run'] = int(np.isnan(x[:, 0]).sum())
            out[arm][name + '_unreachable_member_fraction'] = float(x[:, 1].sum() / x[:, 2].sum()) if x[:, 2].sum() else np.nan
    return out


def read_unit(uid, row):
    levels = {}
    migration = {}
    archives = {}
    c4_cells = 0
    for arm in ARMS:
        d = RAW / uid / (arm + 'W_r1')
        r = jload(d / 'result.json')
        assert r['t_last'] == 300 and not r['void']['void']
        calls = calls_at(d / 'calls.json.gz')
        s = r['summary']
        # Exact T definition: Q64 q64read.py:119-126 (wall_s versus v_s).
        total = sum(c['v_s'] if arm in RIVALS else c['wall_s'] for c in calls)
        levels[arm] = dict(A_node_pct=100 * s['A_node'], T_s=total, T_per_tick=total / 300,
                           changed_per_tick=s['changed_per_tick'], controller_M=r['controller']['M'],
                           head_changes_per_tick=s['head_changes_per_tick'],
                           **{'why_' + k + '_pct': 100 * s['why'][k] for k in ('small', 'large', 'hop', 'off')})
        if arm in B_ARMS:
            with np.load(d / 'archive.npz') as z:
                cid = z['cid']
                served = np.unpackbits(z['served'], axis=1, count=r['N']).astype(bool)
                if arm in ('TRrs', 'TR'):
                    archives[arm] = (cid, z['head'])
            count = sum(np.count_nonzero(served[t] & migrants(cid[t-1], cid[t])) for t in range(2, 301))
            migration[arm] = count / (300 * r['N'])
        if arm == 'TRrs':
            # C4: recorder writes cid and served at the same t (metrics.py:81-88).
            assert not np.any(served[1:][cid[1:] < 0])
            c4_cells = served[1:].size
            ctl = r['controller']
            rb = [c for c in calls if c['kind'] == 'rebuild']
            installed = [e['t_install'] for e in ctl['rb_log'] if e['t_install'] is not None]
            off_count = off_ticks = 0
            for t, end in zip(installed, installed[1:] + [301]):
                off = cid[t] < 0
                off_count += int(off.sum())
                for tick in range(t, end):
                    off &= cid[tick] < 0
                    off_ticks += int(off.sum())
            rebuild = dict(triggers=ctl['triggers'], launched=ctl['rebuilds']['launched'],
                           installed=ctl['rebuilds']['installed'], censored=ctl['rebuilds']['censored'],
                           M_rebuild=ctl['M_rebuild'], call_seconds=sum(c['v_s'] for c in rb),
                           call_count=len(rb), off_at_install=off_count, install_count=len(installed),
                           unclustered_service_loss_pp=100 * off_ticks / (300 * r['N']))
            L, U = r['L'], r['U']
    start = time.perf_counter()
    a9 = drift(archives, row, L, U)
    return dict(trace=row['id'], N=row['N'], motion=row['mobility'], levels=levels,
                migration=migration, rebuild=rebuild, drift=a9, c4_cells=c4_cells), time.perf_counter() - start


def inputs():
    manifest_path = Q64 / 'traces_manifest_test.json'
    assert sha(manifest_path) == (Q64 / 'manifest_sha256.txt').read_text(encoding='utf-8').strip()
    rows = {r['id']: r for r in jload(manifest_path)['rows']}
    plan = jload(RAW / 'plan.json')
    launch = jload(RAW / 'launch_summary.json')
    units = sorted({t['unit'] for t in plan['tasks']})
    expected = {(u, a + 'W', 1) for u in units for a in ARMS}
    assert len(units) == 522 and len(plan['tasks']) == 7830
    assert {(t['unit'], t['run'], t['rep']) for t in plan['tasks']} == expected
    committed = {p.parent.relative_to(RAW).as_posix() for p in RAW.glob('*/*/committed.json')}
    assert committed == {u + '/' + a + 'W_r1' for u in units for a in ARMS}
    assert launch['runs_done'] == launch['total'] == 7830 and launch['exit_code'] == 0
    assert not any(launch[k] for k in ('voids', 'missing', 'failures', 'unjudged', 'stopped', 'start_gate'))
    return units, rows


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


def aggregate(records):
    a2 = dict(levels={}, differences={})
    a3, a4, a5, a6, a7, a8, a9 = {}, {}, {}, {}, {}, {}, {}
    b = dict(costs_s=list(COSTS), m_s={}, levels={}, differences={}, break_even={})
    for motion in ('M1', 'M2'):
        indices = {}
        for n, count in ((100, 30), (200, 30), (400, 27)):
            seed = int.from_bytes(hashlib.sha256(json.dumps([BOOT_NS, f'{motion}-N{n}']).encode()).digest()[:8], 'big')
            indices[n] = np.random.default_rng(seed).integers(0, count, (10000, count))
        p_a, d_a, p_m, d_m = {}, {}, {}, {}
        for arm in ARMS:
            x = trace_values(records, motion, lambda r: r['levels'][arm]['A_node_pct'])
            p_a[arm], d_a[arm] = points(x), draws(x, indices)
            a2['levels'].setdefault(arm, {})[motion] = interval_panel(p_a[arm], d_a[arm])
            for target, keys in ((a3, ('T_s', 'T_per_tick')),
                                 (a4, ('changed_per_tick', 'controller_M')),
                                 (a6, ('head_changes_per_tick',)),
                                 (a7, tuple('why_' + k + '_pct' for k in ('small', 'large', 'hop', 'off')))):
                target.setdefault(arm, {})[motion] = {
                    key: points(trace_values(records, motion, lambda r: r['levels'][arm][key])) for key in keys}
        for arm in ARMS[1:]:
            a2['differences'].setdefault('TRrs-' + arm, {})[motion] = interval_panel(
                subtract(p_a['TRrs'], p_a[arm]), subtract(d_a['TRrs'], d_a[arm]), True)
        a5[motion] = {}
        for key in ('T_s', 'changed_per_tick', 'controller_M'):
            x = trace_values(records, motion, lambda r: r['levels']['TRrs'][key])
            y = trace_values(records, motion, lambda r: r['levels']['Rf64'][key])
            px, py, dx, dy = points(x), points(y), draws(x, indices), draws(y, indices)
            a5[motion][key] = interval_panel({s: px[s] / py[s] for s in px}, {s: dx[s] / dy[s] for s in dx})
        a8[motion] = {}
        for key in ('triggers', 'launched', 'installed', 'censored', 'M_rebuild', 'unclustered_service_loss_pp'):
            a8[motion][key] = points(trace_values(records, motion, lambda r: r['rebuild'][key]))
        for name, num, den in (('mean_rebuild_seconds', 'call_seconds', 'call_count'),
                               ('mean_unclustered_after_install', 'off_at_install', 'install_count')):
            counts = {str(n): sum(r['rebuild'][den] for r in records if r['motion'] == motion and r['N'] == n) for n in SIZES}
            means = {str(n): (sum(r['rebuild'][num] for r in records if r['motion'] == motion and r['N'] == n) / counts[str(n)]
                              if counts[str(n)] else None) for n in SIZES}
            # No events means an undefined event mean, never an imputed zero.
            means['ew'] = sum(means.values()) / 3 if all(v is not None for v in means.values()) else None
            counts['ew'] = sum(counts.values())
            a8[motion][name] = means
            a8[motion][name + '_denominator'] = counts
        for arm in ('TRrs', 'TR'):
            a9.setdefault(arm, {})[motion] = {}
            for key in records[0]['drift'][arm]:
                p = points(trace_values(records, motion, lambda r: r['drift'][arm][key]))
                # JSON null encodes an undefined complete-window mean; no tick is dropped.
                a9[arm][motion][key] = {level: None if np.isnan(value) else value for level, value in p.items()}
        for arm in B_ARMS:
            x = trace_values(records, motion, lambda r: r['migration'][arm])
            p_m[arm], d_m[arm] = points(x), draws(x, indices)
            b['m_s'].setdefault(arm, {})[motion] = interval_panel(p_m[arm], d_m[arm])
        for cost in COSTS:
            pc, dc = {}, {}
            for arm in B_ARMS:
                pc[arm] = {s: p_a[arm][s] - 100 * cost * p_m[arm][s] for s in p_a[arm]}
                dc[arm] = {s: d_a[arm][s] - 100 * cost * d_m[arm][s] for s in d_a[arm]}
                b['levels'].setdefault(arm, {}).setdefault(str(cost), {})[motion] = interval_panel(pc[arm], dc[arm])
            for arm in B_ARMS[1:]:
                b['differences'].setdefault('TRrs-' + arm, {}).setdefault(str(cost), {})[motion] = interval_panel(
                    subtract(pc['TRrs'], pc[arm]), subtract(dc['TRrs'], dc[arm]), True)
        for arm in ('Rf64', 'Rp10'):
            panel = {}
            for level in ('100', '200', '400', 'ew'):
                advantage = (p_a['TRrs'][level] - p_a[arm][level]) / 100
                slope = p_m[arm][level] - p_m['TRrs'][level]
                if advantage >= 0 and slope > 0:
                    panel[level] = dict(statement='任何 c ≥ 0 都不低于')
                else:
                    # Q65 section B verbatim formula, including its numerator sign.
                    samples = ((d_a['TRrs'][level] - d_a[arm][level]) / 100 /
                               (d_m[arm][level] - d_m['TRrs'][level]))
                    lo, hi = np.quantile(samples, [0.025, 0.975])
                    panel[level] = dict(estimate=advantage / slope, lo=float(lo), hi=float(hi))
            b['break_even'].setdefault('TRrs-' + arm, {})[motion] = panel
    b['break_even_formula'] = '(A_TRrs - A_X) / (m_s_X - m_s_TRrs)'
    b['break_even_note'] = '严格保留方案原式。由 A^(c)=A-c*m_s 解得的实际交点为本式的相反数，未获修正选择前不改写方案公式。'
    a10 = dict(A_node_pct=a2['levels']['TRrs']['M2']['400'], why_hop_pct=a7['TRrs']['M2']['why_hop_pct']['400'])
    return dict(A2=a2, A3=a3, A4=a4, A5=a5, A6=a6, A7=a7, A8=a8, A9=a9, A10=a10, B=b)


def reference_checks(out):
    q64 = jload(Q64 / 'summary/q64.json')
    q59 = jload(ROOT / 'Q59_迁移代价曲线/summary/q59_test.json')
    assert q59['sources']['plan_sha256'] == sha(RAW / 'plan.json')
    errors = []
    for m in ('M1', 'M2'):
        errors.append(abs(out['A2']['differences']['TRrs-TR'][m]['ew']['estimate'] - q64['comparisons']['TRrs-TR'][m]['equal_weight']['D']))
        current = out['A2']['levels']['TR'][m]['ew']['estimate'] - out['A2']['levels']['Rf64'][m]['ew']['estimate']
        previous = q64['levels']['TR'][m]['equal_weight']['D'] - q64['levels']['Rf64'][m]['equal_weight']['D']
        errors.append(abs(current - previous))
    assert max(errors) <= 1e-9
    c2 = dict(passed=True, count=len(errors), max_abs_error=max(errors))
    errors = []
    for arm in ('TR', 'Rf64'):
        for m in ('M1', 'M2'):
            for level in ('100', '200', '400', 'ew'):
                prev = q59['levels'][arm]['1'][m]
                expected = prev['equal_weight']['D'] if level == 'ew' else prev['by_N'][level]['D']
                errors.append(abs(out['B']['levels'][arm]['1'][m][level]['estimate'] / 100 - expected))
    assert max(errors) <= 1e-9
    return c2, dict(passed=True, count=len(errors), max_abs_error=max(errors))


def write_tradeoff(out):
    fields = ('arm', 'motion', 'level', 'A_node_pct', 'A_node_lo', 'A_node_hi',
              'T_s', 'T_per_tick', 'changed_per_tick', 'controller_M')
    with (HERE / 'summary/q65_tradeoff.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for arm in ARMS:
            for m in ('M1', 'M2'):
                for level in ('100', '200', '400', 'ew'):
                    a = out['A2']['levels'][arm][m][level]
                    writer.writerow(dict(arm=arm, motion=m, level=level, A_node_pct=a['estimate'], A_node_lo=a['lo'], A_node_hi=a['hi'],
                                         **{k: out['A3'][arm][m][k][level] for k in ('T_s', 'T_per_tick')},
                                         **{k: out['A4'][arm][m][k][level] for k in ('changed_per_tick', 'controller_M')}))


def timing():
    units, rows = inputs()
    # One SHA-256-selected real unit per size, fixed before reading its outcomes.
    selected = [min((u for u in units if rows[u.rsplit('-L', 1)[0]]['N'] == n),
                    key=lambda u: hashlib.sha256(u.encode()).digest()) for n in SIZES]
    start = time.perf_counter()
    a9_seconds = 0.
    for uid in selected:
        _, elapsed = read_unit(uid, rows[uid.rsplit('-L', 1)[0]])
        a9_seconds += elapsed
    seconds = time.perf_counter() - start
    result = dict(units=3, runs=45, seconds=seconds, A9_seconds=a9_seconds,
                  projected_seconds=seconds / 3 * 522, projected_A9_seconds=a9_seconds / 3 * 522)
    save('checks/timing.json', result)
    print('TIMING_PASS count=3', json.dumps(result), flush=True)


def readout():
    start = time.perf_counter()
    units, rows = inputs()
    records = []
    a9_seconds = 0.
    for i, uid in enumerate(units, 1):
        record, elapsed = read_unit(uid, rows[uid.rsplit('-L', 1)[0]])
        records.append(record)
        a9_seconds += elapsed
        if i % 30 == 0:
            print('READ_PASS count=' + str(i), flush=True)
    loaded = time.perf_counter()
    out = aggregate(records)
    c2, c3 = reference_checks(out)
    out.update(scope='仅 Q64 新测试批，按运动 × 规模及三规模等权汇总',
               counts=dict(runs=7830, units=522, arms=15, traces_per_motion={'100': 30, '200': 30, '400': 27}),
               bootstrap=dict(namespace=BOOT_NS, draws=10000, unit='轨迹', quantiles=[0.025, 0.975],
                              labels='motion-Nsize', paired_indices=True, multiplicity='单项 95% 区间，不控制整体错误率'),
               units=dict(A2='%', A2_differences='pp', A3='s and s/tick', A4='changed/tick and cumulative M separately',
                          A5='ratio', A6='head changes/tick', A7='%', B_levels='%', B_differences='pp', B_m_s='fraction', B_break_even='s'),
               A8_kind='rebuild', checks=dict(C1=dict(passed=True, runs=7830, units=522, voids=0, t_last=300),
                                            C2=c2, C3=c3, C4=dict(passed=True, runs=522, count=sum(r['c4_cells'] for r in records))),
               timing=dict(**jload(HERE / 'checks/timing.json'), read_seconds=loaded-start,
                           read_A9_seconds=a9_seconds, aggregate_seconds=time.perf_counter()-loaded,
                           full_readout_seconds=time.perf_counter()-start),
               A9_undefined='完整窗口中存在未定义逐拍均值时，窗口及含它的汇总为 null。未删拍、未补零，另列每次运行平均未定义拍数。',
               sources=dict(plan_sha256=sha(RAW / 'plan.json'), manifest_sha256=sha(Q64 / 'traces_manifest_test.json'),
                            q64_summary_sha256=sha(Q64 / 'summary/q64.json'),
                            q59_test_summary_sha256=sha(ROOT / 'Q59_迁移代价曲线/summary/q59_test.json'), reader_sha256=sha(__file__)))
    save('summary/q65.json', out)
    write_tradeoff(out)
    print('READOUT_PASS count=7830', flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['timing']:
        timing()
    else:
        readout()
