"""Q60 descriptive summaries. Only the new formal batch enters readings."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
T = CFG['budget_s']


def b30(r):
    x = next(z for z in r['B3E+']['readings'] if z['t_read'] == T)
    return bool(x['legal'] and x['K'] == r['Kstar']), x['hbar']


def stop(r, tau):
    """(stop time, hbar, reason) of B3E+tau on row r, or None when B3E+ has no legal K* result at 30 s."""
    ok, h30 = b30(r)
    if not ok: return None
    tl = r['B3E+']['timeline']; floor = r['N'] - r['Kstar']
    for k, e in enumerate(tl):
        if e['t'] > T: prev = tl[k - 1]; return T, prev['J'] / floor, 'cap'
        if e['J'] == floor: return e['t'], e['J'] / floor, 'bound'
        nxt = tl[k + 1]['t'] if k + 1 < len(tl) else math.inf
        if e['t'] + tau < nxt:
            ts = e['t'] + tau
            return (T, e['J'] / floor, 'cap') if ts > T else (ts, e['J'] / floor, 'stall')
    return T, tl[-1]['J'] / floor, 'cap'                      # tau = inf and the record ends before 30 s


def estimate(pairs, name, statistic='mean'):
    by = defaultdict(list)
    for graph, value in pairs: by[graph].append(value)
    keys = sorted(by)
    count = sum(len(by[k]) for k in keys)
    if not keys:
        return dict(n=0, graphs=0, value=None, lo=None, hi=None)
    statistic_fn = {'mean': np.mean, 'median': np.median}[statistic]
    point = float(statistic_fn([v for k in keys for v in by[k]]))
    seed = int.from_bytes(hashlib.sha256((CFG['bootstrap']['namespace'] + ':' + name).encode()).digest()[:8], 'big')
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(keys), (CFG['bootstrap']['B'], len(keys)))
    if statistic == 'mean':
        sums = np.array([sum(by[k]) for k in keys])
        sizes = np.array([len(by[k]) for k in keys])
        samples = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    else:
        samples = [float(np.median([v for i in idx for v in by[keys[i]]])) for idx in indices]
    lo, hi = np.quantile(samples, [.025, .975])
    return dict(n=count, graphs=len(keys), value=point, lo=float(lo), hi=float(hi))


def direction(interval):
    if interval['lo'] is None: return '无配对值'
    if interval['lo'] > 0: return '高于'
    if interval['hi'] < 0: return '低于'
    return '分不出'


def joined(records):
    by = {}
    for r in records:
        if r['id'] not in by:
            by[r['id']] = {k: r[k] for k in ('id', 'graph', 'batch', 'N', 'L', 'U', 'H', 'Kstar', 'ruled_out', 'exhausted')}
        if r['arm'] == 'A1': by[r['id']]['B3E+'] = r['A1']
        else: by[r['id']][r['arm']] = r['exact']
    return [by[k] for k in sorted(by)]


def value_at(exact, t):
    values = [e['J'] for e in exact['events'] if e['t'] <= t]
    return min(values) if values else None


def proven(exact, status, t):
    return exact['status'] == status and exact['proof_time'] <= t


def proof_time(exact):
    return min(exact['proof_time'], 600) if exact['proof_time'] is not None else 600


def group_summary(rows, name):
    def est(values, metric, statistic='mean'):
        return estimate([(r['graph'], value) for r, value in values if value is not None], name + ':' + metric, statistic)
    arms = {}
    a1 = {}
    for t in CFG['read_s']:
        a1[str(t)] = est([(r, int(next(v for v in r['B3E+']['readings'] if v['t_read'] == t)['legal']
                                   and next(v for v in r['B3E+']['readings'] if v['t_read'] == t)['K'] == r['Kstar']))
                         for r in rows], f'A1:legal:{t}')
    for arm in ('XC', 'XW'):
        arm_stats = {}
        for t in CFG['exact_read_s']:
            arm_stats[str(t)] = dict(
                legal=est([(r, int(value_at(r[arm], t) is not None)) for r in rows], f'{arm}:legal:{t}'),
                optimal=est([(r, int(proven(r[arm], 'optimal', t))) for r in rows], f'{arm}:optimal:{t}'),
                infeasible=est([(r, int(proven(r[arm], 'infeasible', t))) for r in rows], f'{arm}:infeasible:{t}'))
        arm_stats['proof_time_median_s'] = est([(r, proof_time(r[arm])) for r in rows], f'{arm}:proof_median', 'median')
        arm_stats['proof_time_censored_n'] = sum(not (proven(r[arm], 'optimal', 600) or proven(r[arm], 'infeasible', 600)) for r in rows)
        arm_stats['J600'] = est([(r, value_at(r[arm], 600)) for r in rows], f'{arm}:J600')
        if arm == 'XW':
            arm_stats['total_with_A1_median_s'] = est([(r, 30 + r[arm]['wall_time']) for r in rows], 'XW:total_median', 'median')
            arm_stats['total_censored_proof_median_s'] = est([(r, 30 + proof_time(r[arm])) for r in rows], 'XW:total_proof_median', 'median')
        arms[arm] = arm_stats
    comparisons = {}
    for category, has_start in [('with_start', True), ('without_start', False)]:
        selected = [r for r in rows if (r['XW']['start'] is not None) == has_start]
        difference = est([(r, proof_time(r['XW'])-proof_time(r['XC'])) for r in selected], category + ':proof_difference')
        comparisons[category] = dict(n=len(selected), proof_time_difference_s=difference, direction=direction(difference),
            legal60_difference=est([(r, int(value_at(r['XW'], 60) is not None)-int(value_at(r['XC'], 60) is not None))
                                    for r in selected], category + ':legal_difference'),
            J600_difference=est([(r, value_at(r['XW'], 600)-value_at(r['XC'], 600)) for r in selected
                                 if value_at(r['XW'], 600) is not None and value_at(r['XC'], 600) is not None], category + ':J_difference'))
    delta = [(r, (next(v for v in r['B3E+']['readings'] if v['t_read'] == 30)['J']-value_at(r['XC'], 600))/(r['N']-r['Kstar']))
             for r in rows if proven(r['XC'], 'optimal', 600) and b30(r)[0]]
    replay = [(r, stop(r, CFG['stall_tau_s'])) for r in rows if b30(r)[0]]
    return dict(n=len(rows), graphs=len({r['graph'] for r in rows}),
                exhausted_graphs=len({r['graph'] for r in rows if r['exhausted']}),
                ruled_out_n=sum(r['ruled_out'] for r in rows), A1=a1, exact=arms, paired=comparisons,
                delta_reference='XC proven optimal within 600 s; A1 legal at K* at 30 CPU s',
                proven_fraction=est([(r, int(proven(r['XC'], 'optimal', 600))) for r in rows], 'proven_fraction'),
                delta=est(delta, 'delta'),
                tau7=dict(qualified_n=len(replay), stop_s=est([(r, v[0]) for r, v in replay], 'tau:stop'),
                          delta=est([(r, (round(v[1]*(r['N']-r['Kstar']))-value_at(r['XC'], 600))/(r['N']-r['Kstar']))
                                     for r, v in replay if proven(r['XC'], 'optimal', 600)], 'tau:delta'),
                          reasons={reason: sum(v[2] == reason for _, v in replay) for reason in ('bound', 'stall', 'cap')}))


def summarize(records):
    rows = joined(records)
    groups = {}
    for batch, N in [('A', 400), ('B', 100), ('B', 200)]:
        selected = [r for r in rows if r['batch'] == batch and r['N'] == N]
        key = f'{batch}{N}'
        groups[key] = group_summary(selected, key)
        if batch == 'B':
            for L, U, H in CFG['batches']['B']['constraints']:
                subgroup = [r for r in selected if (r['L'], r['U'], r['H']) == (L, U, H)]
                subkey = f'{key}-L{L}U{U}H{H}'
                groups[subkey] = group_summary(subgroup, subkey)
    return dict(tasks=len(records), instances=len(rows), groups=groups,
                interval='graph-cluster percentile 95%; 10000 draws; exploratory, no multiplicity adjustment',
                conditional_interval='J and delta resample graphs with defined observations; n and graphs give denominators')


def selftest():
    sample = [('g1', 1), ('g1', 3), ('g2', 2), ('g2', 4)]
    v = estimate(sample, 'synthetic')
    assert v['value'] == 2.5 and v['lo'] == 2 and v['hi'] == 3
    assert estimate(sample, 'synthetic') == v
    assert estimate([], 'empty')['value'] is None
    assert direction(dict(lo=0, hi=1)) == direction(dict(lo=-1, hi=0)) == '分不出'
    assert direction(dict(lo=1, hi=2)) == '高于'
    assert direction(dict(lo=-2, hi=-1)) == '低于'
    exact = dict(status='optimal', proof_time=60., events=[dict(t=0., J=12), dict(t=30., J=10), dict(t=60.1, J=9)])
    assert value_at(exact, 30) == 10 and value_at(exact, 0) == 12
    assert not proven(exact, 'optimal', 30) and proven(exact, 'optimal', 60)
    assert proof_time(dict(proof_time=None)) == proof_time(dict(proof_time=601)) == 600
    assert estimate([('g1', 2), ('g2', 6)], 'median', 'median')['value'] == 4
    print('READ_SELFTEST_OK 10')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest')
    p = sub.add_parser('read'); p.add_argument('base', type=Path)
    args = ap.parse_args()
    if args.cmd == 'selftest': selftest(); return
    records = [json.loads(line) for line in (args.base / 'raw/srv_formal/results.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(records) == 540 and all(r['phase'] == 'formal' for r in records)
    summary = summarize(records)
    output = HERE / 'summary'
    output.mkdir()
    (output / 'q60.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print('SUMMARY_OK', summary['tasks'], summary['instances'], len(summary['groups']))


if __name__ == '__main__':
    main()
