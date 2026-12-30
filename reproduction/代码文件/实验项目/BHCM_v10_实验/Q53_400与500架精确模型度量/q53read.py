"""Q53 offline descriptive readings."""
import json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import norm
HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
T = CFG["budget_s"]
B = CFG["bootstrap"]["B"]
SEED = CFG["bootstrap"]["seed"]
ALPHA = .05

def b30(r):
    x = next(z for z in r['B3E+']['readings'] if z['t_read'] == T)
    return bool(x['legal'] and x['Kstar_hit']), x.get('hbar')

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


def cluster_bca(pairs, alpha=ALPHA, nulls=(0.,), seed=SEED):
    """pairs: (cluster, value). Estimate = mean over units; BCa over clusters; range at level 1 - alpha; for each null
    value m the one-sided tail shares P(theta <= m) and P(theta >= m) by inverting the BCa construction."""
    if not pairs: return dict(n=0, clusters=0, mean=None, lo=None, hi=None, below={}, above={})
    by = defaultdict(list)
    for c, d in pairs: by[c].append(float(d))
    keys = sorted(by); s = np.array([sum(by[k]) for k in keys]); n = np.array([len(by[k]) for k in keys], float); G = len(keys)
    est = float(s.sum() / n.sum()); out = dict(n=int(n.sum()), clusters=G, mean=est, lo=None, hi=None, below={}, above={})
    if G < 2: return out
    rng = np.random.default_rng(seed); th = np.empty(B)
    for i in range(0, B, 1000):
        idx = rng.integers(0, G, (min(1000, B - i), G)); th[i:i + len(idx)] = s[idx].sum(1) / n[idx].sum(1)
    if np.ptp(th) < 1e-14:
        out.update(lo=est, hi=est)
        for m in nulls: out['below'][m] = 1. if est <= m else 0.; out['above'][m] = 1. if est >= m else 0.
        return out
    jk = np.array([(s.sum() - s[g]) / (n.sum() - n[g]) for g in range(G)]); d = jk.mean() - jk
    den = 6 * float(np.sum(d * d)) ** 1.5; acc = float(np.sum(d ** 3)) / den if den > 0 else 0.
    prop = float(np.mean(th < est) + .5 * np.mean(th == est)); prop = min(max(prop, .5 / B), 1 - .5 / B); z0 = norm.ppf(prop)

    def qt(a):
        z = norm.ppf(a); return float(np.quantile(th, norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))))
    out.update(lo=qt(alpha / 2), hi=qt(1 - alpha / 2))
    for m in nulls:
        g0 = float(np.mean(th <= m)); g0 = min(max(g0, .5 / B), 1 - .5 / B); w = norm.ppf(g0) - z0
        y = w / (1 + acc * w); z = y - z0; out['below'][m] = float(norm.cdf(z)); out['above'][m] = float(1 - norm.cdf(z))
    return out


def load_records(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]


def joined(rs):
    by = {}
    for r in rs:
        item = by.setdefault(r['id'], {k: r[k] for k in ('id', 'graph', 'N', 'family', 'L', 'U', 'H', 'Kstar')})
        if r['kind'] in ('X', 'X30'):
            item[r['kind']] = dict(r['X'], max_rss_kb=r['max_rss_kb'])
        else:
            item['B3E+'] = r['B3E+']
    return [by[k] for k in sorted(by)]


def lb(r):
    x = r['X']
    if x['status'] == 'optimal': return x['objective']
    d = x['mip_dual_bound']
    return max(r['N'] - r['Kstar'], math.ceil(d - 1e-6)) if d is not None and math.isfinite(d) else r['N'] - r['Kstar']


def value(arm, name, K, t):
    x = next(z for z in arm['readings'] if z['t_read'] == t)
    return x['J'] if x['legal'] and x['K'] == K else None


def estimate(pairs):
    r = cluster_bca(pairs, nulls=(), seed=SEED)
    return {k: r[k] for k in ('n', 'clusters', 'mean', 'lo', 'hi')}


def avg(xs):
    return float(np.mean(xs)) if xs else None


def arm_stats(rows, name, t):
    delta, plus, relative = [], [], []
    sources = {k: [] for k in ('optimal', 'dual', 'trivial')}
    composition = Counter()
    optimal_hits = 0
    for r in rows:
        J = value(r[name], name, r['Kstar'], t)
        if J is None: continue
        denom = r['N'] - r['Kstar']
        gap = (J - lb(r)) / denom
        plus.append((r['graph'], gap))
        kind = 'optimal' if r['X']['status'] == 'optimal' else 'dual' if r['X']['status'] == 'feasible' else 'trivial'
        sources[kind].append(gap)
        if r['X']['status'] == 'optimal':
            opt = r['X']['objective']
            delta.append((r['graph'], (J - opt) / denom))
            relative.append((r['graph'], (J - opt) / opt))
            optimal_hits += J == opt
            composition[f"L{r['L']}U{r['U']}H{r['H']}"] += 1
    proven = sum(r['X']['status'] == 'optimal' for r in rows)
    ds = [v for _, v in delta]
    return dict(n=len(rows), legal_n=len(plus), illegal_or_wrong_k=len(rows)-len(plus),
                legal_rate=len(plus)/len(rows) if rows else None,
                proven_n=proven, proven_fraction=proven/len(rows) if rows else None,
                delta=estimate(delta), delta_plus=estimate(plus), relative_gap=estimate(relative),
                delta_plus_sources={k:dict(n=len(v), mean=avg(v)) for k,v in sources.items()},
                feasible_dual_not_above_floor=sum(r['X']['status'] == 'feasible' and math.ceil(r['X']['mip_dual_bound']-1e-6) <= r['N']-r['Kstar'] for r in rows),
                delta_composition={f'L{L}U{U}H{H}':composition[f'L{L}U{U}H{H}'] for L,U,H in CFG['constraints']},
                optimal_hits=optimal_hits, delta_median=float(np.median(ds)) if ds else None,
                delta_max=max(ds) if ds else None)


def stall_stats(rows):
    delta, plus, times, reasons = [], [], [], Counter()
    for r in rows:
        s = stop(r, CFG['stall_tau_s'])
        if s is None: continue
        ts, h, reason = s
        floor = r['N'] - r['Kstar']
        J = round(h*floor)
        plus.append((r['graph'], (J-lb(r))/floor))
        if r['X']['status'] == 'optimal':
            delta.append((r['graph'], (J-r['X']['objective'])/floor))
        times.append(ts); reasons[reason] += 1
    proven = sum(r['X']['status'] == 'optimal' for r in rows)
    return dict(tau_s=CFG['stall_tau_s'], description='离线回放、只作描述', n=len(rows),
                proven_n=proven, proven_fraction=proven/len(rows) if rows else None,
                delta_tau=estimate(delta), delta_plus_tau=estimate(plus),
                mean_stop_s=avg(times), stop_reasons={k: reasons[k] for k in ('bound', 'stall', 'cap')})





def exact_stats(rows):
    proven = [r for r in rows if r['X']['status'] == 'optimal']
    times = [r['X']['wall_time'] for r in proven]
    all_times = [r['X']['wall_time'] if r['X']['status'] == 'optimal' else math.inf for r in rows]
    median = float(np.median(all_times)) if rows else None
    over = median is not None and median > 600
    gaps = [r['X']['mip_gap'] for r in rows if r['X']['status'] != 'optimal' and r['X']['mip_gap'] is not None and math.isfinite(r['X']['mip_gap'])]
    excess = [r['X']['wall_time']-600 for r in rows if r['X']['status'] not in ('optimal','infeasible','killed') and r['X']['wall_time'] > 600]
    saturated = sum(r['X']['objective'] == r['N']-r['Kstar'] for r in proven)
    states = Counter(r['X']['status'] for r in rows)
    fields = {k: medmax([r['X'][k] for r in rows if r['X'][k] is not None])
              for k in ('build_time','solve_time','n_variables','n_constraints','max_rss_kb')}
    samples = [r['X']['sample_rss_kb'] for r in rows if r['X']['status'] == 'killed' and r['X']['sample_rss_kb'] is not None]
    return dict(n=len(rows), states={s:states[s] for s in STATES},
                proven_n=len(proven), proven_fraction=len(proven)/len(rows) if rows else None,
                proven_within={str(t):sum(x <= t for x in times) for t in (30,60,600)},
                proven_after_600=sum(t > 600 for t in times),
                all_wall_median=None if over else median, all_wall_median_over_600=over,
                proven_wall_median=float(np.median(times)) if times else None,
                proven_wall_max=max(times) if times else None,
                unproven_n=len(rows)-len(proven)-states['infeasible'], saturated_n=saturated,
                saturated_fraction=saturated/len(rows) if rows else None,
                unproven_mip_gap=dict(n=len(gaps), mean=avg(gaps), median=float(np.median(gaps)) if gaps else None,
                                      maximum=max(gaps) if gaps else None),
                unproven_overrun=medmax(excess), resources=fields,
                killed_sample_rss_max_kb=max(samples) if samples else None)


def group_summary(rows, trial):
    nonsat = [r for r in rows if r['X']['status'] == 'optimal' and r['X']['objective'] > r['N']-r['Kstar']]
    sat = [r for r in rows if r['X']['status'] == 'optimal' and r['X']['objective'] == r['N']-r['Kstar']]
    return dict(exact=exact_stats(rows), exact30=short_stats(rows), arms={'B3E+':arm_stats(rows,'B3E+',T)},
                nonsaturated=dict(definition='已证最优且 J_opt > N-K*', n=len(nonsat), arms={'B3E+':arm_stats(nonsat,'B3E+',T)}),
                saturated=dict(n=len(sat), legal_n=sum(value(r['B3E+'],'B3E+',r['Kstar'],T) is not None for r in sat),
                               optimal_hits=sum(value(r['B3E+'],'B3E+',r['Kstar'],T) == r['X']['objective'] for r in sat)),
                time_sensitivity={str(t):arm_stats(rows,'B3E+',t) for t in CFG['read_s']}, stall=stall_stats(rows),
                joint_600=joint(rows,'X'), joint_30=joint(rows,'X30'),
                unproven_compare=solution_difference(rows,'X',('feasible',)),
                compare_30=solution_difference(rows,'X30',('optimal','feasible')), path_check=path_check(rows,trial))


def cell(r):
    return f"n{r['N']}-L{r['L']}U{r['U']}H{r['H']}"


def sample_digest(r):
    import hashlib
    J = value(r['B3E+'],'B3E+',r['Kstar'],T)
    s = stop(r,CFG['stall_tau_s'])
    floor = r['N']-r['Kstar']
    replay_J = None if s is None else round(s[1]*floor)
    vec = [None if J is None else round((J-lb(r))/floor,12), None if replay_J is None else round((replay_J-lb(r))/floor,12)]
    return hashlib.sha256(json.dumps(vec,separators=(',',':')).encode()).hexdigest()


def summarize(rs, manifest_rows, trial, memory, trial_memory, processes):
    import hashlib
    rows = joined(rs)
    peaks = defaultdict(list)
    for sample in memory:
        for task,rss in sample['rss_kb'].items(): peaks[task].append(rss)
    for r in rows:
        for kind in ('X','X30'):
            sampled = peaks[r['id']+':'+kind]
            r[kind]['sample_rss_kb'] = max(sampled) if sampled else None
    groups = {f'n{N}-L{L}U{U}H{H}':[r for r in rows if r['N']==N and (r['L'],r['U'],r['H'])==(L,U,H)]
              for N in CFG['sizes'] for L,U,H in CFG['constraints']}
    excluded = {f'n{N}-{fam}-d{degree}-L{L}U{U}H{H}':sum(r['ruled_out'] for r in manifest_rows if (r['N'],r['family'],r['target_degree'],r['L'],r['U'],r['H'])==(N,fam,degree,L,U,H))
                for N in CFG['sizes'] for fam in CFG['families'] for degree in CFG['degrees'] for L,U,H in CFG['constraints']}
    out = dict(description='不设停滞规则、30 秒时。Δ 仅在证出实例上，Δ⁺ 为差距上界。',
               bootstrap=CFG['bootstrap'], total_tasks=len(rs), total_instances=len(rows),
               generated_instances=len(manifest_rows), excluded_instances=sum(r['ruled_out'] for r in manifest_rows),
               by_size={str(N):group_summary([r for r in rows if r['N']==N],trial) for N in CFG['sizes']},
               by_constraint={key:group_summary(sub,trial) for key,sub in groups.items()},
               sample_checks={key:dict(id=(r:=min(sub,key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest()))['id'], digest=sample_digest(r)) for key,sub in groups.items() if sub},
               path_check=path_check(rows,trial), excluded_structure=excluded,
               runtime=dict(M=processes['M'], P=processes['P'], eligible_instances=len(rows),
                            trial=runtime_stats(trial,trial_memory), formal=runtime_stats(rs,memory)))
    return out





STATES = ('optimal','feasible','timeout','infeasible','killed')


def medmax(values):
    return dict(median=float(np.median(values)) if values else None, maximum=max(values) if values else None)


def short_stats(rows):
    states = Counter(r['X30']['status'] for r in rows)
    times = [r['X30']['wall_time'] for r in rows if r['X30']['wall_time'] is not None]
    return dict(n=len(rows), states={s:states[s] for s in STATES}, wall_time=medmax(times), over_30=sum(t>30 for t in times))


def joint(rows, kind):
    return {state:{'legal':sum(r[kind]['status']==state and value(r['B3E+'],'B3E+',r['Kstar'],T) is not None for r in rows),
                   'not_legal':sum(r[kind]['status']==state and value(r['B3E+'],'B3E+',r['Kstar'],T) is None for r in rows)} for state in STATES}


def solution_difference(rows, kind, statuses):
    pairs = [(r['graph'],(J-r[kind]['objective'])/(r['N']-r['Kstar'])) for r in rows
             if r[kind]['status'] in statuses and (J:=value(r['B3E+'],'B3E+',r['Kstar'],T)) is not None]
    vals = [v for _,v in pairs]
    return dict(estimate(pairs), median=float(np.median(vals)) if vals else None,
                minimum=min(vals) if vals else None, maximum=max(vals) if vals else None,
                negative=sum(v<0 for v in vals), zero=sum(v==0 for v in vals), positive=sum(v>0 for v in vals))


def path_check(rows, trial):
    earlier = {(r['id'],r['kind']):r['X'] for r in trial if r['kind'] in ('X','X30')}
    paths = {}
    for kind in ('X','X30'):
        both = [(r[kind],earlier[r['id'],kind]) for r in rows if (r['id'],kind) in earlier
                and r[kind]['status']==earlier[r['id'],kind]['status']=='optimal']
        paths[kind] = dict(both_optimal=len(both), same_nodes=sum(a['mip_node_count']==b['mip_node_count'] for a,b in both))
    a = [r['X']['status']=='optimal' and r['X']['wall_time']<=30 for r in rows]
    b = [r['X30']['status']=='optimal' for r in rows]
    paths['within30_vs_X30'] = dict(both=sum(x and y for x,y in zip(a,b)), only_X=sum(x and not y for x,y in zip(a,b)),
                                   only_X30=sum(y and not x for x,y in zip(a,b)),
                                   X30_optimal_over30=sum(r['X30']['status']=='optimal' and r['X30']['wall_time']>30 for r in rows))
    return paths


def runtime_stats(rs, samples):
    killed = {r['task'] for r in rs if r['kind'] in ('X','X30') and r['X']['status']=='killed'}
    values = [v for s in samples for task,v in s['rss_kb'].items() if task in killed]
    available = [s['mem_available_kb'] for s in samples]
    return dict(killed_n=len(killed), killed_by_kind={k:sum(t.endswith(':'+k) for t in killed) for k in ('X','X30')},
                killed_sample_rss_max_kb=max(values) if values else None,
                mem_available_min_kb=min(available) if available else None)


def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('raw',nargs='?',type=Path,default=HERE/'raw/formal/results.jsonl')
    ap.add_argument('--manifest',type=Path,default=HERE/'inputs_manifest_test.json')
    ap.add_argument('--out',type=Path,default=HERE/'summary')
    a=ap.parse_args()
    trial_dir=a.raw.parent.parent/'trial'
    result=summarize(load_records(a.raw),json.loads(a.manifest.read_text(encoding='utf-8'))['rows'],
                     load_records(trial_dir/'results.jsonl'),load_records(a.raw.parent/'memory.jsonl'),
                     load_records(trial_dir/'memory.jsonl'),json.loads((trial_dir/'processes.json').read_text(encoding='utf-8')))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'formal.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('SUMMARY_WRITTEN',result['total_instances'],'INSTANCES',result['total_tasks'],'TASKS')


if __name__ == '__main__':
    main()
