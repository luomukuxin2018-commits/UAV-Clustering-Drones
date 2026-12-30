"""Q51 offline descriptive readings."""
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
        if r['kind'] == 'X': item['X'] = r['X']
        elif r['kind'] == 'H':
            for arm in ('B3E+', 'J2', 'G'): item[arm] = r[arm]
        else: item['K_runs'] = r['K_runs']
    return [by[k] for k in sorted(by)]


def lb(r):
    x = r['X']
    if x['status'] == 'optimal': return x['objective']
    d = x['mip_dual_bound']
    return max(r['N'] - r['Kstar'], math.ceil(d - 1e-6)) if d is not None and math.isfinite(d) else r['N'] - r['Kstar']


def value(arm, name, K, t):
    x = next(z for z in arm['readings'] if z['t_read'] == t)
    if name != 'B3E+': x = x['native']
    return x['J'] if x['legal'] and x['K'] == K else None


def estimate(pairs):
    r = cluster_bca(pairs, nulls=(), seed=SEED)
    return {k: r[k] for k in ('n', 'clusters', 'mean', 'lo', 'hi')}


def avg(xs):
    return float(np.mean(xs)) if xs else None


def arm_stats(rows, name, t):
    delta, plus, relative = [], [], []
    optimal_hits = 0
    for r in rows:
        J = value(r[name], name, r['Kstar'], t)
        if J is None: continue
        denom = r['N'] - r['Kstar']
        plus.append((r['graph'], (J - lb(r)) / denom))
        if r['X']['status'] == 'optimal':
            opt = r['X']['objective']
            delta.append((r['graph'], (J - opt) / denom))
            relative.append((r['graph'], (J - opt) / opt))
            optimal_hits += J == opt
    proven = sum(r['X']['status'] == 'optimal' for r in rows)
    ds = [v for _, v in delta]
    return dict(n=len(rows), legal_n=len(plus), illegal_or_wrong_k=len(rows)-len(plus),
                legal_rate=len(plus)/len(rows) if rows else None,
                proven_n=proven, proven_fraction=proven/len(rows) if rows else None,
                delta=estimate(delta), delta_plus=estimate(plus), relative_gap=estimate(relative),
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


def k_stats(rows):
    out = {}
    for offset in [-2, -1, 0, 1, 2]:
        good, paired, sizes, ks = [], [], [], []
        for r in rows:
            K = r['Kstar'] + offset
            arm = r['B3E+'] if offset == 0 else next(k['arm'] for k in r['K_runs'] if k['offset'] == offset)
            J = value(arm, 'B3E+', K, T)
            base = value(r['B3E+'], 'B3E+', r['Kstar'], T)
            sizes.append(r['N']/K); ks.append(K)
            if J is not None:
                h = J/(r['N']-K)
                good.append((r['graph'], h))
                if base is not None: paired.append((r['graph'], h-base/(r['N']-r['Kstar'])))
        out[str(offset)] = dict(n=len(rows), K_values=sorted(set(ks)), legal_n=len(good),
            legal_rate=len(good)/len(rows) if rows else None, mean_hbar=avg([v for _,v in good]),
            paired_hbar_difference=estimate(paired), mean_cluster_size=avg(sizes))
    return out


def exact_stats(rows):
    proven = [r for r in rows if r['X']['status'] == 'optimal']
    times = [r['X']['wall_time'] for r in proven]
    gaps = [r['X']['mip_gap'] for r in rows if r['X']['status'] != 'optimal' and r['X']['mip_gap'] is not None and math.isfinite(r['X']['mip_gap'])]
    saturated = sum(r['X']['objective'] == r['N']-r['Kstar'] for r in proven)
    states = Counter(r['X']['status'] for r in rows)
    return dict(n=len(rows), states={s:states[s] for s in ('optimal','feasible','timeout','infeasible')},
                proven_n=len(proven), proven_fraction=len(proven)/len(rows) if rows else None,
                proven_wall_median=float(np.median(times)) if times else None,
                proven_wall_max=max(times) if times else None, saturated_n=saturated,
                saturated_fraction=saturated/len(rows) if rows else None,
                unproven_mip_gap=dict(n=len(gaps), mean=avg(gaps), median=float(np.median(gaps)) if gaps else None,
                                      maximum=max(gaps) if gaps else None))


def group_summary(rows):
    at10 = 0; eligible30 = 0
    for r in rows:
        j30 = value(r['B3E+'], 'B3E+', r['Kstar'], T)
        j10 = value(r['B3E+'], 'B3E+', r['Kstar'], 10)
        eligible30 += j30 is not None
        at10 += j30 is not None and j10 == j30
    nonsat = [r for r in rows if r['X']['status'] == 'optimal' and r['X']['objective'] > r['N']-r['Kstar']]
    out = dict(exact=exact_stats(rows), arms={a:arm_stats(rows,a,T) for a in ('B3E+','J2','G')},
               nonsaturated=dict(definition='已证最优且 J_opt > N-K*', n=len(nonsat),
                                 arms={a:arm_stats(nonsat,a,T) for a in ('B3E+','J2','G')}),
               time_sensitivity={str(t):arm_stats(rows,'B3E+',t) for t in CFG['read_s']},
               stall=stall_stats(rows), reached_30_by_10=dict(n=at10, denominator=eligible30, fraction=at10/eligible30 if eligible30 else None))
    if rows and rows[0]['N'] == CFG['k_size']: out['k_sensitivity'] = k_stats(rows)
    return out


def cell(r):
    return f"n{r['N']}-L{r['L']}U{r['U']}H{r['H']}"


def sample_digest(r):
    # Keep individual quality readings out of the public summary; C6 independently rebuilds this digest.
    import hashlib
    J = value(r['B3E+'],'B3E+',r['Kstar'],T)
    s = stop(r,CFG['stall_tau_s'])
    d = r['N']-r['Kstar']
    vec = [None if J is None else round((J-lb(r))/d,12), None if s is None else round(s[1]-lb(r)/d,12)]
    if r['N'] == CFG['k_size']:
        for off in [-2,-1,0,1,2]:
            K=r['Kstar']+off
            arm=r['B3E+'] if off==0 else next(x['arm'] for x in r['K_runs'] if x['offset']==off)
            j=value(arm,'B3E+',K,T)
            vec.append(None if j is None else round(j/(r['N']-K),12))
    return hashlib.sha256(json.dumps(vec,separators=(',',':')).encode()).hexdigest()


def summarize(rs, manifest_rows):
    import hashlib
    rows = joined(rs)
    groups = defaultdict(list)
    for r in rows: groups[cell(r)].append(r)
    out = dict(description='不设停滞规则、30 秒时。Δ 仅在证出实例上，Δ⁺ 为差距上界。',
               bootstrap=CFG['bootstrap'], total_tasks=len(rs), total_instances=len(rows),
               generated_instances=len(manifest_rows), excluded_instances=sum(r['ruled_out'] for r in manifest_rows),
               by_size={str(N):group_summary([r for r in rows if r['N']==N]) for N in CFG['sizes']},
               by_constraint={key:group_summary(sub) for key,sub in sorted(groups.items())},
               sample_checks={key:dict(id=(r:=min(sub,key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest()))['id'], digest=sample_digest(r)) for key,sub in sorted(groups.items())})
    out['by_family'] = {f'n{N}-{fam}': arm_stats([r for r in rows if r['N']==N and r['family']==fam],'B3E+',T)['delta_plus']
                        for N in CFG['sizes'] for fam in CFG['families']}
    out['q28_unpaired_reference'] = {'100':dict(proven_n=272,mean_delta=0.0019,optimal_hits=248),
                                    '200':dict(proven_n=171,mean_delta=0.0039)}
    return out


def tables(summary):
    lines = ['# Q51 汇总表', '', '主读数为不设停滞规则、30 秒时。Δ 仅在证出实例上计算，p 为该格证出实例占比。Δ⁺ 是差距上界，不能当作实际差距。', '',
             '| 分组 | 臂 | 合格数/总数 | Δ 与证出比例 p | Δ 95% 范围 | 相对差距 | 达到最优数 | Δ 中位数/最大值 | Δ⁺ 均值及95%范围 |',
             '|---|---|---|---|---|---|---|---|---|']
    groups = dict(summary['by_constraint'], **{'n'+n:v for n,v in summary['by_size'].items()})
    for key,g in groups.items():
        for suffix,arms in [('',g['arms']),(' 已证非饱和',g['nonsaturated']['arms'])]:
            for name,v in arms.items():
                d,p=v['delta'],v['delta_plus']
                frac=v['proven_fraction']
                percent=None if frac is None else 100*frac
                lines.append(f"| {key+suffix} | {name} | {v['legal_n']}/{v['n']} | Δ={d['mean']}，p={percent}% | [{d['lo']}, {d['hi']}] | {v['relative_gap']['mean']} | {v['optimal_hits']} | {v['delta_median']}/{v['delta_max']} | {p['mean']} [{p['lo']}, {p['hi']}] |")
    lines += ['', '## 精确臂', '', '| 分组 | 状态计数 | 证出比例 | 证出用时中位数/最大值 | 饱和比例 | 未证出 mip_gap 汇总 |', '|---|---|---|---|---|---|']
    for key,g in groups.items():
        x=g['exact']; lines.append(f"| {key} | {x['states']} | {x['proven_fraction']} | {x['proven_wall_median']}/{x['proven_wall_max']} | {x['saturated_fraction']} | {x['unproven_mip_gap']} |")
    lines += ['', '## 时间与停滞规则', '', '| 分组 | 时刻/规则 | Δ 与证出比例 p | Δ 95% 范围 | Δ⁺ 均值及95%范围 | 停下时刻/原因 |', '|---|---|---|---|---|---|']
    for key,g in groups.items():
        for t,v in g['time_sensitivity'].items():
            d,p=v['delta'],v['delta_plus']
            lines.append(f"| {key} | {t} 秒 | Δ={d['mean']}，p={100*v['proven_fraction'] if v['proven_fraction'] is not None else None}% | [{d['lo']}, {d['hi']}] | {p['mean']} [{p['lo']}, {p['hi']}] | — |")
        v=g['stall']; d,p=v['delta_tau'],v['delta_plus_tau']
        lines.append(f"| {key} | τ=7，离线回放、只作描述 | Δτ={d['mean']}，p={100*v['proven_fraction'] if v['proven_fraction'] is not None else None}% | [{d['lo']}, {d['hi']}] | {p['mean']} [{p['lo']}, {p['hi']}] | {v['mean_stop_s']} / {v['stop_reasons']} |")
    lines += ['', '## 簇数敏感性', '', 'h̄ 随 K 增大而下降是簇变小的直接结果。不合格表示 B3E+ 在 30 秒内没有找到合格划分，不表示该 K 不可行。', '',
              '| 分组 | K | 合格数/总数 | 平均 h̄ | 配对差及95%范围 | 平均簇大小 |', '|---|---|---|---|---|---|']
    for key,g in summary['by_constraint'].items():
        if 'k_sensitivity' not in g: continue
        for v in g['k_sensitivity'].values():
            d=v['paired_hbar_difference']
            lines.append(f"| {key} | {v['K_values']} | {v['legal_n']}/{v['n']} | {v['mean_hbar']} | {d['mean']} [{d['lo']}, {d['hi']}]，n={d['n']} | {v['mean_cluster_size']} |")
    lines += ['', '## 按布局的 Δ⁺', '', '| 规模与布局 | n | Δ⁺ 均值 |', '|---|---|---|']
    for key,v in summary['by_family'].items(): lines.append(f"| {key} | {v['n']} | {v['mean']} |")
    lines += ['', 'Q28 既有参照（不配对）为 100 架已证 272 个的 Δ=0.0019、248 个达到最优，200 架已证 171 个的 Δ=0.0039。出处为方案第 1 节，未读取 Q28 结果。', '']
    return '\n'.join(lines)


def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('raw',nargs='?',type=Path,default=HERE/'raw/formal/results.jsonl')
    ap.add_argument('--manifest',type=Path,default=HERE/'inputs_manifest_test.json')
    ap.add_argument('--out',type=Path,default=HERE/'summary')
    a=ap.parse_args()
    result=summarize(load_records(a.raw),json.loads(a.manifest.read_text(encoding='utf-8'))['rows'])
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'formal.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (a.out/'tables.md').write_text(tables(result),encoding='utf-8')
    print('SUMMARY_WRITTEN',result['total_instances'],'INSTANCES',result['total_tasks'],'TASKS')


if __name__ == '__main__':
    main()
