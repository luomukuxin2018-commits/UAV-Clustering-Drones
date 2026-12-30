"""Q50 preregistered aggregate-only test readout. No old batch results or mechanism files."""
import argparse, gzip, hashlib, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0,str(HERE)); sys.path.insert(0,str(ROOT))
CFG = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
BOOT_NS, BOOT_N = CFG['boot_ns'], 10000
PAIRS = [('TR','O1'),('TR','O1GLA'),('O1GLA','O1'),('TR','O1TR'),('O1TR','O1'),
         ('TR','TRnoT'),('TR','TRnoG'),('TR','TRnoL'),('TR','TRnoLS'),('TR','R')]
DESCRIPTION_PAIRS = [('O1TR','O1GLA'),('TRnoT','O1GLA'),('TRnoLS','TRnoL')]


def boot_seed(name): return int.from_bytes(hashlib.sha256(json.dumps([BOOT_NS, name]).encode()).digest()[:8], 'big')


def avg(xs):
    """Mean of the reps: numbers by mean, flags by any, dicts key by key, anything else from the first rep."""
    vals = [x for x in xs if x is not None]
    if not vals: return None
    x0 = vals[0]
    if isinstance(x0, bool): return any(vals)
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in vals): return float(np.mean(vals))
    if all(isinstance(x, dict) for x in vals): return {k: avg([x[k] for x in vals]) for k in dict.fromkeys(k for x in vals for k in x)}
    return x0


def by_size(traces, f):
    """{N: [trace value]} in a fixed trace order, f maps a unit pair (G, GL) to a value."""
    out = defaultdict(list)
    for k in sorted(traces):
        t = traces[k]; out[t['N']].append(float(np.mean([f(a, b) for a, b in t['units'].values()])))
    return out


def boot(by_n, name):
    """Equal-weight bootstrap draws; same name and same sizes give the same resampling indices."""
    rng = np.random.default_rng(boot_seed(name)); bs = np.zeros(BOOT_N); sizes = sorted(by_n)
    for n in sizes:
        x = np.asarray(by_n[n]); bs += x[rng.integers(0, len(x), (BOOT_N, len(x)))].mean(1)
    return bs / len(sizes)


def equal_weight(traces, name, diff=True, f=None):
    """D (or a level) with the stratified bootstrap. traces: {trace: {N, units}}."""
    f = f or ((lambda a, b: b - a) if diff else (lambda a, b: a))
    by_n = by_size(traces, f); sizes = sorted(by_n); D = float(np.mean([np.mean(by_n[n]) for n in sizes]))
    res = dict(D=D, by_N={n: float(np.mean(by_n[n])) for n in sizes}, n_traces={n: len(by_n[n]) for n in sizes},
               sd_trace={n: float(np.std(by_n[n], ddof=1)) if len(by_n[n]) > 1 else None for n in sizes},
               median_trace={n: float(np.median(by_n[n])) for n in sizes})
    if all(len(by_n[n]) > 1 for n in sizes):
        bs = boot(by_n, name); res.update(lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)))
    return res


def ratio_boot(traces, name, equal_sizes=False):
    """Ratio of summed rep-mean totals; draw whole traces within each size, including all their constraints."""
    groups = defaultdict(list)
    for key in sorted(traces):
        t = traces[key]
        values=np.asarray(list(t['units'].values()),float)
        groups[t['N']].append(values.mean(axis=0) if equal_sizes else values.sum(axis=0))
    rng = np.random.default_rng(boot_seed(name)); total = np.zeros(2); bs = np.zeros((BOOT_N, 2))
    for N in sorted(groups):
        x = np.asarray(groups[N]); sampled=x[rng.integers(0,len(x),(BOOT_N,len(x)))]
        total += x.mean(axis=0) if equal_sizes else x.sum(axis=0)
        bs += sampled.mean(axis=1) if equal_sizes else sampled.sum(axis=1)
    zeros = int(np.count_nonzero(bs[:, 0] == 0))
    ratios = bs[:, 1] / bs[:, 0] if zeros == 0 else None
    return dict(R=float(total[1] / total[0]) if total[0] != 0 else None,
                lo=float(np.quantile(ratios, .025)) if ratios is not None else None,
                hi=float(np.quantile(ratios, .975)) if ratios is not None else None, zero_denominator_draws=zeros,
                R_denominator=float(total[0]), TR=float(total[1]), n_traces={N: len(v) for N, v in groups.items()})


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jload(path):
    p = Path(path)
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix == '.gz' else p.read_bytes())


def distribution(values):
    return dict(mean=float(np.mean(values)), median=float(np.median(values)), p95=float(np.quantile(values, .95)),
                maximum=float(max(values)), minimum=float(min(values)), sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                count=len(values)) if values else dict(mean=None, median=None, p95=None, maximum=None, minimum=None, sd=None, count=0)


def statement(row):
    if row['lo'] > 0: return '高于'
    if row['hi'] < 0: return '低于'
    return '分不出'


def setting_estimate(traces, name, diff):
    grouped = defaultdict(list)
    for tid in sorted(traces):
        t = traces[tid]
        grouped[(t['N'], t['setting'])].append(float(np.mean([b-a if diff else a for a,b in t['units'].values()])))
    artificial = {f'{i:06d}':dict(N=n,units={'setting':(0.,float(np.mean(v)))})
                  for i,((n,s),v) in enumerate(sorted(grouped.items()))}
    out = equal_weight(artificial, name+'-setting')
    out['n_settings'] = out.pop('n_traces')
    out['sd_setting'] = out.pop('sd_trace')
    out['median_setting'] = out.pop('median_trace')
    return out


def panel(traces, name, diff=False, setting=False, ci=True, describe_only=False):
    def estimate(ts, nm):
        if ci: out = equal_weight(ts, nm, diff=diff)
        else:
            by = by_size(ts, (lambda a,b:b-a) if diff else (lambda a,b:a))
            out = dict(D=float(np.mean([np.mean(v) for v in by.values()])), by_N={n:float(np.mean(v)) for n,v in by.items()})
        if diff and not describe_only: out['statement'] = statement(out)
        if setting: out['setting_description'] = setting_estimate(ts, nm, diff)
        return out
    return dict(equal_weight=estimate(traces,name),
                by_N={str(n):estimate({t:v for t,v in traces.items() if v['N']==n},name+f'-N{n}')
                      for n in sorted({v['N'] for v in traces.values()})})


def trace_pairs(recs, key, arm, other=None):
    idx = {(r['unit'],r['arm']):r for r in recs}; out = defaultdict(dict)
    for r in recs:
        if r['arm'] != arm or key not in r['readings']: continue
        a = r['readings'][key]
        b = a if other is None else idx[(r['unit'],other)]['readings'][key]
        if a is None or b is None: continue
        t = out[r['mobility']].setdefault(r['trace'],dict(N=r['N'],setting=(r['family'],r['d']),units={}))
        t['units'][f"L{r['L']}U{r['U']}H{r['H']}"] = (a,b)
    return out


def collapse(runs, reps):
    groups = defaultdict(list)
    for r in runs: groups[(r['unit'],r['arm'])].append(r)
    out = []
    for (_,arm),xs in sorted(groups.items()):
        assert len(xs)==reps[arm] and {x['rep'] for x in xs}==set(range(1,reps[arm]+1))
        r = dict(xs[0]); r['readings'] = avg([x['readings'] for x in xs]); out.append(r)
    return out


def run_readings(r, calls, ticks):
    arm=r['arm']; c=r['controller']; s=r['summary']
    total=c['T'] if arm=='O1' else sum(x['wall_s'] for x in calls)
    out=dict(A_pp=100*s['A_node'],M=c['M'],T=total,T_over_300=total/300,
             **{'unserved_'+k+'_pp':100*s['why'][k] for k in ('small','large','hop','off')})
    if arm in ('TR','O1TR','O1GLA','O1'):
        out.update(A_w10_pp=100*s['A_node_w10'],A_w30_pp=100*s['A_node_w30'])
    if arm=='O1': return out
    scale=100./(r['N']*len(ticks))
    single=scale*sum(t['singletons'] for t in ticks); placeholder=scale*sum(t['placeholder_uavs'] for t in ticks)
    out.update(small_rule_G_pp=single,off_placeholder_pp=placeholder,singleton_unserved_pp=single+placeholder,
               local_calls=sum(x['kind']=='local' for x in calls) if arm!='R' else 0,
               rebuild_calls=sum(x['kind']=='rebuild' for x in calls) if arm!='R' else len(calls))
    if arm!='R':
        out.update(M_local=c['M_install'],M_rule_G=c['M_split'],M_rebuild=c['M_rebuild'],
                   triggers=c['triggers'],rebuild_installed=c['rebuilds']['installed'])
    if arm in ('O1TR','O1GLA'):
        out.update(initial_placeholder_uavs=ticks[0]['placeholder_uavs'],initial_damaged_clusters=ticks[0]['n_damaged'])
    return out


def load(raw, group='formal', ref=None):
    from q41lib import manifest, units, parse_unit
    from q50run import resolved_parameters, check_initial
    raw=Path(raw); plan=jload(raw/'plan.json'); assert plan['phase']==group
    tasks=[t for t in plan['tasks'] if t['kind']=='run']
    expected={f"{t['unit']}/{t['run']}_r{t['rep']}" for t in tasks}
    planned={f'{u}/{a}W_r{k}' for u in units('formal') for a in CFG['mobility']
             if parse_unit(u)[0]['mobility'] in CFG['mobility'][a] for k in range(1,CFG['reps'][a]+1)}
    if group=='formal_R_M1': planned={f'{u}/RW_r1' for u in units('formal_M1')}
    committed={p.parent.relative_to(raw).as_posix() for p in raw.glob('*/*/committed.json') if not p.parent.parent.name.startswith('_')}
    assert expected==committed==planned and len(expected)==(7830 if group=='formal' else 522)
    rows={r['id']:r for r in manifest()['rows']}; runs=[]
    for task in tasks:
        d=raw/task['unit']/f"{task['run']}_r{task['rep']}"; r=jload(d/'result.json')
        assert r['mode']=='W' and not r['excluded'] and r['t_first']==1 and r['t_last']==300
        if group=='formal_R_M1':
            assert r['arm']=='R' and r['mobility']=='M1' and r['rep']==1
            first=jload(Path(ref)/r['unit']/'TRW_r1/result.json')
            assert r['start']['partition_sha256']==first['start']['partition_sha256']
        assert r['arm_parameters']==resolved_parameters(r['arm']) and r['trace_sha256']==rows[r['trace']]['sha256']
        controller='methods.py' if r['arm']=='O1' else 'multisite_q44.py' if r['arm']=='R' else 'multisite_q47.py'
        assert r['controller_sha256']==sha(HERE/controller)
        calls=jload(d/'calls.json.gz'); ticks=jload(d/'ticks.json.gz')['controller']
        r['readings']=run_readings(r,calls,ticks); runs.append(r)
    check_initial(raw)
    return collapse(runs,CFG['reps']),runs


def trigger_stats(runs):
    first=[r['controller']['rb_log'][0]['t_launch'] if r['controller']['triggers'] else 301 for r in runs]
    triggered=sum(r['controller']['triggers']>0 for r in runs)
    return dict(runs=len(runs),runs_triggered=triggered,triggered_fraction=triggered/len(runs),
                first_trigger_median=float(np.median(first)))


def rho_pairs(recs, numerator_arm):
    idx={(r['unit'],r['arm']):r for r in recs}; out=defaultdict(dict)
    for r in recs:
        if r['arm']!='TR': continue
        u=r['unit']; tr=r['readings']['A_pp']; o1=idx[(u,'O1')]['readings']['A_pp']; other=idx[(u,numerator_arm)]['readings']['A_pp']
        trace=out[r['mobility']].setdefault(r['trace'],dict(N=r['N'],units={}))
        trace['units'][f"L{r['L']}U{r['U']}H{r['H']}"]=(tr-o1,tr-other)
    return out


def summarize(recs, runs):
    levels={}; secondary={}
    for arm in CFG['mobility']:
        levels[arm]={mob:panel(ts,f'A_pp-{arm}-{mob}-W') for mob,ts in trace_pairs(recs,'A_pp',arm).items()}
        secondary[arm]={}
        for key in sorted({k for r in recs if r['arm']==arm for k in r['readings'] if k!='A_pp'}):
            for mob,ts in trace_pairs(recs,key,arm).items():
                secondary[arm].setdefault(mob,{})[key]=panel(ts,f'{key}-{arm}-{mob}-W',ci=False)
    comparisons={}; descriptive={}
    for pairs,target,desc in ((PAIRS,comparisons,False),(DESCRIPTION_PAIRS,descriptive,True)):
        for high,low in pairs:
            label=high+'-'+low
            common={r['mobility'] for r in recs if r['arm']==high} & {r['mobility'] for r in recs if r['arm']==low}
            subset=[r for r in recs if r['mobility'] in common]
            target[label]={mob:panel(ts,f'A_pp-{label}-{mob}-W',diff=True,setting=True,describe_only=desc)
                           for mob,ts in trace_pairs(subset,'A_pp',low,high).items()}
    ratios={}
    for key,label in [('M','Q_mig'),('T','R_w')]:
        ratios[label]={}
        for mob,ts in trace_pairs(recs,key,'R','TR').items():
            name=f'{label}-{mob}-W'
            ratios[label][mob]=dict(equal_weight=ratio_boot(ts,name),
                by_N={str(n):ratio_boot({t:v for t,v in ts.items() if v['N']==n},name+f'-N{n}') for n in sorted({v['N'] for v in ts.values()})})
    for arm,label in [('O1TR','rho'),('O1GLA','rho_GLA')]:
        ratios[label]={mob:dict(equal_weight=ratio_boot(ts,f'{label}-{mob}-W',equal_sizes=True)) for mob,ts in rho_pairs(recs,arm).items()}
    trigger={}; noise={}; delay={}; by=defaultdict(dict); triggered_counts={}
    for r in runs:
        if r['arm']=='TR': by[(r['unit'],r['mobility'],r['N'])][r['rep']]=100*r['summary']['A_node']
    for mob in ('M1','M2'):
        selected=[r for r in runs if r['mobility']==mob and r['arm']=='O1TR']
        trigger[mob]=dict(all_sizes=trigger_stats(selected),by_N={str(n):trigger_stats([r for r in selected if r['N']==n]) for n in (100,200,400)})
        allstats=trigger[mob]['all_sizes']
        allstats['majority_fast_replacement']=allstats['triggered_fraction']>=.5 and allstats['first_trigger_median']<=20
        noise[mob]=dict(all_sizes=distribution([v[2]-v[1] for (u,m,n),v in by.items() if m==mob]),
                       by_N={str(n):distribution([v[2]-v[1] for (u,m,nn),v in by.items() if m==mob and nn==n]) for n in (100,200,400)})
        delay[mob]={}
        for name,n in [('all_sizes',None)]+[(str(n),n) for n in (100,200,400)]:
            rs=[r for r in runs if r['arm']=='O1' and r['mobility']==mob and (n is None or r['N']==n)]
            delay[mob][name]=dict(runs=len(rs),delay_max_ge2_runs=sum(r['controller']['delay_max']>=2 for r in rs))
    for arm in CFG['mobility']:
        if arm in ('O1','R'): continue
        triggered_counts[arm]={}
        for mob in CFG['mobility'][arm]:
            rs=[r for r in runs if r['arm']==arm and r['mobility']==mob]
            triggered_counts[arm][mob]=dict(all_sizes=dict(runs=len(rs),runs_triggered=sum(r['controller']['triggers']>0 for r in rs)),
                by_N={str(n):dict(runs=sum(r['N']==n for r in rs),runs_triggered=sum(r['N']==n and r['controller']['triggers']>0 for r in rs)) for n in (100,200,400)})
    return dict(counts=dict(runs=len(runs),units=len({r['unit'] for r in recs})),levels=levels,comparisons=comparisons,
                descriptive_comparisons=descriptive,ratios=ratios,secondary=secondary,O1TR_trigger=trigger,
                triggered_run_counts=triggered_counts,TR_rep2_minus_rep1_pp=noise,O1_delay=delay,
                scope='新测试批次、单一队列、本服务器 W。'+str(sum(1+len(p['by_N']) for mobs in comparisons.values() for p in mobs.values()))+' 项陈述各用 95% 区间，无多重比较控制。O1TR 含算法 1 整体重分。消融为总效应。固定 Q41 探针不进入任何读数。',
                ratio_conventions=dict(rho='三规模等权配对差之比，同次重抽样共用下标',rho_GLA='三规模等权配对差之比，同次重抽样共用下标',Q_mig='TR 与 R 的重复平均迁移总量之比，照 Q48',R_w='TR 与 R 的重复平均修复墙钟总量之比，照 Q48'))


def readout(raw, extra=None):
    recs,runs=load(raw)
    groups={'formal':jload(Path(raw)/'plan.json')['config_sha256']}
    if extra is not None:
        extra_recs,extra_runs=load(extra,'formal_R_M1',raw)
        recs+=extra_recs; runs+=extra_runs
        groups['formal_R_M1']=jload(Path(extra)/'plan.json')['config_sha256']
    out=summarize(recs,runs)
    out['sources']=dict(config_sha256=sha(HERE/'config.json'),manifest_sha256=sha(HERE/'traces_manifest_test.json'),group_config_sha256=groups)
    out['checks']=dict(C1=True,C3=True,C5=True)
    return out


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('raw',nargs='?',default=str(HERE/'server_pull/all/raw/srv_formal'))
    ap.add_argument('--name',default='formal'); ap.add_argument('--extra')
    a=ap.parse_args(); out=readout(a.raw,a.extra)
    p=HERE/'summary'/f'{a.name}.json'; p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(out,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf-8')
    print('SUMMARY_OK',p.name,'runs',out['counts']['runs'])


if __name__=='__main__': main()
