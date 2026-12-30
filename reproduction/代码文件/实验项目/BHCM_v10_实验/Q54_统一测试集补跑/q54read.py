"""Q50 preregistered aggregate-only test readout. No old batch results or mechanism files."""
import argparse, gzip, hashlib, json, math, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0,str(HERE)); sys.path.insert(0,str(ROOT))
CFG = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
BOOT_NS, BOOT_N = CFG['boot_ns'], 10000
RIVALS = ('O2n','O2','O3n','O3')
PAIRS = [('TR',a) for a in ('O1',)+RIVALS+('R0','R')]
DESCRIPTION_PAIRS = []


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


def backlog(calls, t1, t_last):
    maximum = 0
    for t in range(t1, t_last + 1):
        active = [c for c in calls if c['t_launch'] <= t < c['t_release']
                  and (c['cancelled_at'] is None or t < c['cancelled_at'])]
        maximum = max(maximum, max((c['t_release'] - t for c in active), default=0))
    return maximum


def rebuild_table(runs,arm):
    rs=[r for r in runs if r['arm']==arm]
    calls=[c for r in rs for c in r['calls_data'] if arm=='R' or c['kind']=='rebuild']
    installed=[c for c in calls if c['outcome']=='installed']
    out=dict(runs=len(rs),wall_s=distribution([c['wall_s'] for c in calls]),
             rejected_uavs_per_install=distribution([c['n_rejected_uavs'] for c in installed]))
    if arm=='TR':
        events=[(r,e) for r in rs for e in r['controller']['rb_log'] if e['t_install'] is not None]
        observed=[e['next_trigger']-e['t_install'] for r,e in events if e['next_trigger'] is not None]
        censored=[r['t_last']-e['t_install'] for r,e in events if e['next_trigger'] is None]
        out.update(runs_triggered=sum(r['controller']['triggers']>0 for r in rs),
                   rejected_clusters_per_install=distribution([c['n_rejected_clusters'] for c in installed]),
                   retrigger=dict(observed_ticks=distribution(observed),censored_followup_ticks=distribution(censored)))
    return out


def run_readings(r, calls, ticks):
    arm=r['arm']; c=r['controller']; s=r['summary']
    total=c['T'] if arm in ('O1',)+RIVALS else sum(x['wall_s'] for x in calls)
    out=dict(changed_per_tick=s['changed_per_tick'],A_pp=100*s['A_node'],M=c['M'],T=total,T_over_300=total/300,
             **{'unserved_'+k+'_pp':100*s['why'][k] for k in ('small','large','hop','off')})
    if arm in ('TR','O1TR','O1GLA','O1'):
        out.update(A_w10_pp=100*s['A_node_w10'],A_w30_pp=100*s['A_node_w30'])
    if arm in ('O1',)+RIVALS: return out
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
    if arm=='TR':
        out.update(queue_wait_p95=float(np.quantile([x['queue_wait'] for x in calls],.95)) if calls else None,
                   backlog_max=backlog(calls,r['t_first'],r['t_last']),
                   rebuild_censored=c['rebuilds']['censored'],
                   cancelled=sum(x['outcome']=='cancelled' for x in calls))
    return out


def load(raw, group, ref):
    from q41lib import manifest, units, parse_unit
    from q54run import resolved_parameters, check_initial
    raw=Path(raw); plan=jload(raw/'plan.json')
    assert plan['phase'] == ('formal_R_M1' if group=='q50_extra' else 'formal')
    tasks=[t for t in plan['tasks'] if t['kind']=='run']
    expected={f"{t['unit']}/{t['run']}_r{t['rep']}" for t in tasks}
    arms=tuple(a for a in CFG['mobility'] if a not in RIVALS+('R0',)) if group=='q50' else RIVALS+('R0',)
    planned={f'{u}/{a}W_r{k}' for u in units('formal') for a in arms
             if parse_unit(u)[0]['mobility'] in CFG['mobility'][a] for k in range(1,CFG['reps'][a]+1)}
    if group=='q50_extra': planned={f'{u}/RW_r1' for u in units('formal_M1')}
    committed={p.parent.relative_to(raw).as_posix() for p in raw.glob('*/*/committed.json') if not p.parent.parent.name.startswith('_')}
    assert expected==committed==planned and len(expected)==dict(q50=7830,q50_extra=522,q54=5220)[group]
    rows={r['id']:r for r in manifest()['rows']}; runs=[]
    for task in tasks:
        d=raw/task['unit']/f"{task['run']}_r{task['rep']}"; r=jload(d/'result.json')
        assert r['mode']=='W' and not r['excluded'] and r['t_first']==1 and r['t_last']==300
        if group=='q50_extra' or r['arm']=='R0':
            first=jload(Path(ref)/r['unit']/'TRW_r1/result.json')
            assert r['start']['partition_sha256']==first['start']['partition_sha256']
        assert r['arm_parameters']==resolved_parameters(r['arm']) and r['trace_sha256']==rows[r['trace']]['sha256']
        controller='methods.py' if r['arm'] in ('O1',)+RIVALS else 'multisite_q44.py' if r['arm']=='R' else 'multisite_q47.py'
        assert r['controller_sha256']==sha(HERE/controller)
        calls=jload(d/'calls.json.gz'); ticks=jload(d/'ticks.json.gz')['controller']
        r['readings']=run_readings(r,calls,ticks)
        if r['arm'] in ('TR','R'): r['calls_data']=calls
        if r['arm']=='R0': r['start_info']=jload(raw/r['unit']/'start_GL/start.json')
        runs.append(r)
    if group=='q54': check_initial(raw)
    return collapse(runs,CFG['reps']),runs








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
    noise={}; delay={}; by=defaultdict(dict); triggered_counts={}
    for r in runs:
        if r['arm']=='TR': by[(r['unit'],r['mobility'],r['N'])][r['rep']]=100*r['summary']['A_node']
    for mob in ('M1','M2'):
        noise[mob]=dict(all_sizes=distribution([v[2]-v[1] for (u,m,n),v in by.items() if m==mob]),
                       by_N={str(n):distribution([v[2]-v[1] for (u,m,nn),v in by.items() if m==mob and nn==n]) for n in (100,200,400)})
        delay[mob]={}
        for arm in ('O1',)+RIVALS:
            delay[mob][arm]={}
            for name,n in [('all_sizes',None)]+[(str(n),n) for n in (100,200,400)]:
                rs=[r for r in runs if r['arm']==arm and r['mobility']==mob and (n is None or r['N']==n)]
                delay[mob][arm][name]=dict(runs=len(rs),delay_max_ge2_runs=sum(r['controller']['delay_max']>=2 for r in rs),
                                          delay_ge2_steps=sum(r['controller']['delay_ge2_steps'] for r in rs))
    for arm in CFG['mobility']:
        if arm in ('O1','R')+RIVALS: continue
        triggered_counts[arm]={}
        for mob in CFG['mobility'][arm]:
            rs=[r for r in runs if r['arm']==arm and r['mobility']==mob]
            triggered_counts[arm][mob]=dict(all_sizes=dict(runs=len(rs),runs_triggered=sum(r['controller']['triggers']>0 for r in rs)),
                by_N={str(n):dict(runs=sum(r['N']==n for r in rs),runs_triggered=sum(r['N']==n and r['controller']['triggers']>0 for r in rs)) for n in (100,200,400)})
    out = dict(counts=dict(runs=len(runs),units=len({r['unit'] for r in recs})),levels=levels,comparisons=comparisons,
                descriptive_comparisons=descriptive,ratios=ratios,secondary=secondary,
                triggered_run_counts=triggered_counts,TR_rep2_minus_rep1_pp=noise,rival_delay=delay,
                scope='统一测试集上的比较，四个对手和 R0 另行运行。计算时间只作描述，各比较使用各自的 95% 区间。',
                ratio_conventions=dict(Q_mig='TR 与 R 的重复平均迁移总量之比，照 Q48',R_w='TR 与 R 的重复平均修复墙钟总量之比，照 Q48'))
    out['five_diffs_lo_above_0']={m:all(comparisons['TR-'+a][m]['equal_weight']['lo']>0 for a in ('O1',)+RIVALS) for m in ('M1','M2')}
    out['rebuild']={m:dict(all_sizes=rebuild_table([r for r in runs if r['mobility']==m],'TR'),
                         by_N={str(n):rebuild_table([r for r in runs if r['mobility']==m and r['N']==n],'TR') for n in (100,200,400)}) for m in ('M1','M2')}
    out['initial_unclustered']={m:secondary['R0'][m]['off_placeholder_pp'] for m in ('M1','M2')}
    out['start_origin']={m:{reason:sum(x['size'] for r in runs if r['arm']=='R0' and r['mobility']==m
                                          for x in r['start_info']['info']['unserved_blocks'] if x['reason']==reason)
                                for reason in ('below_L','lemma1','start_failed','k1_no_center')} for m in ('M1','M2')}
    out['TR_repeat_max_abs_pp']={m:{str(n):max(abs(v[2]-v[1]) for (u,mm,nn),v in by.items() if mm==m and nn==n) for n in (100,200,400)} for m in ('M1','M2')}
    out['statements']=[dict(group='D1',comparison=pair,mobility=m,size=n,**v)
                       for pair,ms in comparisons.items() for m,p in ms.items()
                       for n,v in [('equal_weight',p['equal_weight'])]+list(p['by_N'].items())]
    out['statements'] += [dict(group='D2',mobility=m,statement='五个差的下端都高于 0' if yes else '五个差的下端不都高于 0') for m,yes in out['five_diffs_lo_above_0'].items()]
    out['minimum_lower_end']={m:min(p[m]['equal_weight']['lo'] for p in comparisons.values()) for m in ('M1','M2')}
    out['higher_statement_count']=sum(s['statement']=='高于' for s in out['statements'] if s['group']=='D1')
    out['unserved_summary']={a:{m:dict(total_pp=100-levels[a][m]['equal_weight']['D'],
                                    main_reason=max(('small','large','hop','off'),key=lambda k:secondary[a][m]['unserved_'+k+'_pp']['equal_weight']['D']))
                               for m in ('M1','M2')} for a in ('TR','R0','R','O1')+RIVALS}
    out['rebuild_events']={m:{str(n):dict(launched=sum(r['controller']['rebuilds']['launched'] for r in runs if r['arm']=='TR' and r['mobility']==m and r['N']==n),
                                        installed=sum(r['controller']['rebuilds']['installed'] for r in runs if r['arm']=='TR' and r['mobility']==m and r['N']==n),
                                        censored=sum(r['controller']['rebuilds']['censored'] for r in runs if r['arm']=='TR' and r['mobility']==m and r['N']==n))
                             for n in (100,200,400)} for m in ('M1','M2')}
    return out


def readout(raw, old, extra):
    recs,runs=load(old,'q50',old)
    for path,group in ((extra,'q50_extra'),(raw,'q54')):
        rr,uu=load(path,group,old); recs+=rr; runs+=uu
    out=summarize(recs,runs)
    reference=jload(ROOT/'Q50_补充测试_对手加修复与部件消融/summary/formal.json')
    errors=[]
    def numeric(a,b):
        if isinstance(b,dict):
            A={str(x):y for x,y in a.items()}
            for k,v in b.items(): numeric(A[str(k)],v)
        elif isinstance(b,(int,float)) and not isinstance(b,bool): errors.append(abs(a-b))
    for a in ('TR','O1','R'): numeric(out['levels'][a],reference['levels'][a])
    for a in ('TR-O1','TR-R'): numeric(out['comparisons'][a],reference['comparisons'][a])
    assert max(errors)<=1e-9
    manifest=jload(HERE/'traces_manifest_test.json')
    out['screen_exhausted']={m:sum(r['screen_exhausted'] for r in manifest['rows'] if r['mobility']==m and not all(r[k]==v for k,v in CFG['excluded'].items())) for m in ('M1','M2')}
    probes=[json.loads(line)['wall_s'] for p in (Path(raw)/'_probes').glob('*.txt') for line in p.read_text(encoding='utf-8').splitlines()]
    median=float(np.median(probes)); change=100*(median/.022550-1)
    out['running_conditions']=dict(probe_median_s=median,probe_change_percent=change,annotate_table10=abs(change)>10,run_cpus=CFG['server']['run_cpus'])
    out['sources']=dict(config_sha256=sha(HERE/'config.json'),manifest_sha256=sha(HERE/'traces_manifest_test.json'),raw=str(raw),q50=str(old),q50_extra=str(extra))
    out['checks']=dict(C3=True,C5=True,C7=dict(passed=True,max_deviation=max(errors)))
    return out


def time_trial(raw):
    raw=Path(raw); tasks=jload(raw/'plan.json')['tasks']; begin=time.perf_counter()
    for task in tasks:
        d=raw/task['unit']/f"{task['run']}_r{task['rep']}"
        run_readings(jload(d/'result.json'),jload(d/'calls.json.gz'),jload(d/'ticks.json.gz')['controller'])
    elapsed=time.perf_counter()-begin
    print('DYNAMIC_READ_SECONDS',elapsed,'PROJECTED_SECONDS',elapsed*13572/len(tasks))


def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='cmd',required=True)
    p=sub.add_parser('time-trial'); p.add_argument('--raw',type=Path,required=True)
    p=sub.add_parser('read'); p.add_argument('--raw',type=Path,default=HERE/'server_pull/all/raw/srv_formal')
    p.add_argument('--q50',type=Path,default=ROOT/'Q50_补充测试_对手加修复与部件消融/server_pull/all/raw/srv_formal')
    p.add_argument('--extra',type=Path,default=ROOT/'Q50_补充测试_对手加修复与部件消融/server_pull/formal_R_M1/all/raw/srv_formal_R_M1')
    a=ap.parse_args()
    if a.cmd=='time-trial': time_trial(HERE/a.raw); return
    out=readout(a.raw,a.q50,a.extra); p=HERE/'summary/formal.json'; p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(out,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf-8')
    print('SUMMARY_OK','runs',out['counts']['runs'],'statements',len(out['statements']))


if __name__=='__main__': main()
