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
R_ARMS = ('R', 'Rf0', 'Rf64', 'Rf16', 'Rf4', 'Rs')
V_ARMS = ('V',) + tuple(f'Vg{i:02d}' for i in range(24))
PAIRS = [('TR', 'Rs'), ('Rs', 'R'), ('TR', 'V'), ('V', 'O1')]
W_ARMS = ('W0', 'W1', 'W2', 'W5')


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


# Q55 readout below.
def run_readings(r, calls, ticks, restarts=None):
    arm, c, s = r['arm'], r['controller'], r['summary']
    rival = arm in ('O1',) + RIVALS + V_ARMS
    total = c['T'] if rival else sum(x['wall_s'] for x in calls)
    out = dict(A_pp=100*s['A_node'], M=c['M'], T=total, T_over_300=total/300,
               changed_per_tick=s['changed_per_tick'], clusters_mean=s['clusters_mean'],
               **{'unserved_'+k+'_pp':100*s['why'][k] for k in ('small','large','hop','off')})
    if rival:
        out.update(delay_max=c['delay_max'], delay_ge2_steps=c['delay_ge2_steps'])
    elif arm in R_ARMS:
        out.update(rebuild_calls=len(calls), rebuild_wall_mean=avg([x['wall_s'] for x in calls]))
        if restarts is not None:
            out['tree_calls_mean'] = avg([sum(b['tree_calls'] for b in e['blocks']) for e in restarts])
            blocks = [b for e in restarts for b in e['blocks']]
            out['stop_T_share'] = sum(b['stop']=='T' for b in blocks)/len(blocks) if blocks else None
    elif arm in W_ARMS or arm in ('W0F', 'W5F'):
        out['triggers'] = c['triggers']
    return out


def planned_units(dev=False, select=False):
    manifest = ROOT/CFG['dev']['manifest'] if dev else HERE/'traces_manifest_test.json'
    digest = CFG['dev']['manifest_sha256'] if dev else (HERE/'manifest_sha256.txt').read_text().strip()
    assert sha(manifest) == digest
    rows = [r for r in jload(manifest)['rows'] if not all(r[k] == v for k, v in CFG['excluded'].items())]
    if select: rows = [r for r in rows if r['mobility']=='M1' or r['id'].endswith('-i000')]
    return {f"{r['id']}-L{L}U{U}H{H}":r for r in rows for L,U,H in ((5,10,2),(8,12,3),(10,20,4))}


def load(raw, group, ref=None):
    raw = Path(raw); plan = jload(raw/'plan.json'); tasks = [t for t in plan['tasks'] if t['kind']=='run']
    expected = {f"{t['unit']}/{t['run']}_r{t['rep']}" for t in tasks}
    committed = {p.parent.relative_to(raw).as_posix() for p in raw.glob('*/*/committed.json') if not p.parent.parent.name.startswith('_')}
    count = dict(q50=7830, q50_extra=522, q54=5220, dev=6264, formal=2088)[group]
    assert len(tasks) == len(expected) == count and expected == committed
    dev = group == 'dev'; allrows = planned_units(dev=dev)
    if group in ('dev','formal'):
        small = planned_units(dev=True, select=True) if dev else {}
        planned = {f'{u}/{a}W_r1' for u in small for a in R_ARMS[1:5]+V_ARMS[1:]}
        planned |= {f'{u}/{a}W_r1' for u in allrows for a in (W_ARMS if dev else ('Rs','V'))}
        assert expected == planned and plan['phase'] == group
    else:
        if group=='q50':
            planned={f'{u}/{a}W_r{k}' for u in allrows for a in ('TR','O1','O1TR','O1GLA')
                     for k in (range(1,3) if a=='TR' else range(1,2))}
            planned|={f'{u}/{a}W_r1' for u,r in allrows.items() if r['mobility']=='M2'
                      for a in ('TRnoT','TRnoG','TRnoL','TRnoLS','R')}
        elif group=='q50_extra': planned={f'{u}/RW_r1' for u,r in allrows.items() if r['mobility']=='M1'}
        else: planned={f'{u}/{a}W_r1' for u in allrows for a in RIVALS+('R0',)}
        assert expected==planned
    runs = []
    for task in tasks:
        d = raw/task['unit']/f"{task['run']}_r{task['rep']}"; r = jload(d/'result.json')
        assert r['unit'] == task['unit'] and r['arm']+'W' == task['run'] and r['rep'] == task['rep']
        assert r['mode']=='W' and not r['excluded'] and (r['t_first'],r['t_last'])==(1,300)
        assert r['trace_sha256'] == allrows[r['unit']]['sha256']
        if r['arm'] in V_ARMS: assert r['summary']['why']['large'] == 0
        if group == 'formal':
            selected = jload(HERE/'selection.json')
            assert all(u.startswith('dev-q47-') for u in selected['source_units'])
            assert r['selection_sha256'] == plan['selection_sha256'] == sha(HERE/'selection.json')
            assert selected['created_at'] < r['started_at']
        if group in ('formal','dev') and r['arm'] not in V_ARMS:
            source = Path(CFG['dev']['start_from'] if dev else CFG['start_from']) if ref is None else Path(ref)
            assert r['start']['partition_sha256'] == jload(source/r['unit']/'TRW_r1/result.json')['start']['partition_sha256']
        calls = jload(d/'calls.json.gz'); ticks = jload(d/'ticks.json.gz')['controller']
        logs = jload(d/'restart_log.json.gz') if r['arm'] in R_ARMS[1:] else None
        r['readings'] = run_readings(r, calls, ticks, logs); runs.append(r)
    reps = {r['arm']:2 if r['arm']=='TR' else 1 for r in runs}
    return collapse(runs, reps), runs


def levels(recs, arms):
    return {a:{m:panel(ts,f'A_pp-{a}-{m}-W') for m,ts in trace_pairs(recs,'A_pp',a).items()} for a in arms}


def secondary(recs, arms):
    out = {}
    for a in arms:
        out[a] = {}
        for k in sorted({k for r in recs if r['arm']==a for k in r['readings'] if k!='A_pp'}):
            for m,ts in trace_pairs(recs,k,a).items():
                out[a].setdefault(m,{})[k] = panel(ts,f'{k}-{a}-{m}-W',ci=False)
    return out


def comparisons(recs, pairs):
    return {a+'-'+b:{m:panel(ts,f'A_pp-{a}-{b}-{m}-W',diff=True,setting=True)
                    for m,ts in trace_pairs(recs,'A_pp',b,a).items()} for a,b in pairs}


def save(name, out):
    p = HERE/name; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf-8')


def choose_r(cells):
    # D1 confirmed 2026-11-05: two printed percentage decimals, round(100 * A_node, 2).
    return min(cells, key=lambda r:(-round(r['A_pp'], 2), r['T']))


def choose_v(cells):
    best = max(x['A_pp'] for x in cells)
    return min((x for x in cells if best-x['A_pp'] < .5), key=lambda x:(x['migration'], x['grid_index']))


def select(raw):
    global BOOT_NS
    BOOT_NS = CFG['boot_ns_dev']
    # Before reading any result, constrain both plan unit IDs and directory prefix.
    plan = jload(raw/'plan.json'); assert plan['phase']=='dev'
    assert all(t['unit'].startswith('dev-q47-') for t in plan['tasks'])
    recs, runs = load(raw, 'dev'); chosen = {}; table = []
    for mob in ('M1','M2'):
        chosen[mob] = {}
        for n in (100,200,400):
            cells = []
            for arm in R_ARMS[1:5]:
                ts = trace_pairs([r for r in recs if r['N']==n], 'A_pp', arm)[mob]
                value = equal_weight(ts, 'select-R', diff=False)['D']
                cells.append(dict(arm=arm,T=CFG['arms'][arm]['T'][str(n)],A_pp=value))
            chosen[mob][str(n)] = choose_r(cells)
            table.append(dict(mobility=mob,N=n,candidates=cells))
    vcells = []
    for k, arm in enumerate(V_ARMS[1:]):
        ap = trace_pairs(recs,'A_pp',arm); mp = trace_pairs(recs,'changed_per_tick',arm)
        six = {m:equal_weight(ts,'select-V',diff=False)['by_N'] for m,ts in ap.items()}
        value = float(np.mean([x for ms in six.values() for x in ms.values()]))
        migration = float(np.mean([equal_weight(ts,'select-M',diff=False)['D'] for ts in mp.values()]))
        vcells.append(dict(grid_index=k,arm=arm,A_pp=value,by_mobility_N=six,migration=migration,params=CFG['vmasc_grid'][k]))
    winner = choose_v(vcells)
    out = dict(created_at=time.time(),source_raw=str(raw),source_units=sorted({r['unit'] for r in runs}),
               source_plan_sha256=sha(raw/'plan.json'),config_sha256=sha(HERE/'config.json'),R=chosen,V=winner,
               R_rounding='round(100 * A_node, 2), percentage points')
    assert not (HERE/'selection.json').exists()
    save('selection.json',out)
    save('summary/dev_selection.json',dict(R=table,V=vcells,Vg00=vcells[0],selection_sha256=sha(HERE/'selection.json')))
    print('SELECTION_OK source_units',len(out['source_units']),'R_cells',6,'V_grid',24)


def append_log(message):
    from datetime import datetime
    with (HERE/'run_log.md').open('a',encoding='utf-8') as f:
        f.write(f'- {datetime.now().astimezone().isoformat()} {message}\n')


def read_q49_description(recs, q49):
    # D2 confirmed 2026-11-05: missing Q49 directory skips only this description.
    if not q49.is_dir():
        append_log(f'Q49 批间描述跳过。目录不存在 {q49}。其他开发读数照常输出。')
        return dict(status='skipped_missing_directory',source=str(q49),comparisons=None)
    cross = []
    for r in recs:
        if r['arm']!='W1': continue
        old = jload(q49/r['unit']/'TRW_r1/result.json')
        x = dict(r); x['arm']='Q49_TR1'; x['readings']=dict(A_pp=100*old['summary']['A_node']); cross.append(x)
    result = {m:panel(ts,f'A_pp-W1-Q49_TR1-{m}',diff=True,describe_only=True)
              for m,ts in trace_pairs(recs+cross,'A_pp','Q49_TR1','W1').items()}
    return dict(status='read',source=str(q49),comparisons=result)


def read_dev(raw, q49):
    global BOOT_NS
    BOOT_NS = CFG['boot_ns_dev']; recs,runs = load(raw,'dev')
    arms = R_ARMS[1:5]+V_ARMS[1:]+W_ARMS
    out = dict(counts=dict(runs=len(runs)),levels=levels(recs,arms),secondary=secondary(recs,arms),
               comparisons=comparisons(recs,[(a,'W1') for a in ('W0','W2','W5')]),scope='开发轨迹上的描述，不进测试语句清单')
    counts = {}
    for a in W_ARMS:
        counts[a] = {m:{str(n):sum(r['controller']['triggers']>0 for r in runs if r['arm']==a and r['mobility']==m and r['N']==n)
                         for n in (100,200,400)} for m in ('M1','M2')}
    out['triggered_runs'] = counts
    out['batch_description'] = read_q49_description(recs, q49)
    out['running_conditions'] = probe_conditions(raw)
    save('summary/dev.json',out); print('DEV_SUMMARY_OK runs',len(runs),'delay_comparisons',24)


def nanmean_rows(a, axis):
    good = np.isfinite(a); n = good.sum(axis=axis)
    return np.divide(np.where(good,a,0.).sum(axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)


def hop_panel(records, key, window, arm, mob, ci=True, drift=False):
    # Missing values are retained as NaN through every bootstrap layer, never filled with zero.
    selected = [r for r in records if r['arm']==arm and r['mobility']==mob]
    repgroups = defaultdict(list)
    for r in selected:
        if drift:
            a,b = r['windows']['start'][key],r['windows']['end'][key]
            v = b-a if a is not None and b is not None else None
        else: v = r['clusters_mean'] if key=='clusters_mean' else r['windows'][window][key]
        repgroups[(r['N'],r['trace'],r['unit'])].append(v)
    tracegroups = defaultdict(list)
    for (n,tid,u), vals in repgroups.items(): tracegroups[n,tid].append(avg(vals))
    by = defaultdict(list)
    for (n,tid), vals in sorted(tracegroups.items()):
        v = avg(vals); by[n].append(np.nan if v is None else v)
    name = f'{key}-{"drift" if drift else window}-{arm}-{mob}'
    def estimate(ns,label):
        values = {n:np.asarray(by[n],float) for n in ns}
        means = [float(nanmean_rows(x,0)) for x in values.values()]
        D = float(np.mean(means)) if all(np.isfinite(means)) else None
        out = dict(D=D,n_traces={n:len(values[n]) for n in ns})
        if ci:
            rng=np.random.default_rng(boot_seed(label)); draws=[]
            for n in ns:
                x=values[n]; draws.append(nanmean_rows(x[rng.integers(0,len(x),(BOOT_N,len(x)))],1))
            b=np.mean(draws,axis=0); valid=b[np.isfinite(b)]
            out.update(lo=float(np.quantile(valid,.025)) if D is not None and len(valid) else None,
                       hi=float(np.quantile(valid,.975)) if D is not None and len(valid) else None,
                       valid_bootstrap_draws=len(valid))
        return out
    return dict(equal_weight=estimate([100,200,400],name),by_N={str(n):estimate([n],name+f'-N{n}') for n in (100,200,400)})


def hops_summary(path):
    with gzip.open(path,'rt',encoding='utf-8') as f: rows=[json.loads(line) for line in f]
    assert len(rows)==6264
    out = dict(levels={},drift={},coverage={})
    for a in ('TR','R0','R','Rs','V'):
        out['levels'][a]={}; out['drift'][a]={}; out['coverage'][a]={}
        for m in ('M1','M2'):
            out['levels'][a][m]={w:{k:hop_panel(rows,k,w,a,m) for k in ('hbar','cover','K_served','K_ratio','pos')}
                                 for w in ('full','start','end')}
            out['levels'][a][m]['clusters_mean']=hop_panel(rows,'clusters_mean','full',a,m)
            out['drift'][a][m]={k:hop_panel(rows,k,'drift',a,m,ci=a=='TR',drift=True) for k in ('hbar','K_ratio','pos')}
            out['coverage'][a][m]={str(n):{w:dict(runs=len(rs),available=sum(r['windows'][w]['hbar'] is not None for r in rs),
                                        share=sum(r['windows'][w]['hbar'] is not None for r in rs)/len(rs))
                            for w in ('full','start','end')}
                            for n in (100,200,400) for rs in [[r for r in rows if r['arm']==a and r['mobility']==m and r['N']==n]]}
    return out


def probe_conditions(raw, reference_raw=None):
    records=[json.loads(line) for p in (raw/'_probes').glob('*.txt') for line in p.read_text(encoding='utf-8').splitlines()]
    q50=(Path(CFG['start_from']) if reference_raw is None else Path(reference_raw))/'_probes'
    ref=json.loads(next(iter(sorted(q50.glob('*.txt')))).read_text(encoding='utf-8').splitlines()[0])
    assert all(r['partition_sha256']==ref['partition_sha256'] for r in records) and records
    median=float(np.median([r['wall_s'] for r in records])); change=100*(median/.022550-1)
    return dict(C7=True,probe_median_s=median,probe_change_percent=change,annotate_table=abs(change)>10)


def numeric_errors(a,b):
    if isinstance(b,dict):
        aa={str(k):v for k,v in a.items()}
        return [e for k,v in b.items() for e in numeric_errors(aa[str(k)],v)]
    if isinstance(b,(int,float)) and not isinstance(b,bool): return [abs(a-b)]
    return []


def readout(args):
    recs,runs=load(args.q50,'q50')
    for raw,group in ((args.extra,'q50_extra'),(args.q54,'q54'),(args.raw,'formal')):
        rr,rs=load(raw,group,args.q50); recs+=rr; runs+=rs
    arms=('TR','R0','R','Rs','V','O1')+RIVALS
    out=dict(counts=dict(runs=len(runs)),levels=levels(recs,arms),secondary=secondary(recs,arms),
             comparisons=comparisons(recs,PAIRS+[('TR','O1'),('TR','R')]))
    ref50=jload(ROOT/'Q50_补充测试_对手加修复与部件消融/summary/formal.json')
    ref54=jload(ROOT/'Q54_统一测试集补跑/summary/formal.json')
    errors=[]
    for a in ('TR','O1','R'): errors+=numeric_errors(out['levels'][a],ref50['levels'][a])
    for a in ('TR-O1','TR-R'): errors+=numeric_errors(out['comparisons'][a],ref50['comparisons'][a])
    errors+=numeric_errors(out['levels']['R0'],ref54['levels']['R0']); assert max(errors)<=1e-9
    statements=[]
    for group,(a,b) in zip(('S1','S2','S3','S4'),PAIRS):
        for m,p in out['comparisons'][a+'-'+b].items():
            statements += [dict(group=group,comparison=a+'-'+b,mobility=m,size=n,**v)
                           for n,v in [('equal_weight',p['equal_weight'])]+list(p['by_N'].items())]
    for m in ('M1','M2'):
        yes=all(ref54['comparisons']['TR-'+a][m]['equal_weight']['lo']>0 for a in ('O1',)+RIVALS)
        yes= yes and out['comparisons']['TR-V'][m]['equal_weight']['lo']>0
        statements.append(dict(group='D2',mobility=m,all_six_lower_positive=yes))
    assert len(statements)==34; out['statements']=statements
    out['ratios']={}
    for key,label in (('T','R_w_s'),('M','Q_mig_s')):
        out['ratios'][label]={m:dict(equal_weight=ratio_boot(ts,label+'-'+m+'-W'),
               by_N={str(n):ratio_boot({t:v for t,v in ts.items() if v['N']==n},label+'-'+m+f'-W-N{n}') for n in (100,200,400)})
             for m,ts in trace_pairs(recs,key,'Rs','TR').items()}
    out['hops']=hops_summary(args.hops)
    out['checks']=dict(C12=True,max_deviation=max(errors))
    out['running_conditions']=probe_conditions(args.raw,args.q50)
    out['sources']=dict(raw=str(args.raw),q50=str(args.q50),extra=str(args.extra),q54=str(args.q54),hops=str(args.hops),
                       config_sha256=sha(HERE/'config.json'),selection_sha256=sha(HERE/'selection.json'))
    out['scope']='各差单独用 95% 区间，只作描述，无整体错误率控制。跨批次只配对 A_node，时间和迁移含批间差。'
    save('summary/formal.json',out); print('SUMMARY_OK runs',len(runs),'statements',34,'C12_MAX_DEVIATION',max(errors))


def time_trial(raw):
    tasks=jload(raw/'plan.json')['tasks']; begin=time.perf_counter()
    for t in tasks:
        d=raw/t['unit']/f"{t['run']}_r{t['rep']}"; r=jload(d/'result.json')
        run_readings(r,jload(d/'calls.json.gz'),jload(d/'ticks.json.gz')['controller'],
                     jload(d/'restart_log.json.gz') if r['arm'] in R_ARMS[1:] else None)
    elapsed=time.perf_counter()-begin
    print('DYNAMIC_READ_SECONDS',elapsed,'PROJECTED_SECONDS',elapsed*15660/len(tasks))


def selftest():
    # Common template 11: known D, reproducible bootstrap, and three-way boundaries.
    ts={f'{n}-{i}':dict(N=n,units={'c1':(1.,3.),'c2':(3.,5.)}) for n in (100,200,400) for i in range(3)}
    a=equal_weight(ts,'synthetic'); b=equal_weight(ts,'synthetic')
    assert a==b and a['D']==a['lo']==a['hi']==2.
    assert statement(dict(lo=0.,hi=1.))=='分不出'
    assert statement(dict(lo=-1.,hi=0.))=='分不出'
    assert statement(dict(lo=.1,hi=1.))=='高于'
    assert statement(dict(lo=-1.,hi=-.1))=='低于'
    assert choose_r([dict(A_pp=80.1,T=49),dict(A_pp=80.4,T=197)])['T']==197
    assert choose_r([dict(A_pp=80.401,T=49),dict(A_pp=80.404,T=197)])['T']==49
    assert choose_r([dict(A_pp=80.404,T=49),dict(A_pp=80.406,T=197)])['T']==197
    assert choose_v([dict(A_pp=80.,migration=1.,grid_index=0),dict(A_pp=80.5,migration=2.,grid_index=1)])['grid_index']==1
    assert choose_v([dict(A_pp=80.1,migration=1.,grid_index=0),dict(A_pp=80.5,migration=2.,grid_index=1)])['grid_index']==0
    assert avg([None,None]) is None and avg([None,2.])==2.
    rows=[dict(arm='TR',mobility='M1',N=n,trace=f'{n}-{i}',unit=f'{n}-{i}-L5',rep=rep,
               windows={'full':dict(hbar=None if n==400 else 2.),'start':dict(hbar=1.),'end':dict(hbar=3.)},clusters_mean=1.)
          for n in (100,200,400) for i in range(2) for rep in (1,2)]
    h=hop_panel(rows,'hbar','full','TR','M1')
    assert h['equal_weight']['D'] is None and h['by_N']['100']['D']==2.
    d=hop_panel(rows,'hbar','drift','TR','M1',drift=True)
    assert d['equal_weight']['D']==2.
    from unittest.mock import patch
    q49=Path('/synthetic/q49')
    with patch.object(Path,'is_dir',return_value=False), patch(__name__+'.append_log') as logged, patch(__name__+'.jload') as read:
        missing=read_q49_description([],q49)
        assert missing['status']=='skipped_missing_directory' and missing['comparisons'] is None
        logged.assert_called_once(); assert '其他开发读数照常输出' in logged.call_args.args[0]
        read.assert_not_called()
    fake=[dict(unit=f'dev-synthetic-{i}',trace=f'trace-{i}',arm='W1',N=100,L=5,U=10,H=2,
               mobility='M1',family='synthetic',d=8,readings=dict(A_pp=60.+10*i)) for i in range(2)]
    with patch.object(Path,'is_dir',return_value=True), patch(__name__+'.append_log') as logged, patch(__name__+'.jload',side_effect=[dict(summary=dict(A_node=.5)),dict(summary=dict(A_node=.6))]) as read:
        present=read_q49_description(fake,q49)
        assert present['status']=='read' and present['comparisons']['M1']['equal_weight']['D']==10.
        assert read.call_count==2; logged.assert_not_called()
    print('READ_SYNTHETIC_OK cases=16')


def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='cmd',required=True)
    sub.add_parser('selftest')
    for cmd in ('select','read-dev','time-trial'):
        p=sub.add_parser(cmd); p.add_argument('--raw',type=Path,required=True)
        if cmd=='read-dev': p.add_argument('--q49',type=Path,required=True)
    p=sub.add_parser('read'); p.add_argument('--raw',type=Path,default=HERE/'server_pull/all/raw/srv_formal')
    p.add_argument('--q50',type=Path,default=ROOT/'Q50_补充测试_对手加修复与部件消融/server_pull/all/raw/srv_formal')
    p.add_argument('--extra',type=Path,default=ROOT/'Q50_补充测试_对手加修复与部件消融/server_pull/formal_R_M1/all/raw/srv_formal_R_M1')
    p.add_argument('--q54',type=Path,default=ROOT/'Q54_统一测试集补跑/server_pull/all/raw/srv_formal')
    p.add_argument('--hops',type=Path,default=HERE/'server_pull/all/summary/hops_runs.jsonl.gz')
    a=ap.parse_args()
    if a.cmd=='selftest': selftest(); return
    a.raw=HERE/a.raw
    if a.cmd=='select': select(a.raw)
    elif a.cmd=='read-dev': read_dev(a.raw,a.q49)
    elif a.cmd=='time-trial': time_trial(a.raw)
    else: readout(a)


if __name__=='__main__': main()
