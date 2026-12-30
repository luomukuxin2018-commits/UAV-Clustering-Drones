"""Q64 aggregate-only test readout. No layout, constraint or unit values are printed."""
import argparse, gzip, hashlib, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0,str(HERE)); sys.path.insert(0,str(ROOT))
from q41lib import selection_check, units, manifest
CFG = json.loads((HERE/'config.json').read_text(encoding='utf-8'))
BOOT_NS, BOOT_N = CFG['boot_ns'], 10000
ARMS = tuple(CFG['arms'])
OWN=('O1','O2','O3','V')
E6=[('TR',a) for a in ('O1s','O2s','O3s','Vs','LRc','R0')]+[(a+'s',a) for a in OWN]
E3=[('TRrs','TR')]; PAIRS=E6+E3
SHARED = ('A_pp','T','T_over_300','changed_per_tick','controller.M','unserved_small_pp',
          'unserved_large_pp','unserved_hop_pp','unserved_off_pp','launches','delay_total')


def boot_seed(name): return int.from_bytes(hashlib.sha256(json.dumps([BOOT_NS, name]).encode()).digest()[:8], 'big')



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



def equal_weight(traces,name,diff):
    values=by_size(traces,(lambda a,b:b-a) if diff else (lambda a,b:a))
    draws=boot(values,name)
    return dict(D=float(np.mean([np.mean(v) for v in values.values()])),
                lo=float(np.quantile(draws,.025)),hi=float(np.quantile(draws,.975)),
                n_traces={str(n):len(v) for n,v in values.items()})



def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()



def jload(path):
    p = Path(path)
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix == '.gz' else p.read_bytes())



def statement(row):
    if row['lo'] > 0: return '高于'
    if row['hi'] < 0: return '低于'
    return '分不出'



def save(name, out):
    p = HERE/name; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf-8')



def setting_estimate(traces,name,diff):
    grouped=defaultdict(list)
    for tid in sorted(traces):
        t=traces[tid]
        grouped[(t['N'],t['setting'])].append(float(np.mean([b-a if diff else a for a,b in t['units'].values()])))
    artificial={f'{i:06d}':dict(N=n,units={'setting':(0.,float(np.mean(v)))})
                for i,((n,setting),v) in enumerate(sorted(grouped.items()))}
    out=equal_weight(artificial,name+'-setting',True)
    out['n_settings']=out.pop('n_traces')
    return out


def panel(traces,name,diff=False,ci=True,words=False,setting=False):
    def estimate(ts,label):
        if ci: out=equal_weight(ts,label,diff)
        else:
            values=by_size(ts,(lambda a,b:b-a) if diff else (lambda a,b:a))
            out=dict(D=float(np.mean([np.mean(v) for v in values.values()])))
        if words: out['statement']=statement(out)
        if setting: out['setting_description']=setting_estimate(ts,label,diff)
        return out
    return dict(equal_weight=estimate(traces,name),by_N={str(n):estimate({t:v for t,v in traces.items() if v['N']==n},name+f'-N{n}') for n in sorted({v['N'] for v in traces.values()})})


def trace_pairs(recs, key, arm, other=None):
    idx = {(r['unit'], r['arm']): r for r in recs}; out = defaultdict(dict)
    for r in recs:
        if r['arm'] != arm: continue
        a = r['readings'][key]
        b = a if other is None else idx[r['unit'], other]['readings'][key]
        t = out[r['mobility']].setdefault(r['trace'], dict(N=r['N'], setting=(r['family'],r['d']), units={}))
        t['units'][f"L{r['L']}U{r['U']}H{r['H']}"] = (a, b)
    return out


def planned_units():
    rows=manifest()['rows']
    return {u:next(r for r in rows if r['id']==u.rsplit('-L',1)[0]) for u in units()}


def comparisons(recs, pairs, key='A_pp', words=True):
    return {a+'-'+b: {m: panel(ts, f'{key}-{a}-{b}-{m}-W', diff=True, words=words and key == 'A_pp',setting=key=='A_pp')
                      for m, ts in trace_pairs(recs, key, b, a).items()} for a,b in pairs}


def run_readings(r,calls):
    s=r['summary']; rival=r['arm'] in OWN+('O1s','O2s','O3s','Vs','LRc')
    total=sum(c['v_s'] if rival else c['wall_s'] for c in calls)
    waits=sum(c['delay'] if rival else c['t_release']-c['t_launch'] for c in calls)
    return dict(A_pp=100*s['A_node'],T=total,T_over_300=total/300,
                changed_per_tick=s['changed_per_tick'],**{'controller.M':r['controller']['M']},
                **{'unserved_'+k+'_pp':100*s['why'][k] for k in ('small','large','hop','off')},
                launches=len(calls),delay_total=waits)


def load_unit(raw, uid):
    part = jload(raw/uid/'start_GL/partition.json')
    sinfo = jload(raw/uid/'start_GL/start.json')
    start_sha = sha(raw/uid/'start_GL/partition.json')
    assert start_sha == sinfo['partition_sha256']
    records = []
    base = raw/uid/'TRW_r1/archive.npz'
    with np.load(base) as a:
        cid, head = a['cid'][1].copy(), a['head'][1].copy()
    expected_cid = np.full(len(cid), -1)
    expected_head = np.full(len(cid), -1)
    for i,(g,h) in enumerate(zip(part['groups'],part['heads'])):
        expected_cid[g], expected_head[g] = i,h
    assert np.array_equal(cid,expected_cid) and np.array_equal(head,expected_head)
    for arm in ARMS:
        d = raw/uid/(arm+'W_r1')
        r = jload(d/'result.json'); committed = jload(d/'committed.json')
        assert committed['unit'] == r['unit'] == uid and r['arm'] == arm
        if arm not in OWN:
            assert r['start']['partition_sha256'] == start_sha
            with np.load(d/'archive.npz') as a:
                assert np.array_equal(a['cid'][1],cid) and np.array_equal(a['head'][1],head)
        records.append(dict(**{k:r[k] for k in ('unit','arm','trace','N','mobility','family','d','L','U','H','t_first','t_last')},
                            readings=run_readings(r,jload(d/'calls.json.gz'))))
    return records


def load_all(raw, unit_rows):
    timing=jload(HERE/'server_pull/all/checks/read_timing.json')
    if timing['projected_seconds'] <= 1800:
        return [r for uid in sorted(unit_rows) for r in load_unit(raw,uid)]
    import subprocess
    import time
    todo=list(sorted(unit_rows)); active=[]; finished=[]
    parts=HERE/'summary/read_parts'; parts.mkdir(parents=True)
    while todo or active:
        while todo and len(active)<14:
            uid=todo.pop(0)
            err=(parts/(uid+'.stderr')).open('w',encoding='utf-8')
            cmd=[sys.executable,'-I','-B','-X','utf8',str(Path(__file__).resolve()),'read-unit',
                 '--raw',str(raw),'--unit',uid]
            active.append((uid,subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.DEVNULL,stderr=err),err))
        for uid,p,err in list(active):
            rc=p.poll()
            if rc is None: continue
            err.close(); finished.append(dict(unit=uid,returncode=rc))
            save('summary/read_processes.json',finished)
            if rc: raise SystemExit(rc)
            active.remove((uid,p,err))
        if active: time.sleep(.1)
    return [r for uid in sorted(unit_rows) for r in jload(parts/(uid+'.json'))]


def e3_decision(comparisons):
    m1=comparisons['TRrs-TR']['M1']['equal_weight']['lo']
    m2=comparisons['TRrs-TR']['M2']['equal_weight']['lo']
    return dict(M2_positive=m2>0,M1_noninferior=m1>-.10,confirmed=m2>0 and m1>-.10,
                conclusion='TR′ 在新测试批上优于 TR' if m2>0 and m1>-.10 else '没有在新测试批上得到确认，方法保持 TR')


def readout(raw):
    selection_check(); raw=HERE/raw; unit_rows=planned_units()
    assert raw.resolve()==(HERE/'server_pull/all/raw/srv_test').resolve()
    plan=jload(raw/'plan.json'); launch=jload(raw/'launch_summary.json')
    expected={(u,a+'W',1) for u in unit_rows for a in ARMS}
    assert {(t['unit'],t['run'],t['rep']) for t in plan['tasks']}==expected and len(plan['tasks'])==7830
    assert plan['phase']=='test' and launch['exit_code']==0 and launch['runs_done']==launch['total']==7830
    assert not any(launch[k] for k in ('voids','missing','failures','unjudged','stopped','start_gate'))
    assert jload(raw/'hash_check.json')['passed']
    recs=load_all(raw,unit_rows)
    assert len(recs)==7830 and all(r['t_first']==1 and r['t_last']==300 for r in recs)
    levels={a:{m:panel(ts,f'A_pp-{a}-{m}',ci=False) for m,ts in trace_pairs(recs,'A_pp',a).items()} for a in ARMS}
    secondary={a:{m:{key:panel(trace_pairs(recs,key,a)[m],f'{key}-{a}-{m}',ci=False) for key in SHARED[1:]} for m in ('M1','M2')} for a in ARMS}
    waits={}
    for a in ARMS:
        waits[a]={}
        for m in ('M1','M2'):
            cells=secondary[a][m]
            rates={n:cells['delay_total']['by_N'][n]['D']/cells['launches']['by_N'][n]['D']
                   if cells['launches']['by_N'][n]['D'] else None for n in ('100','200','400')}
            waits[a][m]=dict(by_N=rates,equal_weight=sum(rates.values())/3 if all(x is not None for x in rates.values()) else None)
    cmp=comparisons(recs,PAIRS)
    statements=[dict(group='E3' if pair=='TRrs-TR' else 'E6',comparison=pair,mobility=m,size=n,**cell)
                for pair,mobs in cmp.items() for m,p in mobs.items() for n,cell in [('equal_weight',p['equal_weight']),*p['by_N'].items()]]
    assert sum(r['group']=='E6' for r in statements)==80 and sum(r['group']=='E3' for r in statements)==8
    out=dict(runs=7830,units=522,arms=list(ARMS),scope='Q64 新测试批，仅按运动和规模汇总',
             uncertainty='单项 95% 区间，不做整体错误率控制。setting_description 仅作描述，不参与判定。',
             selections=CFG['selections'],C3_same_start_units=522,levels=levels,secondary=secondary,mean_delay=waits,
             comparisons=cmp,secondary_comparisons={k:comparisons(recs,PAIRS,k,words=False) for k in SHARED[1:]},
             statements=statements,E3=e3_decision(cmp),sources=dict(config_sha256=sha(HERE/'config.json'),reader_sha256=sha(__file__),plan_sha256=sha(raw/'plan.json')))
    save('summary/q64.json',out)
    print('SUMMARY_OK runs',len(recs),'C3_OK',522,'statements',len(statements))


def time_trial(raw):
    import time
    raw=HERE/raw
    selected=sorted({t['unit'] for t in jload(raw/'plan.json')['tasks'] if t['N']==100})
    start=time.perf_counter(); records=[r for u in selected for r in load_unit(raw,u)]
    for key in SHARED:
        for a,b in PAIRS:
            for m,ts in trace_pairs(records,key,b,a).items():
                boot(by_size(ts,lambda x,y:y-x),f'trial-time-{key}-{a}-{b}-{m}')
    seconds=time.perf_counter()-start
    save('checks/read_timing.json',dict(units=2,seconds=seconds,projected_seconds=seconds/2*522))
    print('READ_TIMING_OK units',len(selected))


def selftest():
    selection_check()
    ts={f'{n}-{j}':dict(N=n,setting=('synthetic',j//2),units={str(k):(n/100+j+k,n/100+j+k+2) for k in range(3)}) for n in (100,200,400) for j in range(4)}
    e=equal_weight(ts,'known',True); assert abs(e['D']-2)<1e-12
    assert e['lo']==e['hi']==2
    assert e==equal_weight(ts,'known',True)
    for lo,hi,word in ((0,1,'分不出'),(-1,0,'分不出'),(.1,1,'高于'),(-1,-.1,'低于')):
        assert statement(dict(lo=lo,hi=hi))==word
    p=panel(ts,'sign',diff=True,words=True,setting=True)
    assert p['equal_weight']['D']==2 and p['equal_weight']['statement']=='高于'
    assert p['equal_weight']['setting_description']['D']==2
    assert p['equal_weight']['setting_description']['n_settings']=={'100':2,'200':2,'400':2}
    assert len(E6)==10 and len(E3)==1 and len(set(PAIRS))==11
    for m1,m2,yes in ((-.09,.01,True),(-.1,.01,False),(-.09,0,False),(-.11,.01,False)):
        d={'TRrs-TR':{m:dict(equal_weight=dict(lo=v)) for m,v in (('M1',m1),('M2',m2))}}
        assert e3_decision(d)['confirmed']==yes
    r=dict(arm='LRc',summary=dict(A_node=.8,changed_per_tick=2,why=dict(small=.1,large=0,hop=0,off=.1)),controller=dict(M=7))
    rd=run_readings(r,[dict(v_s=.2,delay=1),dict(v_s=1.2,delay=2)])
    assert rd['controller.M']==7 and rd['changed_per_tick']==2
    assert rd['T']==1.4 and rd['launches']==2 and rd['delay_total']==3
    print('READ_SYNTHETIC_OK cases=17 selections=2')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('cmd',choices=('read','selftest','time-trial','read-unit'))
    ap.add_argument('--raw'); ap.add_argument('--unit'); a=ap.parse_args()
    if a.cmd=='selftest': selftest()
    elif a.cmd=='time-trial': time_trial(a.raw)
    elif a.cmd=='read-unit': save('summary/read_parts/'+a.unit+'.json',load_unit(HERE/a.raw,a.unit))
    else: readout(a.raw)


if __name__=='__main__': main()


