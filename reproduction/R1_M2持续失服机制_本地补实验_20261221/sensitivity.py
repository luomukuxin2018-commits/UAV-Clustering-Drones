"""Re-measured strict anchor and its recovery arm. These are not new trajectories."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from aggregate import *
def main():
    cases=read(D/'design.json')['cases']
    stages=[];sources=[];checks=[]
    for sample in ('main','repeat'):
        root=D if sample=='main' else D/'retest'
        for e in cases:
            u=e['unit'];p=S/('raw/long' if sample=='main' else 'diagnostics/raw/long')/u
            hist=read(p/('TRrs_strong.json.gz' if sample=='main' else 'TRrs_strict.json.gz'))
            ref={c['id']:c for c in hist['calls']}
            lr=read(p/('LRc_strong.json.gz' if sample=='main' else 'LRc_strict.json.gz'))
            old=read(root/'checked'/(u+'_000.json'));a=read(root/'checked'/(u+'_001.json'))
            assert hist['served'][:931]==old['served']
            for q in (old,a):
                if sample=='repeat':
                    checks.append(q['counts'])
                    for uid,(t,k,src,tid,token,h) in q['keyed'].items():
                        if src=='frozen':
                            c=ref[tid]
                            assert t==c['t_launch'] and k==c['kind']
                            assert hashlib.sha256(json.dumps([c[x] for x in ['proposal','v_s','cpu_s','wall_s','returned_stage']]).encode()).hexdigest()==h
                        else:assert tid==uid and src=='001'
            lr_prev=labels(lr['frames'][299]);lr_m=[]
            for t in range(301,901):
                cur=labels(lr['frames'][t-1]);lr_m.append(migration(lr_prev,cur)[0]);lr_prev=cur
            first=next((event for event in hist['installs'] if event['kind']=='rebuild' and event['launch']>=301 and
                            any(d['invalid'] and d['score_new']>d['score_old'] for d in event['decisions'])),None)
            ix=next((i for i,(v,w) in enumerate(zip(old['served'],a['served'])) if v!=w),None)
            assert first is not None and ix+1==first['t']
            stages.append(dict(history=sample,unit=u,first_recovered=first['t'],earlier=old['served'][ix],
                               revised=a['served'][ix],task=first['task']))
            for b,c in zip(old['windows'],a['windows'],strict=True):
                assert b['phase']==c['phase']
                r=dict(unit=u,family=e['family'],phase=b['phase'],contrast=sample)
                for k in ['A','low','zero','migration','outside','low_streak','wall','hop','frozen']:
                    r.update({k+'_base':b[k],k+'_A':c[k],k+'_change':c[k]-b[k]})
                if b['phase']=='on':
                    r['A_minus_LRc']=c['A']-np.mean(lr['served'][300:900])/4
                    r['migration_minus_LRc']=c['migration']-np.mean(lr_m)
                sources.append(r)
    groups=defaultdict(list)
    for r in sources:groups[r['phase'],r['contrast']].append(r)
    table('retest/first_difference.csv',stages);table('retest/checks.csv',checks)
    subset=[r for r in sources if r['phase']=='on']
    table('retest/on_pairs.csv',subset)
    table('retest/effects.csv',[x for grp in groups.values() for x in dist(grp)])
    save('retest/counts.json',{k:sum(r[k] for r in checks) for k in list(checks[0])[4:]})
    for name in ['main','repeat']:
        q=[r for r in subset if r['contrast']==name]
        print(name,[(k,round(float(np.mean([r[k] for r in q])),4)) for k in list(q[0])[4:16]])
if __name__=='__main__':main()
