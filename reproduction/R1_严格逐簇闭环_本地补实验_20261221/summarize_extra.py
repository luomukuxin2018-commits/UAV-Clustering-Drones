"""Keep the exploratory data separate. Rebuild outcomes with the primary scoring procedure."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score import *
from stalls import stagnant
from aggregate import estimates
from episodes import attempts
T=D/'diagnostics'
def process(e):
    graph=Graph(e);u=e['unit'];dest=T/'raw'/'long'/u
    assert graph.hashes['strong']==read(dest/'topology.json.gz')['strong']
    z=[]
    for a in e['arms']:
        seen={};prior={}
        for mode in e['order'][a]:
            rec=score(e,a,mode,graph,seen,prior,extra=True)
            raw=read(dest/(a+'_'+mode+'.json.gz'))
            rec['stagnant']=stagnant(raw,u,'supplement')
            if a=='TRrs':rec['splits']=dict(unit=u,mode=mode,**attempts(raw))
            del raw
            z.append(rec)
    save('diagnostics/checked/'+u+'.json',z)
    return u
def main():
    q=read(T/'design.json')['entries']
    (T/'checked').mkdir(exist_ok=True)
    psutil.Process().cpu_affinity([6,7,8,9])
    pending=list(q)
    with ProcessPoolExecutor(4) as pool:
        jobs=[]
        while pending or jobs:
            for f in list(jobs):
                if f.done():print('checked',f.result(),flush=True);jobs.remove(f)
            for e in list(pending):
                if (T/'checked'/(e['unit']+'.json')).exists():pending.remove(e);continue
                if (T/'raw/long'/e['unit']/'complete.json').exists():
                    jobs.append(pool.submit(process,e));pending.remove(e)
            if pending or jobs:time.sleep(3)
    r=[v for e in q for v in read(T/'checked'/(e['unit']+'.json'))]
    for k in ['units','stagnant','splits']:table('diagnostics/'+k+'.csv',[a[k] for a in r if k in a])
    for k in ['gate','divergence','windows']:table('diagnostics/'+k+'.csv',[item for a in r for item in a[k]])
    w={(x['unit'],x['arm'],x['mode'],x['phase']):x for a in r for x in a['windows']}
    assert len(r)==18 and len(w)==18*len(LONG)
    assert not sum(a['units']['new_illegal'] for a in r)
    mainrows={(x['unit'],x['arm'],x['phase']):x for e in q for s in read(D/'checked'/(e['unit']+'.json')) for x in s['windows'] if x['profile']=='strong'}
    pp=[];eff=[]
    for phase in LONG:
        for e in q:
            u=e['unit'];stats=dict(unit=u,family=e['family'],phase=phase)
            for k in ['A','migration','outside','hop','rebuilds','wall_s']:
                t,l,d=[w[u,a,m,phase][k] for a,m in [('TRrs','strict'),('LRc','strict'),('TRrs','detach')]]
                p,o=[mainrows[u,a,phase][k] for a in ['TRrs','LRc']]
                for key,v in dict(TRrs=t,LRc=l,detach=d,strict_gap=t-l,detach_gap=d-l,detach_change=d-t,
                                  TRrs_remeasure=t-p,LRc_remeasure=l-o).items():stats[k+'_'+key]=v
            pp.append(stats)
        for result in estimates(pp[-6:],list(stats)[3:],['family']):eff.append(dict(phase=phase,**result))
    table('diagnostics/pairs.csv',pp);table('diagnostics/effects.csv',eff)
    diffs=[]
    for p in sorted((T/'raw/long').glob('M2*')):
        for arm in ['TRrs','LRc']:
            a=read(D/'raw/long'/p.name/(arm+'_strong.json.gz'));b=read(p/(arm+'_strict.json.gz'))
            ix=[i+1 for i,(x,y) in enumerate(zip(a['frames'],b['frames'],strict=True)) if x!=y]
            diffs.append(dict(unit=p.name,arm=arm,first_change=min(ix) if ix else 0,different=len(ix)))
    table('diagnostics/strict_remeasurement.csv',diffs)
    print('extra checks complete')
if __name__=='__main__':main()
