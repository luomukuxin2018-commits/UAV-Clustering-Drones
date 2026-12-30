"""Hold a submitted offer and old memberships fixed, change only the evaluation graph.
No service-time claim is inferred from a single-decision comparison."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from measures import *
import psutil
from concurrent.futures import ProcessPoolExecutor
def score(g,ev,free,old,new,pieces,when):
    s0=g.tally(g.refresh(old))[0];s1=g.tally(g.refresh(new))[0]
    d=Counter()
    for k,a,b in pieces:
        l=g.tally(g.refresh(a))[0];r=g.tally(g.refresh(b))[0]
        bad=[gg for gg in b if gg not in free and g.heads(gg)[0] is None]
        real=[gg for gg in b if gg not in free]
        d['parts']+=1;d['new_real']+=len(real);d['unfit']+=len(bad)
        d['invalid']+=int(bool(bad));d['would_reduce']+=int(r<l)
        d['accepted']+=int(not bad and r>=l)
        d['strict_gain']+=(r-l) if not bad and r>=l else 0
        d['rescue_gain']+=max(r-l,0) if bad else 0
        d['one_bad_parts']+=int(len(bad)==1)
        d['invalid_size']+=sum(not g.lo<=len(gg)<=g.hi for gg in bad)
        if bad:
            d['otherwise_legal_nodes']+=r
            d['invalid_volume']+=sum(map(len,b))
        if when=='due':
            row=next(r0 for r0 in ev['decisions'] if r0['leader']==k)
            assert (row['score_old'],row['score_new'],row['accepted'])==(l,r,not bad and r>=l)
    return dict(old_covered=s0,offered_covered=s1,any_bad=int(d['invalid']>0),
               strictly_improves=int(d['strict_gain']>0),can_rescue=int(d['rescue_gain']>0),
               **{k:d[k] for k in 'parts new_real unfit invalid would_reduce accepted strict_gain rescue_gain one_bad_parts invalid_size otherwise_legal_nodes invalid_volume'.split()})
def run(e):
    unit=e['unit'];g=Graph(e)
    out=[];splits=[];case=[]
    for path,run in [(S/'raw/long'/unit/'TRrs_strong.json.gz','main'),(S/'diagnostics/raw/long'/unit/'TRrs_strict.json.gz','repeat')]:
        j=read(path);calls={x['id']:x for x in j['calls']}
        launch={x['task']:x for x in j['launches']}
        by=defaultdict(list);by_split=defaultdict(list)
        for ev in j['installs']:
            a=ev['launch'];b=ev['t'];k=ev['kind']
            if not 301<=b<=900:continue
            if k=='split':
                by_split[a].append(ev);continue
            c=calls[ev['task']]
            old=labels(ev['old']);new=labels(ev['candidate'])
            assert old.keys()==labels([(v,h) for i,v,h,p,x in launch[ev['task']]['state']]).keys()
            free={(v,) for v in c['free']}
            assert all(len(v)>1 for v in new.keys()-free)
            data=(ev,free,old,new,scopes(old,new))
            for phase,t in [('launch',a),('plus1',a+1),('due',b)]:
                by[t].append((phase,data))
            if k=='rebuild':
                for lag in [2,3,5,10]:by[a+lag].append((f'plus{lag}',data))
        for t in sorted(by):
            g.set_tick(t,'strong')
            for phase,data in by[t]:
                ev=data[0]
                out.append(dict(unit=unit,family=e['family'],history=run,kind=ev['kind'],task=ev['task'],
                  launch=ev['launch'],due=ev['t'],delay=ev['t']-ev['launch'],time=t,phase=phase,
                  on_launch=int(ev['launch']>=301),inside10=int(301<=ev['launch']<=890),
                  **score(g,*data,phase)))
        # Reconstruct dropped UAVs from the launch graph, including singleton remnants.
        for t,events in by_split.items():
            g.set_tick(t,'strong')
            _,cc=connected_components(g.adj,directed=False)
            small=set(np.flatnonzero(np.bincount(cc)[cc]<g.lo))
            for ev in events:
                for d in ev['decisions']:
                    (grp,h),=d['old'];trim=tuple(v for v in grp if v not in small)
                    dropped=set(grp)&small
                    assert dropped and trim and not d['accepted']
                    invalid={tuple(k):v for k,v in d['invalid']}
                    assert all((v,) in invalid for v in dropped)
                    why=invalid.get(trim,'loses' if d['score_new']<d['score_old'] else 'singleton_only')
                    splits.append(dict(unit=unit,history=run,t=t,due=ev['t'],leader=d['leader'],reason=why,
                                   removed=len(dropped),remain=len(trim),delta=d['score_new']-d['score_old']))
        case.append(dict(unit=unit,history=run,rebuild_launch=sum(c['kind']=='rebuild' and 301<=c['t_launch']<=900 for c in calls.values()),
            rebuild_due=sum(c['kind']=='rebuild' and 301<=(c['resolved_at'] or 0)<=900 for c in calls.values())))
    return out,splits,case
def summarize(out):
    def values(z):
        a=Counter()
        for r in z:
            for k in list(r)[11:]:a[k]+=r[k]
        return dict(n=len(z),**dict(a))
    allrows=[]
    for path in ['main','repeat']:
        for k in ['rebuild','local']:
            rows0=[r for r in out if r['history']==path and r['kind']==k]
            for sample,fil,phases in [('due_window',lambda x:True,['launch','plus1','due']),
                ('on_only',lambda x:x['on_launch'],['launch','plus1','due']),
                ('delay_gt1',lambda x:x['on_launch'] and x['delay']>1,['launch','plus1','due']),
                ('inside10',lambda x:x['inside10'],['launch','plus1','plus2','plus3','plus5','plus10','due'])]:
                for phase in phases:
                    z=[r for r in rows0 if r['phase']==phase and fil(r)]
                    if z:allrows.append(dict(history=path,kind=k,sample=sample,phase=phase,**values(z)))
    table('offer_summary.csv',allrows)
if __name__=='__main__':
    psutil.Process().cpu_affinity([12,13])
    offers=[];split=[];events=[]
    with ProcessPoolExecutor(2) as pool:
        for q,w,z in pool.map(run,read(D/'design.json')['cases']):
            offers+=q;split+=w;events+=z;print(z,flush=True)
    table('offer_scores.csv',offers);table('split_causes.csv',split);table('rebuild_tasks.csv',events)
    summarize(offers)
