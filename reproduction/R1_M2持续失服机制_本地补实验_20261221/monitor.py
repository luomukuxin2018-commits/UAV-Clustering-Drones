"""Verify candidate gates and released rosters, then score the 600 on-steps and transition windows."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from measures import *
import psutil,time
from concurrent.futures import ProcessPoolExecutor
WINDOWS={'pre':(1,300),'on':(301,900),'activation':(301,330),'rest':(331,900),'early':(301,600),'late':(601,900),'off':(901,930)}
COUNTERS='launched cancelled failed surrendered late finish pass_any all_rejected parts rejected bad gain_no_bad rescued freed gain_now new'.split()
def streak(x):return max((len(list(g)) for yes,g in itertools.groupby(x) if yes),default=0)
def gate(arm,t,call,frame,ev,g,cnt):
    assert labels(ev['old'])==frame and labels(call['proposal'])==labels(ev['candidate'])
    raw=labels(call['proposal']);assert members(raw)==members(frame)
    free={(v,) for v in call['free']};assert free<=raw.keys()
    orig=g.refresh(frame);new={group:orig.get(group,h if g.heads(group)[0] is None else g.heads(group)[0]) for group,h in raw.items()}
    assert labels(ev['scored_old'])==orig and labels(ev['scored_new'])==new
    out=orig.copy();n=0
    eligible=call['t_launch']>=301 and ((ev['kind']=='local' and arm=='00L') or (ev['kind']=='rebuild' and arm[2]=='1'))
    for (k,a,b),v in zip(scopes(orig,new),ev['decisions'],strict=True):
        assert labels(v['old'])==a and labels(v['candidate'])==b and v['leader']==k
        s0=g.tally(a)[0];s1=g.tally(b)[0]
        bad={group for group,h in b.items() if group not in free and h not in g.heads(group)[1]}
        assert {tuple(group) for group,why in v['invalid']}==bad
        can=eligible and bool(bad) and s1>s0
        ok=(not bad and s1>=s0) or can
        assert (s0,s1,can,ok)==(v['score_old'],v['score_new'],v['rescued'],v['accepted'])
        lost=members(bad) if can else set()
        assert sorted(lost)==v['masked']
        cnt['parts']+=1;cnt['bad']+=int(bool(bad));cnt['rejected']+=int(not ok)
        cnt['gain_no_bad']+=int(not bad and s1>s0)
        cnt['rescued']+=int(can);cnt['freed']+=len(lost)
        if ok:
            n+=1
            for group in a:del out[group]
            for group,h in b.items():
                if group in bad:
                    for i in group:out[(i,)]=i
                else:out[group]=h
            cnt['gain_now']+=s1-s0
            cnt['new']+=sum(len(x)>1 and x not in bad for x in b)
    dec=ev['decisions']
    status='noop' if not dec else 'rejected' if n==0 else 'installed' if n==len(dec) else 'partial'
    assert out==labels(ev['output']) and status==ev['outcome']==call['outcome']
    cnt['finish']+=1;cnt['pass_any']+=int(n>0);cnt['all_rejected']+=int(status=='rejected')
    return out
def verify(e,arm):
    name=e['unit'];j=read(D/'raw'/name/(arm+'.json.gz'));g=Graph(e)
    assert j['trace']==e['trace_sha256'] and j['unit']==name and j['arm']==arm and j['start']==e['start_sha256']
    assert labels(j['initial'])==g.init and len(j['frames'])==len(j['served'])==len(j['accounting'])==931
    hist=read(S/'raw/long'/name/'TRrs_strong.json.gz')
    assert j['frames'][:300]==hist['frames'][:300] and j['served'][:300]==hist['served'][:300]
    if arm=='000':assert j['frames']==hist['frames'][:931] and j['served']==hist['served'][:931]
    stats=defaultdict(Counter);launches=defaultdict(list);arrivals=defaultdict(list);held={};active={}
    calls={x['id']:x for x in j['calls']}
    assert len(calls)==len(j['calls'])==len(j['launches'])
    for x in j['launches']:launches[x['t']].append(x)
    for x in j['installs']:arrivals[x['t']].append(x)
    busy=0;rb={x['t_launch'] for x in j['calls'] if x['kind']=='rebuild'}
    for x in j['calls']:
        uid=x['id'];k=x['kind'];t=x['t_launch'];due=x['t_release']
        delay=1 if k=='rebuild' and t>=301 and arm[1]=='1' else max(1,math.ceil(x['v_s']))
        assert due==(max(t,busy) if k=='local' else t)+delay
        if k!='split':busy=due
        if x['cancelled_at'] is not None:
            assert t<=x['cancelled_at']<due and x['cancelled_at'] in rb and x['outcome']=='cancelled'
        elif due>931:assert x['outcome']=='censored'
        else:assert x['resolved_at']==due
        if t<301:assert x['source']=='frozen'
        s=stats[t,k];s['launched']+=1;s['cancelled']+=int(x['outcome']=='cancelled');s['failed']+=int(x['outcome']=='failed')
        s['late']+=int(due-t>1);s['surrendered']+=int(x['outcome']=='censored')
        s['wait']+=due-t;s['wall']+=x['wall_s'];s['livebusy']+=min(x['cancelled_at'] or due,932)-t
    current=pad(g.init,400);settled=set();steps=[];new_count=0;heads_changed=0;prior=g.init
    for t in range(1,932):
        g.set_tick(t,'strong')
        for ev in arrivals[t]:
            uid=ev['task'];c=calls[uid];k=c['kind']
            assert c['kind']==ev['kind'] and c['t_launch']==ev['launch'] and c['t_release']==t and uid not in settled
            settled.add(uid)
            scope={u:current[u] for u in active[uid]}
            result=gate(arm,t,c,scope,ev,g,stats[t,k])
            for group in scope:del current[group]
            current.update(result)
        current=g.refresh(current);actual=labels(j['frames'][t-1])
        assert pad(actual,400)==current
        for group,h in actual.items():
            assert len(group)>1
            if group not in prior:
                new_count+=1;assert h in g.heads(group)[1]
            elif h!=prior[group]:
                heads_changed+=1;assert h in g.heads(group)[1]
        data=g.tally(actual);assert data[0]==j['served'][t-1] and data[1]==data[3]==0
        moves=migration(prior,actual) if t>1 else (0,0,0,0)
        changed=int(prior.keys()!=actual.keys());prior=actual
        account=j['accounting'][t-1]
        assert account['t']==t
        steps.append([*data,*moves,changed,account['rb_inflight'],account['locked_uavs'],account['n_skip_locked'],account['n_gated_regions'],account['n_damaged']])
        held={i:dt for i,dt in held.items() if dt>t}
        for l in launches[t]:
            uid=l['task'];c=calls[uid];k=c['kind']
            assert uid not in active and k==l['kind'] and t==c['t_launch']
            frame=labels([(a,h) for i,a,h,p,q in l['state']]);active[uid]=set(frame)
            assert frame.items()<=current.items()
            for i,a,h,p,q in l['state']:assert bool(p)==(len(a)==1) and not q
            if k=='rebuild':assert frame==current
            if k=='split':
                assert not (t>=301 and arm=='N00')
                _,cc=connected_components(g.adj,directed=False)
                small=set(np.flatnonzero(np.bincount(cc)[cc]<8))
                expected=set();dropped=set()
                for a in frame:
                    cut=set(a)&small;rest=set(a)-small
                    assert cut and rest
                    dropped|=cut;expected.add(tuple(sorted(rest)));expected.update((i,) for i in cut)
                assert set(labels(c['proposal']))==expected
                assert c['free']==(sorted(dropped) if t>=301 and arm[0]=='1' else [])
            elif c['proposal'] is not None:
                assert c['free']==sorted(group[0] for group,h in c['proposal'] if len(group)==1)
            vs=members(frame)
            if c['proposal'] is not None:assert members(labels(c['proposal']))==vs
            assert not vs&held.keys()
            held.update(dict.fromkeys(vs,c['cancelled_at'] or c['t_release']))
    assert len(calls)==len(active) and settled=={x['id'] for x in j['calls'] if x['outcome'] in ['installed','partial','rejected','noop']}
    assert sum(x['new'] for x in stats.values())==new_count
    arr=np.array(steps);windows=[];tasks=[];meta=dict(unit=name,family=e['family'],block=e['block'],arm=arm)
    for phase,(lo,hi) in WINDOWS.items():
        sub=arr[lo-1:hi];v=sub[:,0]/4;trans=arr[max(1,lo-1):hi]
        key=dict(**meta,phase=phase)
        first=next((i for i in range(lo,hi-8) if min(j['served'][i-1:i+9])>=320),0)
        windows.append(dict(**key,A=v.mean(),low=int(sum(v<50)),zero=int(sum(v==0)),low_streak=streak(v<50),
             zero_streak=streak(v==0),below80=int(sum(v<80)),stable10_wait=first-lo if first else hi-lo+1,
             changed=int(sub[:,9].sum()),frozen=streak(sub[:,9]==0),hop=sub[:,2].mean()/4,outside=sub[:,4].mean()/4,
             migration=trans[:,5].mean(),join=trans[:,6].mean(),leave=trans[:,7].mean(),head=trans[:,8].mean(),
             reblocking=int(sub[:,10].sum()),locked=sub[:,11].mean(),skip=int(sub[:,12].sum()),gated=int(sub[:,13].sum()),
             wall=sum(s['wall'] for (t,k),s in stats.items() if lo<=t<=hi)))
        for kind in ['rebuild','split','local']:
            s=sum((cnt for (t,k),cnt in stats.items() if lo<=t<=hi and k==kind),Counter())
            tasks.append(dict(**key,kind=kind,**{k:s[k] for k in COUNTERS+['wall','wait','livebusy']}))
    def ev(x):
        return [x['t_launch'],x['kind'],x['source'],x['source_task'],x['key'],
                hashlib.sha256(json.dumps([x[k] for k in ('proposal','v_s','cpu_s','wall_s','returned_stage')]).encode()).hexdigest()]
    save('checked/'+name+'_'+arm+'.json',dict(windows=windows,tasks=tasks,served=j['served'],keyed={u:ev(c) for u,c in calls.items()},
        counts=dict(**meta,frames=len(steps),new_real=new_count,changed_heads=heads_changed,calls=len(calls),
          settled=len(settled),novel=j['novel_solver_runs'],parts=sum(s['parts'] for s in stats.values()),
          invalid_installs=0,frozen=sum(c['source']=='frozen' for c in calls.values()),shared=sum(c['source'] not in ['frozen',arm] for c in calls.values()))))
    return name,arm
if __name__=='__main__':
    psutil.Process().cpu_affinity([12,13])
    (D/'checked').mkdir(exist_ok=True)
    j=read(D/'design.json');pending=[(e,a) for e in j['cases'] for a in j['arms']]
    with ProcessPoolExecutor(2) as pool:
        jobs=[]
        while pending or jobs:
            for f in list(jobs):
                if f.done():print('verified',f.result(),flush=True);jobs.remove(f)
            for e,a in list(pending):
                if (D/'checked'/(e['unit']+'_'+a+'.json')).exists():pending.remove((e,a));continue
                if (D/'raw'/e['unit']/(a+'.json.gz')).exists():
                    jobs.append(pool.submit(verify,e,a));pending.remove((e,a))
            if pending or jobs:time.sleep(4)
    print('complete')
