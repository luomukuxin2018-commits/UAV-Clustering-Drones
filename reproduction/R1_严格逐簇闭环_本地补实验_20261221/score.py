import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from measures import *
import time,psutil
from concurrent.futures import ProcessPoolExecutor
LONG={'all':(1,1200),'pre':(1,300),'on':(301,900),'on1':(301,600),'on2':(601,900),'post':(901,1200),
      'activation30':(301,330),'withdrawal30':(901,930),'rest_on':(331,900)}
COLUMNS='decisions accepted rejected ties has_invalid illegal_despite_net legal_but_loses bad_size bad_head accepted_bad bad_clusters bad_in_range real_added released'.split()
def score(e,arm,label,graph,seen,prior,extra=False):
    u=e['unit'];n=e['N'];lim=e['limit'];batch=e['batch']
    folder=(D/'diagnostics' if extra else D)/'raw'/batch/u
    match_limit=1200 if extra else 300
    j=read(folder/(arm+'_'+label+'.json.gz'))
    assert j['unit']==u and j['arm']==arm and j['cpu']==read(folder/'complete.json')['cpu']
    assert labels(j['initial'])==graph.init and j['constraint']==e['constraint']
    assert len(j['frames'])==len(j['served'])==lim
    mode=j['mode'];profile=j['profile']
    assert (mode,profile)==((label,'strong') if extra else (label,'short') if batch=='short' else ('strict',label))
    common=dict(batch=batch,unit=u,motion=e['motion'],N=n,family=e['family'],degree=e['degree'],block=e['block'],
                constraint='-'.join(map(str,e['constraint'])),arm=arm,mode=mode,profile=profile,cpu=j['cpu'])
    counts=defaultdict(Counter);calls={r['id']:r for r in j['calls']}
    assert len(calls)==len(j['calls'])==len(j['launches'])
    actions=defaultdict(list);starts=defaultdict(list)
    for row in j['installs']:actions[row['t']].append(row)
    for row in j['launches']:starts[row['t']].append(row)
    states={};held={};last=graph.init;pub=pad(last,n)
    new_real=bad_real=changed_heads=0;steps=[];settled=set();longest=rejected=0;denied_splits=0
    first_change=0;first_reject=0;last_seen=Counter()
    for t in range(1,lim+1):
        graph.set_tick(t,profile)
        if t==1:assert graph.tally(last)[0]==sum(map(len,last))
        refused=False
        for ev in actions[t]:
            uid=ev['task'];c=calls[uid];kind=c['kind']
            assert uid not in settled and ev['kind']==kind and t==c['resolved_at']==c['t_release']
            settled.add(uid)
            old={g:pub[g] for g in states[uid]}
            out=apply(graph,c,old,ev,mode,counts[kind])
            for g in old:del pub[g]
            pub.update(out)
            if ev['outcome']=='rejected':
                refused=True;denied_splits+=int(kind=='split')
                if not first_reject:first_reject=t
        rejected=rejected+1 if refused else 0;longest=max(longest,rejected)
        pub=graph.refresh(pub)
        now=labels(j['frames'][t-1]);assert pad(now,n)==pub
        inc=now.keys()-last.keys()
        if inc and not first_change:first_change=t
        new_real+=len(inc)
        for g in inc:
            if now[g] not in graph.heads(g)[1]:bad_real+=1
        for g in now.keys()&last.keys():
            if now[g]!=last[g]:
                if mode!='net':assert now[g] in graph.heads(g)[1]
                changed_heads+=1
        if mode!='net':assert bad_real==0 and all(len(g)>1 for g in now)
        data=graph.tally(now);assert data[0]==j['served'][t-1]
        moves=migration(last,now) if t>1 else (0,0,0,0)
        steps.append([*data,*moves])
        held={v:due for v,due in held.items() if due>t}
        for row in starts[t]:
            uid=row['task'];c=calls[uid];state=row['state'];kind=c['kind']
            assert t==c['t_launch'] and t<lim and uid not in states
            scope=labels([(g,h) for i,g,h,p,s in state])
            assert len({i for i,g,h,p,s in state})==len(state)
            if arm=='LRc':
                assert now==scope
                scope=pad(scope,n)
                assert c['free']==sorted(g[0] for g,h in c['proposal'] if len(g)==1)
            else:
                assert scope.items()<=pub.items()
                for i,g,h,p,s in state:
                    assert p==(tuple(g) not in now)
                    assert not s or mode=='net'
                if kind=='rebuild':assert scope==pub
                if kind=='split':
                    _,parts=connected_components(graph.adj,directed=False)
                    small=set(np.flatnonzero(np.bincount(parts)[parts]<graph.lo))
                    expected=set();dropped=set()
                    for g in scope:
                        out=set(g)&small;remain=set(g)-small
                        assert remain and out
                        expected.add(tuple(sorted(remain)))
                        expected.update((v,) for v in out);dropped|=out
                    assert set(labels(c['proposal']))==expected and c['free']==(sorted(dropped) if mode=='detach' else [])
                elif c['proposal'] is not None:
                    assert c['free']==sorted(g[0] for g,h in c['proposal'] if len(g)==1)
            if c['proposal'] is not None:
                p=labels(c['proposal']);assert members(p)==members(scope) and sum(map(len,p))==len(members(scope))
            assert not (held.keys()&members(scope))
            held.update(dict.fromkeys(members(scope),c['cancelled_at'] or c['t_release']))
            states[uid]=scope
            fingerprint=hashlib.sha256(json.dumps([t,graph.hashes[profile][t],state,c['seed'] if 'seed' in c else None,
                c['proposal'],c['wall_s'],c['cpu_s'],c['v_s'],row.get('next_id')],separators=(',',':')).encode()).hexdigest()
            if c['matched']:
                assert seen[c['key']]==(fingerprint,c['source']) and t<=match_limit
            elif t<=match_limit:
                assert c['key'] not in seen and c['source']==label
                seen[c['key']]=(fingerprint,label)
        last=now
    assert len(states)==len(calls)
    rb={v['t_launch'] for v in calls.values() if v['kind']=='rebuild'}
    busy=0
    for c in j['calls']:
        t=c['t_launch'];kind=c['kind'];v=counts[kind]
        begin=max(t,busy) if kind=='local' else t
        assert c['t_release']==begin+max(1,math.ceil(c['v_s']))
        if kind!='split':busy=c['t_release']
        v['calls']+=1;v['hits']+=int(c['matched']);v['status_'+c['outcome']]+=1
        if c['outcome']=='cancelled':assert t<=c['cancelled_at']<c['t_release'] and c['cancelled_at'] in rb
        elif c['outcome']=='censored':assert c['t_release']>lim
        elif c['outcome']=='failed':assert c['resolved_at']==c['t_release'] and c['proposal'] is None
        else:assert c['id'] in settled
    allc=sum(counts.values(),Counter())
    assert new_real==allc['real_added'] and bad_real==allc['bad_clusters'],(u,arm,label,new_real,allc['real_added'],bad_real,allc['bad_clusters'])
    fields=['calls','hits']+['status_'+x for x in ('installed','rejected','partial','noop','failed','cancelled','censored')]+COLUMNS
    gate=[dict(**common,kind=k,**{key:v[key] for key in fields}) for k,v in counts.items()]
    digest_states=[hashlib.sha256(repr(frame).encode()).hexdigest() for frame in j['frames']]
    divergence=[]
    for other,history in prior.items():
        idx=[t+1 for t,(x,y) in enumerate(zip(history,digest_states)) if x!=y]
        if batch=='long' and not extra:assert not idx or min(idx)>300
        divergence.append(dict(**common,versus=other,first_different=idx[0] if idx else 0,ticks_different=len(idx)))
    prior[label]=digest_states
    units=dict(**common,**{k:allc[k] for k in fields},frames=lim,settled=len(settled),new_real=new_real,new_illegal=bad_real,
               changed_heads=changed_heads,first_change=first_change,first_reject=first_reject,
               longest_reject_run=longest,split_reject=denied_splits,wall=sum(x['wall_s'] for x in j['calls']),elapsed=j['elapsed'])
    a=np.array(steps);windows=[]
    for phase,(start,end) in (LONG if batch=='long' else {'all':(1,300)}).items():
        sub=a[start-1:end];trans=a[max(1,start-1):end]
        loss=sub[:,:5].mean(axis=0)*100/n
        migration_stats=trans[:,5:].mean(axis=0)
        tasks=[r for r in calls.values() if start<=r['t_launch']<=end]
        windows.append(dict(**common,phase=phase,A=loss[0],size=loss[1],hop=loss[2],head=loss[3],outside=loss[4],minimum=sub[:,0].min()*100/n,
               migration=migration_stats[0],enter=migration_stats[1],leave=migration_stats[2],head_changes=migration_stats[3],
               rebuilds=sum(r['kind']=='rebuild' for r in tasks),cancelled=sum(r['outcome']=='cancelled' for r in tasks),
               wall_s=sum(r['wall_s'] for r in tasks),v_s=sum(r['v_s'] for r in tasks)))
    return dict(units=units,gate=gate,windows=windows,divergence=divergence)
def case(e):
    graph=Graph(e);result=[]
    for arm in e['arms']:
        seen={};prior={}
        for label in e['order'][arm]:
            result.append(score(e,arm,label,graph,seen,prior))
    save('checked/'+e['unit']+'.json',result)
    return e['unit']
if __name__=='__main__':
    psutil.Process().cpu_affinity([12,13])
    (D/'checked').mkdir(exist_ok=True)
    pending=read(D/'design.json')['entries']
    with ProcessPoolExecutor(2) as pool:
        jobs=[]
        while pending or jobs:
            for f in list(jobs):
                if f.done():
                    print('checked',f.result(),flush=True);jobs.remove(f)
            for e in list(pending):
                if (D/'checked'/(e['unit']+'.json')).exists():pending.remove(e);continue
                if (D/'raw'/e['batch']/e['unit']/'complete.json').exists():
                    jobs.append(pool.submit(case,e));pending.remove(e)
            if pending or jobs:time.sleep(3)
    print('all checks complete',flush=True)
