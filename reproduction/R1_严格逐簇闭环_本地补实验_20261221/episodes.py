"""Describe repeated attempts and the first difference between matched policies."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from measures import *
import psutil
def attempts(j):
    # A split component has exactly one prior cluster. Key by its actual internal ID,
    # plus exact members. Reinstallations receive new IDs and are counted separately.
    by={ev['task']:ev for ev in j['launches'] if ev['kind']=='split'}
    seq=defaultdict(list);c=Counter()
    for e in j['installs']:
        if e['kind']!='split':continue
        src={tuple(g):gid for gid,g,h,p,s in by[e['task']]['state']}
        for d in e['decisions']:
            (g,h),=d['old'];key=(src[tuple(g)],tuple(g))
            seq[key].append((e['t'],d['accepted']))
            c['total']+=1
            if not d['accepted']:
                c['refused']+=1
                err=[reason for g,reason in d['invalid'] if len(g)>1]
                c['other_invalid']+=int(bool(err))
                c['only_singleton_nonloss']+=int(bool(d['invalid']) and not err and d['score_old']<=d['score_new'])
    refused={k:[t for t,b in vals if not b] for k,vals in seq.items() if any(not b for t,b in vals)}
    streaks=[]
    for ticks in refused.values():
        for k,chunk in itertools.groupby(enumerate(ticks),key=lambda p:p[1]-p[0]):streaks.append(len(list(chunk)))
    return dict(components=c['total'],refused=c['refused'],distinct_origins=len(refused),repeat_attempts=c['refused']-len(refused),
                longest_same_origin=max(streaks,default=0),most_attempts=max(map(len,refused.values()),default=0),
                non_singleton_also_illegal=c['other_invalid'],only_singleton_nonloss=c['only_singleton_nonloss'])
def firstdiff(u,arm,s,n):
    tick=next((i+1 for i,(a,b) in enumerate(zip(s['frames'],n['frames'],strict=True)) if a!=b),0)
    start=next((e for e in s['installs'] if any(d['invalid'] and d['score_new']>=d['score_old'] for d in e['decisions'])),None)
    assert tick==(start['t'] if start else 0),(u,arm,tick,start['t'] if start else 0)
    q=[(r['key'],r['proposal'],r['t_release']) for r in s['calls'] if not tick or r['t_launch']<tick]
    p=[(r['key'],r['proposal'],r['t_release']) for r in n['calls'] if not tick or r['t_launch']<tick]
    assert p==q
    return dict(unit=u,arm=arm,first_deployment_difference=tick,matched_before=len(q),
                reason=start['kind'] if start else 'same',task=start['task'] if start else '',
                different_ticks=sum(a!=b for a,b in zip(s['frames'],n['frames'])))
def main():
    psutil.Process().cpu_affinity([12,13])
    split=[];first=[]
    for e in read(D/'design.json')['entries']:
        u=e['unit'];root=D/'raw'/e['batch']/u
        for arm in e['arms']:
            if e['batch']=='short':
                s=read(root/(arm+'_strict.json.gz'));n=read(root/(arm+'_net.json.gz'))
                first.append(firstdiff(u,arm,s,n));del s,n
            if arm=='TRrs':
                for label in e['order'][arm]:
                    j=read(root/(arm+'_'+label+'.json.gz'))
                    split.append(dict(unit=u,motion=e['motion'],N=e['N'],batch=e['batch'],variant=label,**attempts(j)))
                    del j
    table('split_origins.csv',split);table('first_divergence.csv',first)
    print(Counter((r['arm'],r['reason']) for r in first))
if __name__=='__main__':main()
