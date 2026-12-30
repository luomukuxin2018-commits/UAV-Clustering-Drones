"""Follow observed rescued memberships through subsequent updates. Repeated IDs are not independent trials."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from measures import *
import psutil
def one(e,root):
    name=e['unit']
    g=Graph(e);p=root/'raw'/name
    j=read(p/'001.json.gz');base=read(p/'000.json.gz')
    served=[];active=[];frames=[];tick=[]
    for t in range(1,931):
        g.set_tick(t,'strong')
        now=labels(j['frames'][t-1])
        use={group for group,h in now.items() if h in g.heads(group)[1]}
        served.append(members(use));active.append(use);frames.append(set(now))
        assert len(served[-1])==j['served'][t-1]
        tick.append(dict(unit=name,t=t,A=j['served'][t-1]/4,baseline=base['served'][t-1]/4))
    out=[]
    for ev in j['installs']:
        if ev['kind']!='rebuild' or not 301<=ev['t']<=900:continue
        t=ev['t'];g.set_tick(t,'strong')
        for d in ev['decisions']:
            if not d['rescued']:continue
            old=members([group for group,h in labels(d['old']).items() if h in g.heads(group)[1]])
            good={group for group,h in labels(d['candidate']).items() if h in g.heads(group)[1]}
            new=members(good)
            assert new<=served[t-1] and good<=active[t-1]
            assert len(new)>len(old)
            cohort=new-old
            for age in (0,1,5,10,30):
                idx=t-1+age
                alive=set.intersection(*active[t-1:idx+1])
                out.append(dict(unit=name,t=t,leader=d['leader'],age=age,follow_inside=int(t<=870),
                         served_before=len(old),served_now=len(new),lost=len(old-new),gained=len(cohort),
                         still_in_same_legal_group=len(members(good&active[idx])&cohort),
                         same_group_continuously_legal=len(members(good&alive)&cohort),
                         moved_or_dissolved=len(members(good-frames[idx])&cohort),
                         now_served_anywhere=len(served[idx]&cohort)))
    return out,tick
def main(root):
    psutil.Process().cpu_affinity([12,13])
    prefix='' if root==D else 'retest/'
    follow=[];ticks=[]
    for e in read(D/'design.json')['cases']:
        r,k=one(e,root);follow+=r;ticks+=k
    table(prefix+'rescued_cohorts.csv',follow);table(prefix+'A_vs_base_ticks.csv',ticks)
    control=[]
    for age in (0,1,5,10,30):
        sub=[r for r in follow if r['age']==age and r['follow_inside']]
        control.append(dict(age=age,n=len(sub),**{k:sum(v[k] for v in sub) for k in list(sub[0])[5:]}))
    table(prefix+'follow30.csv',control)
    print(prefix,control[-1])
if __name__=='__main__':main(D/'retest' if '--second' in sys.argv else D)
