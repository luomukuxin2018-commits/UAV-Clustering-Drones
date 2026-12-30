"""Feasibility and migration diagnostics, not a replacement maintenance trajectory.
All comparisons hold the current deployment and offered sets fixed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from measures import *
import psutil
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow,breadth_first_order
def select(left,right):
    # Maximum-weight independent set in a bipartite overlap graph. A one-UAV
    # service gain outranks any tie-break on a population of 400.
    n=len(left);m=len(right)
    cost=np.zeros((n+m+2,n+m+2),np.int32)
    for i,g in enumerate(left):
        cost[0,i+1]=402*len(g)
        for k,h in enumerate(right):
            if set(g).intersection(h):cost[i+1,n+1+k]=1000000
    for k,h in enumerate(right):cost[n+1+k,-1]=401*len(h)
    cap=csr_matrix(cost)
    flow=maximum_flow(cap,0,n+m+1)
    residual=cap-flow.flow;residual.eliminate_zeros()
    seen=set(breadth_first_order(residual,0,directed=True,return_predecessors=False))
    keep={g:h for i,(g,h) in enumerate(left.items()) if i+1 in seen}
    choice={g:h for j,(g,h) in enumerate(right.items()) if n+1+j not in seen}
    mix={**keep,**choice}
    assert len(members(mix))==sum(map(len,mix))>=max(sum(map(len,left)),sum(map(len,right)))
    assert 401*len(members(mix))+len(members(keep))==int(cost[0,:].sum()+cost[:,-1].sum())-flow.flow_value
    return mix
def run(e):
    g=Graph(e);unit=e['unit'];out=[]
    for src,p in [('primary',S/'raw/long'/unit/'TRrs_strong.json.gz'),('repeat',S/'diagnostics/raw/long'/unit/'TRrs_strict.json.gz'),
                  ('A',D/'raw'/unit/'001.json.gz')]:
        j=read(p)
        for ev in j['installs']:
            if ev['kind']!='rebuild' or not 301<=ev['t']<=900:continue
            t=ev['t'];g.set_tick(t,'strong')
            for d in ev['decisions']:
                if not d['invalid']:continue
                before=labels(d['old']);new=labels(d['candidate'])
                oldall={x:h for x,h in before.items() if len(x)>1}
                left={x:h for x,h in before.items() if h in g.heads(x)[1]}
                right={x:h for x,h in new.items() if h in g.heads(x)[1]}
                assert d['score_old']==len(members(left)) and d['score_new']==len(members(right))
                best=select(left,right)
                a=right if d['score_new']>d['score_old'] else oldall
                b=best if len(members(best))>d['score_old'] else oldall
                if src=='A':
                    assert d['rescued']==(a==right and d['score_new']>d['score_old'])
                    assert a.keys()<=labels(ev['output']).keys()
                row=dict(unit=unit,source=src,t=t,task=ev['task'],leader=d['leader'],scope=len(members(before)),
                    invalid=len(d['invalid']),old=d['score_old'],offered=d['score_new'])
                for key,q in [('A',a),('mix',b)]:
                    available=members({x:h for x,h in q.items() if h in g.heads(x)[1]})
                    gain=len(available)-d['score_old']
                    row.update({key+'_used':int(gain>0),key+'_gain':gain,key+'_lost':len(members(left)-available),
                                key+'_new':len(available-members(left)),key+'_moved':migration(oldall,q)[0]})
                out.append(row)
    return out
if __name__=='__main__':
    psutil.Process().cpu_affinity([12,13])
    a=[x for e in read(D/'design.json')['cases'] for x in run(e)]
    table('retained_legal.csv',a)
    for title in ['primary','repeat','A']:
        z=[x for x in a if x['source']==title]
        print(title,len(z),{k:sum(x[k] for x in z) for k in list(a[0])[6:]},flush=True)
