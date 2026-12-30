from base import *
from functools import lru_cache
from bhcm import baselines_partition as bp
from itertools import combinations
psutil.Process().cpu_affinity([12])
D=next(X.glob('Q54_*/static'));sys.path.insert(0,str(D))
from greedy_recom import GreedyReCom
warnings.filterwarnings('ignore',message='Unrecognized options detected')
params=load(D/'config_static.json')['opponents']
def opt(A,L,U,H,K):
    n=len(A);allsets={}
    for size in range(L,U+1):
        for c in combinations(range(n),size):
            costs={}
            for h in c:
                reach={h};cost=0
                for step in range(1,H+1):
                    found={v for v in c if v not in reach and any(A[u,v] for u in reach)}
                    cost+=len(found)*step;reach.update(found)
                if len(reach)==len(c):costs[h]=cost
            if costs:allsets[frozenset(c)]=costs
    @lru_cache(None)
    def rec(left,k):
        if k==0:return 0 if not left else math.inf
        if len(left)>k*U or len(left)<k*L:return math.inf
        x=min(left)
        return min((min(d.values())+rec(left-c,k-1) for c,d in allsets.items() if x in c and c<=left),default=math.inf)
    return rec(frozenset(range(n)),K),allsets
out=[]
for idx in range(24):
    rng=np.random.default_rng(20261221+idx)
    N,L,U,H,K=[(9,3,3,1,3),(10,3,4,2,3),(11,3,5,2,3),(10,4,6,1,2)][idx%4]
    xy=rng.random((N,2));m=np.linalg.norm(xy[:,None]-xy,axis=-1)
    A=(m<(.45+.10*((idx//4)%3)))&~np.eye(N,dtype=bool)
    if idx>=20:
        A[:1,:]=False;A[:,:1]=False
    o,feas=opt(A,L,U,H,K)
    for name,alg in [*bp.METHODS.items(),('GR',GreedyReCom)]:
        prm=dict(params.get(name,{}))
        if prm.get('grow_threshold')=='target':prm['grow_threshold']=math.ceil(N/K)
        if prm.get('max_no_improve')=='5n':prm['max_no_improve']=5*N
        bp.reset_work()
        p=bp.Problem(A,xy,L,U,H,K);obj=alg(p,prm,idx+827,0.5)
        if name=='GR':obj=obj.run()
        hits=[]
        for a in obj.track.legal:
            assert sorted(int(v) for g in a['parts'] for v in g)==list(range(N))
            assert len(a['parts'])==len(a['heads'])==a['K']
            costs=[feas[frozenset(g)][int(h)] for g,h in zip(a['parts'],a['heads'])]
            assert sum(costs)==a['J'] and sum(min(feas[frozenset(g)].values()) for g in a['parts'])==a['J']
            if len(costs)==K:
                assert math.isfinite(o) and o<=a['J'];hits.append(a['J'])
        out.append(dict(graph=idx,arm=name,n=N,L=L,U=U,H=H,K=K,feasible=int(math.isfinite(o)),optimum=o if math.isfinite(o) else '',n_verified=len(obj.track.legal),found=int(bool(hits)),attained=int(bool(hits) and min(hits)==o),best=min(hits) if hits else ''))
    print(idx,flush=True)
table('exact.csv',out)
