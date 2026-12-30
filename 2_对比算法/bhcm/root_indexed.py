"""Complete rooted H-hop MILP without interchangeable cluster-label copies.

Each possible head indexes a column of membership variables. Layered reachability
is equivalent to a rooted tree of depth <=H in the selected induced subgraph:
positive reach at layer t requires a selected neighbor reachable at t-1. Conversely
an induced BFS supplies every reach variable of any feasible cluster. No root or
legal membership is excluded. The ordinary labelled formulation is preserved.
"""
from collections import deque
from dataclasses import asdict
import math,time
import numpy as np
from .maintenance2 import Model
from .vendor.validation import validate_partition
from .vendor.rooted_solver import RootedResult

def solve_rooted(a,lo,hi,H,k,timeout=600.,optimize_hops=False):
    start=time.perf_counter();deadline=start+timeout if timeout is not None else math.inf
    a=np.asarray(a,bool);n=len(a);nv=nc=0;build=solve=0.
    if a.shape!=(n,n) or not np.array_equal(a,a.T) or np.diag(a).any():raise ValueError('Simple undirected graph required')
    def finish(status,message,**kw):
        return RootedResult(groups=kw.pop('groups',None),heads=kw.pop('heads',None),status=status,message=message,
            wall_time=time.perf_counter()-start,build_time=build,solve_time=solve,objective=kw.pop('objective',None),
            proven_infeasible=status=='infeasible',n_variables=nv,n_constraints=nc,
            solver='HiGHS / complete root-indexed layered reachability',**kw)
    if k*lo>n or k*hi<n:return finish('infeasible','Cardinality bound')
    nb=[list(map(int,np.flatnonzero(a[v]))) for v in range(n)];dist=np.full((n,n),H+1,int)
    for h in range(n):
        dist[h,h]=0;q=deque([h])
        while q:
            u=q.popleft()
            if dist[h,u]>=H:continue
            for v in nb[u]:
                if dist[h,v]>dist[h,u]+1:dist[h,v]=dist[h,u]+1;q.append(v)
    x={(h,h):h for h in range(n)};nv=n
    for h in range(n):
        for v in range(n):
            if 0<dist[h,v]<=H:x[v,h]=nv;nv+=1
    layer={}
    for (v,h),j in x.items():
        if dist[h,v]>=2:
            for t in range(int(dist[h,v]),H):layer[v,h,t]=nv;nv+=1
    def reach(v,h,t):
        if v==h:return h
        if (v,h) not in x or t<dist[h,v]:return None
        if dist[h,v]==1 or t==H:return x[v,h]
        return layer.get((v,h,t))
    model=Model(nv);objective=np.zeros(nv)
    model.row([(h,1) for h in range(n)],k,k)
    for v in range(n):model.row([(j,1) for (u,h),j in x.items() if u==v],1,1)
    for h in range(n):
        cols=[(j,1) for (v,r),j in x.items() if r==h]
        model.row(cols+[(h,-lo)],lo=0);model.row(cols+[(h,-hi)],hi=0)
        for v in range(n):
            if v==h or (v,h) not in x:continue
            j=x[v,h];model.row([(j,1),(h,-1)],hi=0)
            if optimize_hops:
                objective[j]+=H
                for t in range(1,H):
                    q=reach(v,h,t)
                    if q is not None:objective[q]-=1
            if dist[h,v]<=1:continue
            for t in range(int(dist[h,v]),H+1):
                q=reach(v,h,t)
                if t<H:model.row([(q,1),(j,-1)],hi=0)
                previous=reach(v,h,t-1)
                if previous is not None:model.row([(q,1),(previous,-1)],lo=0)
                parents=[reach(u,h,t-1) for u in nb[v]]
                model.row([(q,1)]+[(p,-1) for p in parents if p is not None],hi=0)
        if time.perf_counter()>=deadline:
            build=time.perf_counter()-start;nc=len(model.lo);return finish('timeout','Budget exhausted during construction')
    nc=len(model.lo);build=time.perf_counter()-start;st=time.perf_counter();res=model.solve(objective,np.ones(nv),deadline);solve=time.perf_counter()-st
    if res is None:return finish('timeout','Budget exhausted before solve')
    details=dict(solver_status=int(res.status),solver_attempts=1,mip_gap=getattr(res,'mip_gap',None),mip_dual_bound=getattr(res,'mip_dual_bound',None),mip_node_count=getattr(res,'mip_node_count',None))
    if res.x is None:return finish('infeasible' if res.status==2 else 'timeout' if res.status==1 else 'error',str(res.message),**details)
    heads=[h for h in range(n) if res.x[h]>.5];groups=[[v for v in range(n) if (v,h) in x and res.x[x[v,h]]>.5] for h in heads]
    part=[dict(members=g,head=h) for g,h in zip(groups,heads)];v=validate_partition(a,part,lo,hi,H,k)
    if not v.valid:return finish('error','Independent induced-BFS validation failed: '+str(v.errors),**details)
    return finish('optimal' if res.status==0 else 'feasible',str(res.message),groups=groups,heads=heads,
        objective=float(v.distance_sum) if optimize_hops else 0.,optimal=res.status==0,**details)
