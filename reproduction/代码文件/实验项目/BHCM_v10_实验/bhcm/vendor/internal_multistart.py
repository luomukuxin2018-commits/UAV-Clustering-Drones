# Source: 代码文件/实验项目/INITIAL_metrics_repro_20261007/expanded/algorithms/internal_multistart.py
# Original SHA-256: 035556f3806c62a644a26d86f9ff74133ef6ff61c6b058ece11db747a464de6c
# Relocation only: imports made relative; source remains read-only.
"""Independent internal geometric multistart feasible constructor + local search.
No GCF pool, cover solver, previous output, hidden anchors or node-layout identity.
"""
import time
import numpy as np

METHOD_ID='Internal-Multistart-LS-v1'
def center(a,m,H):
    allowed=set(m);best=None
    for h in sorted(m):
        dist={h:0};front=[h]
        while front:
            v=front.pop(0)
            for w in allowed:
                if a[v,w] and w not in dist:dist[w]=dist[v]+1;front.append(w)
        if len(dist)==len(m) and max(dist.values())<=H:
            opt=(sum(dist.values()),h)
            if best is None or opt<best:best=opt
    return best

def run(data,seed,deadline):
    a=data['adjacency'];xy=np.asarray(data['positions']);c=data['constraints'];n=len(a)
    rng=np.random.default_rng(seed);L,U,H=c['L'],c['U'],c['H'];best=None;attempts=0;feasible=0;moves=0
    phase=min(deadline-1,time.perf_counter()+20)
    ks=sorted(range(c['Kmin'],c['Kmax']+1),key=lambda k:(abs(k-c['Kstar']),k))
    def split(m,k,attempt):
        if k==1:return [m]
        kl=k//2;kr=k-kl
        low=max(kl*L,len(m)-kr*U);high=min(kl*U,len(m)-kr*L)
        if low>high:return None
        cut=int(np.clip(round(len(m)*kl/k),low,high))
        if attempt%3 and low<high:cut=int(rng.integers(low,high+1))
        coords=xy[m];span=np.ptp(coords,axis=0)
        axis=int(np.argmax(span)) if attempt%4==0 else int(rng.choice(2,p=(span+1)/(span.sum()+2)))
        order=sorted(m,key=lambda v:(xy[v,axis]+(0 if attempt%4==0 else rng.normal(0,30)),xy[v,1-axis],v))
        left=split(order[:cut],kl,attempt);right=split(order[cut:],kr,attempt)
        return left+right if left is not None and right is not None else None
    while attempts<512 and time.perf_counter()<phase:
        k=ks[(attempts//8)%len(ks)];parts=split(list(range(n)),k,attempts);attempts+=1
        if parts is None:continue
        centers=[center(a,m,H) for m in parts]
        if any(x is None for x in centers):continue
        feasible+=1;cost=sum(x[0] for x in centers);rank=(abs(k-c['Kstar']),cost,k)
        if best is None or rank<best[0]:best=(rank,[list(m) for m in parts],centers)
    if best is None:return {'method':METHOD_ID,'status':'failure','partition':None,'reason':'bounded independent construction found no feasible partition; no global infeasibility claim','attempts':attempts,'feasible_starts':feasible}
    rank,parts,centers=best;k=len(parts)
    # Strictly improving membership transfers or pair swaps; fixed chosen K.
    while time.perf_counter()<deadline-1:
        improved=False
        for i in rng.permutation(k):
            i=int(i)
            for j in range(i+1,k):
                if time.perf_counter()>=deadline-1:break
                if not any(a[u,v] for u in parts[i] for v in parts[j]):continue
                proposals=[]
                if len(parts[i])>L and len(parts[j])<U:
                    proposals += [(u,None) for u in parts[i]]
                if len(parts[j])>L and len(parts[i])<U:
                    proposals += [(None,v) for v in parts[j]]
                proposals += [(u,v) for u in parts[i] for v in parts[j] if a[u,v]]
                for u,v in proposals:
                    if time.perf_counter()>=deadline-1:break
                    mi=[x for x in parts[i] if x!=u]+([] if v is None else [v]);mj=[x for x in parts[j] if x!=v]+([] if u is None else [u])
                    ci=center(a,mi,H);cj=center(a,mj,H)
                    if ci and cj and ci[0]+cj[0]<centers[i][0]+centers[j][0]:
                        parts[i],parts[j],centers[i],centers[j]=mi,mj,ci,cj;moves+=1;improved=True;break
        if not improved:break
    return {'method':METHOD_ID,'status':'success','partition':[{'members':sorted(m),'head':h[1]} for m,h in zip(parts,centers)],'attempts':attempts,'feasible_starts':feasible,'accepted_local_moves':moves,'K':k,'claim':'internal heuristic reference; bounded search, not globally optimal'}
