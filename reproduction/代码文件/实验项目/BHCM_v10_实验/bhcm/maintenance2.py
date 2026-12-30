"""Configurable maintenance: exact matching, critical-edge cost, joint damage zones.

The E0 implementation is unchanged. Every stage shares a single wall deadline.
"""
import itertools, math, time, warnings
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from .vendor import gcf, maint
from .vendor.validation import validate_partition
from .metrics import migration, zones
from .chain import regional
bits, members = maint.bits, maint.members

class Checker(maint.Checker):
    def __init__(self,a,L=8,U=12,H=3):
        super().__init__(a);self.L=L;self.U=U;self.H=H
    def head_ok(self,g,h):return h in g and self.L<=len(g)<=self.U and self.ecc(bits(g),h)<=self.H
    def legal_cluster(self,m):
        if m not in self.cache:self.cache[m]=self.L<=m.bit_count()<=self.U and any(self.ecc(m,h)<=self.H for h in members(m))
        return self.cache[m]
    def best_head(self,g):
        m=bits(g);best=None
        for h in sorted(g):
            reached=front=1<<h;depth=cost=0
            while front and reached!=m and depth<self.H:
                nxt=0
                for u in members(front):nxt|=self.nb[u]
                front=nxt&m&~reached;reached|=front;depth+=1;cost+=depth*front.bit_count()
            if reached==m and (best is None or (cost,h)<best):best=(cost,h)
        return best
    def structural(self,gs,n):
        return bool(gs) and sorted(v for g in gs for v in g)==list(range(n)) and math.ceil(n/self.U)<=len(gs)<=n//self.L and all(self.legal_cluster(bits(g)) for g in gs)

def critical(a,g,H=3):
    sub=a[np.ix_(g,g)].copy();mask=(1<<len(g))-1;out=0
    for i,j in zip(*np.where(np.triu(sub,1))):
        sub[i,j]=sub[j,i]=False
        chk=Checker(sub,H=H)
        out+=not any(chk.ecc(mask,h)<=H for h in range(len(g)))
        sub[i,j]=sub[j,i]=True
    return int(out)

class Model:
    def __init__(self,n):self.n=n;self.rr=[];self.cc=[];self.v=[];self.lo=[];self.hi=[]
    def row(self,terms,lo=-np.inf,hi=np.inf):
        i=len(self.lo)
        for j,v in terms:
            if v:self.rr.append(i);self.cc.append(j);self.v.append(v)
        self.lo.append(lo);self.hi.append(hi)
    def matrix(self):return coo_matrix((self.v,(self.rr,self.cc)),shape=(len(self.lo),self.n)).tocsc()
    def solve(self,c,ub,deadline,integrality=None):
        mat=self.matrix();remain=deadline-time.perf_counter()
        if remain<=0:return None
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options detected')
            r=milp(np.asarray(c,float),integrality=np.ones(self.n) if integrality is None else integrality,
                bounds=Bounds(np.zeros(self.n),ub),constraints=LinearConstraint(mat,self.lo,self.hi),
                options={'time_limit':remain,'mip_rel_gap':0.,'presolve':True,'threads':1})
        if r.x is not None:
            v=mat@r.x
            ints=np.ones(self.n,dtype=bool) if integrality is None else np.asarray(integrality,dtype=bool)
            good=np.isfinite(r.x).all() and np.all(r.x>=-1e-6) and np.all(r.x<=np.asarray(ub)+1e-6) and np.all(v>=np.asarray(self.lo)-1e-5) and np.all(v<=np.asarray(self.hi)+1e-5) and np.all(np.abs(r.x[ints]-np.rint(r.x[ints]))<=1e-5)
            if not good:r.x=None
        return r

def cover(a,cols,current,deadline,kmin,kmax,lam=1.,gamma=0.,H=3,U=12):
    if not cols or time.perf_counter()>=deadline:return None
    n=len(a);items=list(cols.items());m=len(items);cur=[set(g) for g in current or []]
    pairs=[(i,j,len(g&set(v))) for i,g in enumerate(cur) for j,(v,_) in enumerate(items) if g&set(v)]
    model=Model(m+len(pairs));cost=np.zeros(model.n);ub=np.ones(model.n)
    inc=[[] for _ in range(n)]
    for j,(g,(hop,head)) in enumerate(items):
        for v in g:inc[v].append((j,1))
        cost[j]=hop+gamma*critical(a,g,H) if gamma else hop
        if time.perf_counter()>=deadline:return None
    for terms in inc:model.row(terms,1,1)
    model.row([(j,1) for j in range(m)],kmin,kmax)
    oldrows=[[] for _ in cur];newrows=[[(j,-1)] for j in range(m)]
    weight=1+n*H+gamma*n*(U-1)/2 if lam=='inf' else float(lam)
    for p,(i,j,ov) in enumerate(pairs):
        q=m+p;cost[q]=-weight*ov;oldrows[i].append((q,1));newrows[j].append((q,1))
    for terms in oldrows:model.row(terms,hi=1)
    for terms in newrows:model.row(terms,hi=0)
    r=model.solve(cost,ub,deadline)
    if r is None or r.x is None:return None
    return [list(g) for j,(g,_) in enumerate(items) if r.x[j]>.5]

def approximate_cover(n,cols,current,deadline,kmin,kmax):
    """v9 separable overlap objective, but HiGHS always uses one thread.

    Mixing HiGHS default threads and threads=1 in one process poisons its global
    scheduler: later one-thread runs return status 4 (Not Set). OMP variables do
    not configure that scheduler. This explicit option is required on EVERY MILP.
    """
    if not cols or time.perf_counter()>=deadline:return None
    items=list(cols.items());cur=[set(g) for g in current or []];model=Model(len(items));cost=[]
    for g,(hop,h) in items:cost.append(hop+len(g)-max((len(set(g)&c) for c in cur),default=0))
    for v in range(n):model.row([(j,1) for j,(g,_) in enumerate(items) if v in g],1,1)
    model.row([(j,1) for j in range(len(items))],kmin,kmax)
    r=model.solve(cost,np.ones(len(items)),deadline)
    return [list(g) for j,(g,_) in enumerate(items) if r.x[j]>.5] if r is not None and r.x is not None else None

def atomic(a,chk,groups,deadline,gamma=0.,cap=50000):
    # Enumerate full feasible continuations for gamma>0; never use future topology.
    stop=min(deadline,time.perf_counter()+.5);seen=set();tried=0;best=None;bestval=math.inf
    stack=[[bits(g) for g in groups]]
    while stack and tried<cap and time.perf_counter()<stop:
        cur=stack.pop();key=tuple(sorted(cur))
        if key in seen:continue
        seen.add(key)
        bad={i for i,m in enumerate(cur) if not chk.legal_cluster(m)}
        if not bad:
            gs=[members(m) for m in cur]
            if not gamma:return gs
            val=gamma*sum(critical(a,g,chk.H) for g in gs)+migration(groups,gs,len(a))
            if val<bestval:bestval=val;best=gs
            continue
        pairs=[(i,j) for i in range(len(cur)) for j in range(i+1,len(cur)) if (i in bad or j in bad) and any(chk.nb[v]&cur[j] for v in members(cur[i]))]
        pairs.sort(key=lambda x:(-sum(i in bad for i in x),x))
        continuations=[]
        for mv in range(1,5):
            for i,j in pairs:
                left,right=members(cur[i]),members(cur[j]);union=cur[i]|cur[j]
                for p in range(3):
                    q=mv-p
                    if not 0<=q<=2 or not(chk.L<=len(left)-p+q<=chk.U and chk.L<=len(right)-q+p<=chk.U):continue
                    for rem in itertools.combinations(left,p):
                        keep=cur[i]^bits(rem)
                        for add in itertools.combinations(right,q):
                            tried+=1
                            if time.perf_counter()>=stop or tried>cap:return best
                            nl=keep|bits(add);nr=union^nl
                            if chk.legal_cluster(nl) and chk.legal_cluster(nr):
                                nxt=cur[:];nxt[i]=nl;nxt[j]=nr
                                if not gamma:
                                    stack=[nxt];break
                                if len(bad-set((i,j)))==0:
                                    gs=[members(m) for m in nxt]
                                    val=gamma*sum(critical(a,g,chk.H) for g in gs)+migration(groups,gs,len(a))
                                    if val<bestval:best=gs;bestval=val
                                else:continuations.append(nxt)
                        else:continue
                        break
                    else:continue
                    break
                else:continue
                break
            else:continue
            break
        if gamma:stack.extend(reversed(continuations))
    return best

def joint_zones(a,chk,groups,deadline,tau=4.):
    start=time.perf_counter();stop=min(deadline,start+tau);n=len(a)
    bad=[i for i,g in enumerate(groups) if not chk.legal_cluster(bits(g))];zs=zones(a,groups,bad)
    diag=dict(n_bad=len(bad),n_zones=len(zs),bad_covered_by_some_union=None,regions_tried=1,regions_solved=0,complete=0,zone_sizes=[sum(len(groups[i]) for i in z) for z in zs])
    selected={i for z in zs for i in z};outside=[g for i,g in enumerate(groups) if i not in selected]
    # Allocate only zone-local membership slots. Every zone participates in ONE MILP.
    specs=[];nv=0;active=[]
    for z in zs:
        nodes=sorted(v for i in z for v in groups[i]);nn=len(nodes)
        km=max(math.ceil(nn/chk.U),len(z)-1);kx=min(nn//chk.L,len(z)+1)
        if km>kx:return None,dict(diag,wall_s=time.perf_counter()-start)
        arcs=[(u,v) for u in range(nn) for v in range(nn) if a[nodes[u],nodes[v]]]
        size=3*nn*kx+len(arcs)*kx+kx
        specs.append((nodes,km,kx,arcs,nv,z));active.extend(range(nv+size-kx,nv+size));nv+=size
    model=Model(nv);cost=np.zeros(nv);ub=np.ones(nv)
    model.row([(j,1) for j in active],math.ceil(n/chk.U)-len(outside),n//chk.L-len(outside))
    for nodes,km,kx,arcs,off,z in specs:
        nn=len(nodes);nk=nn*kx
        x=lambda v,c:off+v*kx+c
        r=lambda v,c:off+nk+v*kx+c
        d=lambda v,c:off+2*nk+v*kx+c
        p=lambda j,c:off+3*nk+j*kx+c
        y=lambda c:off+3*nk+len(arcs)*kx+c
        ub[off+2*nk:off+3*nk]=chk.H
        old={v:q for q,i in enumerate(z) for v in groups[i]}
        for v in range(nn):
            model.row([(x(v,c),1) for c in range(kx)],1,1)
            for c in range(kx):cost[x(v,c)]=float(c!=old[nodes[v]])
        model.row([(y(c),1) for c in range(kx)],km,kx)
        incoming=[[j for j,(u,w) in enumerate(arcs) if w==v] for v in range(nn)]
        for c in range(kx):
            model.row([(x(v,c),1) for v in range(nn)]+[(y(c),-chk.L)],lo=0)
            model.row([(x(v,c),1) for v in range(nn)]+[(y(c),-chk.U)],hi=0)
            model.row([(r(v,c),1) for v in range(nn)]+[(y(c),-1)],0,0)
            if c+1<kx:model.row([(y(c),1),(y(c+1),-1)],lo=0)
            for v in range(nn):
                model.row([(r(v,c),1),(x(v,c),-1)],hi=0)
                model.row([(p(j,c),1) for j in incoming[v]]+[(x(v,c),-1),(r(v,c),1)],0,0)
                model.row([(d(v,c),1),(x(v,c),-1),(r(v,c),1)],lo=0)
                model.row([(d(v,c),1),(x(v,c),-chk.H),(r(v,c),chk.H)],hi=0)
            for j,(u,v) in enumerate(arcs):
                model.row([(p(j,c),1),(x(u,c),-1)],hi=0)
                model.row([(p(j,c),1),(x(v,c),-1)],hi=0)
                model.row([(p(j,c),chk.H+1),(d(u,c),1),(d(v,c),-1)],hi=chk.H)
            if time.perf_counter()>=stop:return None,dict(diag,wall_s=time.perf_counter()-start,solver_status='build_timeout')
    sol=model.solve(cost,ub,stop);gs=list(outside)
    if sol is not None:
        diag['solver_status']=int(sol.status)
        if sol.x is not None and time.perf_counter()<=stop:
            for nodes,km,kx,arcs,off,z in specs:
                for c in range(kx):
                    g=[nodes[v] for v in range(len(nodes)) if sol.x[off+v*kx+c]>.5]
                    if g:gs.append(g)
            if chk.structural(gs,n):diag.update(regions_solved=len(zs),complete=1)
    diag['wall_s']=time.perf_counter()-start
    return (gs if diag['complete'] else None),diag

class BHCMMaintainer(maint.BHCMMaintainer):
    def __init__(self,tau=0.,lam=1.,gamma=0.,exact_matching=False,regional_mode='single',relative_cutoff=False,L=8,U=12,H=3,budget=30.):
        super().__init__(tau);self.lam=lam;self.gamma=gamma;self.exact_matching=exact_matching;self.regional_mode=regional_mode;self.relative_cutoff=relative_cutoff
        self.L=L;self.U=U;self.H=H;self.budget=budget;self.last_stage_wall_s={};self.last_regional=None
    def __call__(self,a,xy,groups,seed):
        t0=time.perf_counter();deadline=t0+self.budget;n=len(a);chk=Checker(a,self.L,self.U,self.H)
        self.last_stage_wall_s={};self.last_regional=None
        def timed(name,fn,*args):
            st=time.perf_counter()
            try:return fn(*args)
            finally:self.last_stage_wall_s[name]=time.perf_counter()-st
        def finish(gs,stage):
            hs=[chk.best_head(g)[1] for g in gs]
            ok=validate_partition(a,[{'members':g,'head':h} for g,h in zip(gs,hs)],self.L,self.U,self.H).valid
            return (gs,hs,stage) if ok and time.perf_counter()<=deadline else (None,None,stage+'_invalid')
        def legal(sets):
            out={}
            for g in sets:
                if time.perf_counter()>=deadline:break
                m=tuple(sorted(g))
                if chk.legal_cluster(bits(m)):out[m]=chk.best_head(m)
            return out
        def solve(cols,sec):
            stop=min(deadline,time.perf_counter()+sec)
            if self.exact_matching:return cover(a,cols,groups,stop,math.ceil(n/self.U),n//self.L,self.lam,self.gamma,self.H,self.U)
            return approximate_cover(n,cols,groups,stop,math.ceil(n/self.U),n//self.L)
        if groups:
            if self.gamma==0 and (self.L,self.U,self.H)==(8,12,3):gs=timed('atomic',maint.atomic,a,chk,groups,deadline)
            else:gs=timed('atomic',atomic,a,chk,groups,deadline,self.gamma)
            if gs:return finish(gs,'atomic')
        cols=timed('cached_validation',legal,[tuple(g) for g in groups or []]+list(self.cache))
        gs=timed('cached_cover',solve,cols,1.)
        if gs:return finish(gs,'cached')
        st=time.perf_counter();pool=timed('fresh_growth',gcf._pool,a,xy,self.L,self.U,self.H,seed,st,2.75/.55,deadline)
        cols.update(timed('fresh_validation',legal,pool));gs=timed('fresh_cover',solve,cols,1.)
        if gs:return finish(gs,'fresh')
        if groups and self.tau>0:
            fn=joint_zones if self.regional_mode=='joint' else regional
            gs,self.last_regional=timed('regional',fn,a,chk,groups,deadline,self.tau)
            if gs:return finish(gs,'regional')
        st=time.perf_counter() if self.relative_cutoff else t0
        budget=max(0.,deadline-st) if self.relative_cutoff else self.budget
        pool=timed('full_growth',gcf._pool,a,xy,self.L,self.U,self.H,seed+1,st,budget,deadline)
        self._add_cache(pool);cols.update(timed('full_validation',legal,pool));gs=timed('full_cover',solve,cols,8.)
        if gs:return finish(gs,'full')
        return None,None,'failed'
