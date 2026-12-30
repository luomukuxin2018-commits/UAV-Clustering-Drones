# Source: 代码文件/实验项目/INITIAL_metrics_repro_20261007/algorithms/gcf.py
# Original SHA-256: ba84ffee480a86db3cee8cf96cb8fb8f6bee14b08c57c7254b4f650eec6c6942
# Relocation only: imports made relative; source remains read-only.
"""Independent source-specified GCF-Init cold prefix and GCF-Init-Q.

No legacy executable is imported. Specification and deviations in ALGORITHMS.md.
"""
import hashlib,json,time
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_array
from .primitives import induced_distances,best_head
from .validation import validate_partition

TOL=1e-6

def _hash(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def _center(a,m,H):
    choices=[]
    for h in m:
        d=induced_distances(a,m,h)
        if d is not None and max(d.values())<=H:choices.append((max(d.values()),h))
    return min(choices)[1] if choices else None

def _pool(a,positions,L,U,H,seed,t0,B,deadline):
    n=len(a);rng=np.random.default_rng(seed);pool={};phase=min(deadline,t0+.55*B)
    xy=np.asarray(positions,float)[:,:2]
    for round_id in range(8):
        for root0 in rng.permutation(n):
            if time.perf_counter()>=phase:return list(pool)
            root=int(root0);jitter=np.zeros(n) if round_id==0 else rng.uniform(0,.65,n)
            scores=np.sum((xy-xy[root])**2,axis=1)/(500.0**2)+jitter
            members=[root]
            while len(members)<U:
                d=induced_distances(a,members,root)
                frontier=set()
                for v in members:
                    if d[v]<H:frontier.update(map(int,np.flatnonzero(a[v])))
                frontier.difference_update(members)
                if not frontier:break
                members.append(min(frontier,key=lambda v:(scores[v],v)))
                if len(members)>=L:
                    # Validate induced radius and sizes independently of frontier logic.
                    m=tuple(sorted(members))
                    if _center(a,m,H) is not None:pool.setdefault(m,None)
    return list(pool)

def _matrix(n,pool,extra_rows):
    rr=[];cc=[];dd=[]
    for j,m in enumerate(pool):
        for v in m:rr.append(v);cc.append(j);dd.append(1.)
    for row,terms in extra_rows:
        for j,value in terms:rr.append(row);cc.append(j);dd.append(float(value))
    width=max([len(pool)-1]+cc)+1
    return coo_array((np.array(dd),(np.array(rr,np.int32),np.array(cc,np.int32))),shape=(n+len(extra_rows),width)).tocsc()

def _numeric_ok(x,nbinary,matrix,lo,hi):
    if x is None or not np.isfinite(x).all() or np.any(x < -TOL):return False
    if np.any(x[:nbinary]>1+TOL) or np.any(np.abs(x[:nbinary]-np.rint(x[:nbinary]))>TOL):return False
    values=matrix@x
    return bool(np.all(values>=lo-TOL) and np.all(values<=hi+TOL))

def cold(adjacency,positions,L=8,U=12,H=3,preferred_k=10,seed=0,budget=30.,origin=None,deadline=None):
    t0=time.perf_counter() if origin is None else origin
    D=t0+budget if deadline is None else deadline
    if L<2:raise ValueError('frozen cold prefix supports L>=2 only')
    if type(seed) is not int or not 0 <= seed <= 2147483647:raise ValueError('GCF seed must be integer in [0,2147483647]')
    a=np.asarray(adjacency,bool);n=len(a)
    pool=_pool(a,positions,L,U,H,seed,t0,budget,D)
    meta={'method':'GCF-Init','pool':[list(m) for m in pool],'pool_hash':_hash(pool),'seed':int(seed),'retries':0,'global_infeasible':False}
    def fail(status,**kw):return dict(meta,status=status,partition=None,**kw)
    if not pool:return fail('timeout' if time.perf_counter()>=D else 'failure',reason='empty restricted pool')
    m=len(pool);ones=[(j,1) for j in range(m)]
    matrix=_matrix(n,pool,[(n,ones),(n+1,ones+[(m,-1)]),(n+2,ones+[(m,1)])])
    lo=np.r_[np.ones(n),(n+U-1)//U,-np.inf,preferred_k]
    hi=np.r_[np.ones(n),n//L,preferred_k,np.inf]
    master_D=min(D,time.perf_counter()+8.)
    if time.perf_counter()>=master_D:return fail('timeout')
    objective=np.r_[np.zeros(m),1.]
    for attempt in range(2):
        remaining=master_D-time.perf_counter()
        if remaining<=0:return fail('timeout')
        result=milp(objective,integrality=np.r_[np.ones(m),0],bounds=Bounds(np.zeros(m+1),np.r_[np.ones(m),np.inf]),constraints=LinearConstraint(matrix,lo,hi),options={'time_limit':remaining,'mip_rel_gap':0.,'presolve':attempt==0,'threads':1,'random_seed':int(seed)})
        meta['solver_status']=int(result.status)
        if result.x is None:return fail('timeout' if result.status==1 else 'failure',reason={2:'restricted_pool_infeasible',1:'pool_timeout_unknown'}.get(int(result.status),'pool_solver_error'))
        if _numeric_ok(result.x,m,matrix,lo,hi):break
        if attempt==1 or time.perf_counter()>=master_D:return fail('failure',reason='invalid numeric incumbent')
        meta['retries']=1
    selected=[pool[j] for j,x in enumerate(result.x[:m]) if x>.5]
    partition=[{'head':_center(a,m,H),'members':list(m)} for m in selected]
    validation=validate_partition(a,partition,L,U,H)
    if not validation.valid:return fail('failure',reason='independent output validation',validation_errors=validation.errors,raw_partition=partition)
    meta['partition_hash']=_hash(partition)
    if time.perf_counter()>D:return fail('timeout',raw_partition=partition)
    return dict(meta,status='success',partition=partition,distance_sum=validation.distance_sum,K=len(partition))

def quality(adjacency,positions,L=8,U=12,H=3,preferred_k=10,seed=0,budget=30.,origin=None,deadline=None):
    t0=time.perf_counter() if origin is None else origin;D=t0+budget if deadline is None else deadline;Qc=D-1.
    a=np.asarray(adjacency,bool);n=len(a)
    baseline=cold(a,positions,L,U,H,preferred_k,seed,budget,t0,D)
    meta={'method':'GCF-Init-Q','baseline':baseline,'quality_reserve_seconds':1.,'quality_action':'baseline'}
    if baseline['status']!='success':return dict(meta,status=baseline['status'],partition=None)
    incumbent=[dict(head=c['head'],members=list(c['members'])) for c in baseline['partition']]
    k=len(incumbent);cost=baseline['distance_sum']
    def finish(reason=None,stop=False):
        check=validate_partition(a,incumbent,L,U,H,target_k=k)
        status='success' if check.valid and time.perf_counter()<=D else 'timeout' if time.perf_counter()>D else 'failure'
        return dict(meta,status=status,partition=incumbent if status=='success' else None,raw_partition=incumbent if status!='success' else None,distance_sum=check.distance_sum if status=='success' else None,K=k,reason=reason,supervisor_stop=stop)
    if time.perf_counter()>=Qc:return finish('quality deadline before rehead')
    reheaded=[]
    for cluster in incumbent:
        if time.perf_counter()>=Qc:return finish('quality deadline during rehead')
        c=best_head(a,cluster['members'],H)
        if c is None:return finish('illegal baseline column',True)
        reheaded.append({'head':c.head,'members':list(c.members)})
    check=validate_partition(a,reheaded,L,U,H,target_k=k)
    if not check.valid:return finish('invalid head-only proposal',True)
    if time.perf_counter()<Qc and check.distance_sum<cost:
        incumbent=reheaded;cost=check.distance_sum;meta['quality_action']='head_only'
    if len(baseline['pool'])+len(incumbent)>4096:return finish('pre-dedup pool cap')
    columns={}
    for members in [c['members'] for c in baseline['partition']]+baseline['pool']:
        if time.perf_counter()>=Qc:return finish('quality deadline during columns')
        key=tuple(sorted(members))
        if key in columns:continue
        if len(set(key))!=len(key) or not L<=len(key)<=U or any(v<0 or v>=n for v in key):return finish('illegal captured membership',True)
        c=best_head(a,key,H)
        if c is None:return finish('illegal captured column',True)
        columns[key]=c
    candidates=list(columns.values());pool=[c.members for c in candidates];m=len(pool)
    matrix=_matrix(n,pool,[(n,[(j,1) for j in range(m)]),(n+1,[(j,c.distance_sum) for j,c in enumerate(candidates)])])
    lo=np.r_[np.ones(n),k,-np.inf];hi=np.r_[np.ones(n),k,cost];objective=np.array([c.distance_sum for c in candidates],float)
    remaining=Qc-time.perf_counter()
    if remaining<=0:return finish('quality deadline before master')
    result=milp(objective,integrality=np.ones(m),bounds=Bounds(0,1),constraints=LinearConstraint(matrix,lo,hi),options={'time_limit':remaining,'mip_rel_gap':0.,'presolve':True,'threads':1,'random_seed':int(seed)})
    meta['quality_solver_status']=int(result.status)
    if result.status not in (0,1):return finish('unexpected quality solver status',True)
    if time.perf_counter()>=Qc:return finish('quality deadline after master')
    if result.x is None:return finish('no quality incumbent',result.status==0)
    if not _numeric_ok(result.x,m,matrix,lo,hi):return finish('invalid quality numeric incumbent',True)
    selected=[c for c,x in zip(candidates,result.x) if x>.5]
    proposal=[{'head':c.head,'members':list(c.members)} for c in selected]
    check=validate_partition(a,proposal,L,U,H,target_k=k)
    if not check.valid or check.distance_sum>cost:return finish('invalid quality exact cover',True)
    if result.status==0 and (result.fun is None or not np.isfinite(result.fun) or abs(float(result.fun)-check.distance_sum)>1e-5):return finish('quality objective mismatch',True)
    if time.perf_counter()>=Qc:return finish('quality deadline after verification')
    if check.distance_sum<cost:incumbent=proposal;cost=check.distance_sum;meta['quality_action']='cover'
    return finish()
